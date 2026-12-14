import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Optional

# Force CPU-only RAG embeddings/reranker BEFORE any optional mcp_server import
os.environ["EMBEDDING_DEVICE"] = "cpu"
os.environ["RERANKER_DEVICE"] = "cpu"
os.environ.setdefault("PYTHONUNBUFFERED", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from dotenv import load_dotenv

    _REPO_ENV = REPO_ROOT / ".env"
    if _REPO_ENV.exists():
        load_dotenv(_REPO_ENV, override=False)
except ImportError:
    pass

import httpx
from openai import OpenAI

MAX_TOOL_OUTPUT_CHARS = 4000
HEAD_TRUNCATE_CHARS = 1500
TAIL_TRUNCATE_CHARS = 2500
SKIP_DIRS = {".git", "__pycache__", ".venv", "node_modules"}
DEFAULT_SYSTEM_PROMPT = (
    "You are a precise, methodical local coding agent operating inside a workspace directory. "
    "Use the provided tools to inspect files, search code, edit files, and run commands. "
    "Always read files before editing them, make targeted edits with edit_file or write_file, "
    "verify your changes by running tests or commands, and summarize your findings clearly when done."
)


def truncate_output(text: str, max_chars: int = MAX_TOOL_OUTPUT_CHARS) -> str:
    """Truncate long tool output preserving head (1500) and tail (2500) when max_chars==4000."""
    if len(text) <= max_chars:
        return text
    if max_chars == MAX_TOOL_OUTPUT_CHARS:
        head = HEAD_TRUNCATE_CHARS
        tail = TAIL_TRUNCATE_CHARS
    else:
        head = max(1, (max_chars * 3) // 8)
        tail = max(1, max_chars - head)
    omitted = len(text) - head - tail
    return f"{text[:head]}\n... [truncated {omitted} chars] ...\n{text[-tail:]}"


def _resolve_in_workspace(workspace_root: Path, rel_path: str) -> Path:
    """Resolve a path and guarantee it stays inside workspace_root."""
    root = workspace_root.resolve()
    raw = Path(rel_path)
    resolved = raw.resolve() if raw.is_absolute() else (root / raw).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"Path escapes workspace: {rel_path}")
    return resolved


def _is_binary_file(path: Path) -> bool:
    try:
        with open(path, "rb") as fh:
            chunk = fh.read(8192)
        return b"\x00" in chunk
    except OSError:
        return True


def _estimate_messages_chars(messages: list[dict[str, Any]]) -> int:
    total = 0
    for msg in messages:
        content = msg.get("content")
        if content:
            total += len(str(content))
        tool_calls = msg.get("tool_calls")
        if tool_calls:
            try:
                total += len(json.dumps(tool_calls, ensure_ascii=False))
            except TypeError:
                total += len(str(tool_calls))
    return total


def prune_old_tool_outputs(
    messages: list[dict[str, Any]],
    threshold_chars: int = 14000,
    keep_recent_tool_msgs: int = 4,
) -> int:
    """Replace older role='tool' contents with compact stubs without deleting any message."""
    if _estimate_messages_chars(messages) <= threshold_chars:
        return 0

    tool_indices = [
        idx
        for idx, msg in enumerate(messages)
        if msg.get("role") == "tool"
        and not str(msg.get("content") or "").startswith("[pruned tool output:")
    ]
    if keep_recent_tool_msgs > 0:
        to_prune = tool_indices[:-keep_recent_tool_msgs]
    else:
        to_prune = tool_indices

    pruned_count = 0
    for idx in to_prune:
        old_content = str(messages[idx].get("content") or "")
        messages[idx]["content"] = f"[pruned tool output: {len(old_content)} chars]"
        pruned_count += 1
    return pruned_count


class ConsecutiveLoopGuard:
    """Tracks strictly consecutive identical tool calls so alternating calls reset cleanly."""

    def __init__(self, warn_at: int = 2, abort_at: int = 4) -> None:
        self.warn_at = warn_at
        self.abort_at = abort_at
        self.last_sig: Optional[tuple[str, str]] = None
        self.consecutive_duplicates: int = 0
        self.duplicate_tool_calls: int = 0
        self.max_consecutive_duplicates: int = 0

    def record(self, fn_name: str, parsed_args: dict[str, Any]) -> tuple[int, bool, bool]:
        sig = (fn_name, json.dumps(parsed_args, sort_keys=True, ensure_ascii=False))
        if sig == self.last_sig:
            self.consecutive_duplicates += 1
            self.duplicate_tool_calls += 1
            if self.consecutive_duplicates > self.max_consecutive_duplicates:
                self.max_consecutive_duplicates = self.consecutive_duplicates
        else:
            self.last_sig = sig
            self.consecutive_duplicates = 0
        return (
            self.consecutive_duplicates,
            self.consecutive_duplicates >= self.warn_at,
            self.consecutive_duplicates >= self.abort_at,
        )


def _find_lms_cli() -> str:
    return shutil.which("lms") or r"C:\Users\User\.lmstudio\bin\lms.exe"


def _probe_loaded_models(base_url: str) -> tuple[bool, list[str]]:
    models_url = f"{base_url.rstrip('/')}/models"
    try:
        resp = httpx.get(models_url, timeout=5.0)
        resp.raise_for_status()
        data = resp.json()
    except (httpx.HTTPError, OSError, ValueError):
        return False, []
    models = [
        item["id"]
        for item in data.get("data", [])
        if isinstance(item, dict) and item.get("id")
    ]
    return True, models


def _get_loaded_models(base_url: str) -> list[str]:
    _, models = _probe_loaded_models(base_url)
    return models


def ensure_lmstudio_server(
    base_url: str,
    lms_bin: Optional[str] = None,
    timeout_sec: float = 10.0,
) -> list[str]:
    """Ensure the LM Studio HTTP API is reachable, starting it via `lms server start` if needed."""
    reachable, loaded = _probe_loaded_models(base_url)
    if reachable:
        return loaded

    lms_cli = lms_bin or _find_lms_cli()
    start_proc = subprocess.run(
        [lms_cli, "server", "start"],
        capture_output=True,
        text=True,
        check=False,
    )

    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        reachable, loaded = _probe_loaded_models(base_url)
        if reachable:
            return loaded
        time.sleep(0.5)

    raise RuntimeError(
        f"LM Studio server at {base_url} did not become reachable within {timeout_sec:.0f}s "
        f"after '{lms_cli} server start' (exit {start_proc.returncode}):\n"
        f"stdout: {start_proc.stdout}\nstderr: {start_proc.stderr}"
    )


def ensure_lmstudio_model(
    base_url: str,
    requested_model: str,
    context_length: int,
    auto_load: bool = False,
    force_reload: bool = False,
) -> str:
    """Resolve active LM Studio model ID, starting server and loading via lms CLI if needed."""
    lms_bin = _find_lms_cli()
    loaded = ensure_lmstudio_server(base_url, lms_bin=lms_bin)

    if force_reload or (auto_load and not any(requested_model.lower() in m.lower() for m in loaded)):
        if loaded or force_reload:
            subprocess.run([lms_bin, "unload", "--all"], capture_output=True, text=True, check=False)
            time.sleep(1.5)
        cmd = [lms_bin, "load", requested_model, "--context-length", str(context_length), "-y"]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Failed to load model '{requested_model}' via '{lms_bin}' (exit {proc.returncode}):\n"
                f"stdout: {proc.stdout}\nstderr: {proc.stderr}"
            )
        time.sleep(2.0)
        loaded = ensure_lmstudio_server(base_url, lms_bin=lms_bin)

    for model_id in loaded:
        if requested_model.lower() in model_id.lower():
            return model_id
    if loaded:
        return loaded[0]
    return requested_model


def _default_approval_prompt(action_desc: str) -> bool:
    try:
        answer = input(f"\n[Approval required] {action_desc}\nAllow? [y/N]: ").strip().lower()
    except EOFError:
        return False
    return answer in ("y", "yes")


class WorkspaceToolkit:
    """Sandboxed local coding tools with OpenAI function-calling schemas."""

    def __init__(
        self,
        workspace_root: Path,
        auto_approve: bool = False,
        with_web: bool = False,
        approval_fn: Optional[Callable[[str], bool]] = None,
    ) -> None:
        self.workspace_root = workspace_root.resolve()
        self.auto_approve = auto_approve
        self.with_web = with_web
        self._approval_fn = approval_fn or _default_approval_prompt
        self._handlers: dict[str, Callable[..., str]] = {
            "list_dir": self.list_dir,
            "read_file": self.read_file,
            "grep_search": self.grep_search,
            "write_file": self.write_file,
            "edit_file": self.edit_file,
            "run_command": self.run_command,
        }
        self._schemas: list[dict[str, Any]] = self._build_core_schemas()

        if with_web:
            self._register_web_tools()

    def _confirm(self, action_desc: str) -> bool:
        if self.auto_approve:
            return True
        return self._approval_fn(action_desc)

    def _register_web_tools(self) -> None:
        import mcp_server

        self._handlers["web_search"] = mcp_server.web_search
        self._handlers["fetch_webpage"] = mcp_server.fetch_webpage
        self._handlers["search_notes"] = mcp_server.search_notes
        self._schemas.extend(
            [
                {
                    "type": "function",
                    "function": {
                        "name": "web_search",
                        "description": "Search the public web via DuckDuckGo.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "query": {"type": "string"},
                                "max_results": {"type": "integer", "default": 5},
                            },
                            "required": ["query"],
                        },
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "fetch_webpage",
                        "description": "Fetch and extract text from a public webpage (SSRF-safe).",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "url": {"type": "string"},
                                "max_chars": {"type": "integer", "default": 4000},
                            },
                            "required": ["url"],
                        },
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "search_notes",
                        "description": "Search local course notes using hybrid RAG.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "query": {"type": "string"},
                                "top_k": {"type": "integer", "default": 5},
                            },
                            "required": ["query"],
                        },
                    },
                },
            ]
        )

    @staticmethod
    def _build_core_schemas() -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "list_dir",
                    "description": "List sorted files and subdirectories inside a workspace directory.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "Relative directory path.", "default": "."},
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read 1-indexed lines from a text file in the workspace (max 250 lines per call).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "Relative file path."},
                            "start_line": {"type": "integer", "default": 1},
                            "end_line": {"type": "integer", "default": 120},
                        },
                        "required": ["path"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "grep_search",
                    "description": "Search text files in the workspace for a regex or substring pattern (capped at 50 matches).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "pattern": {"type": "string", "description": "Regex or substring to search for."},
                            "path": {"type": "string", "description": "Relative file or directory path.", "default": "."},
                        },
                        "required": ["pattern"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "write_file",
                    "description": "Create or overwrite a text file inside the workspace.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "Relative file path."},
                            "content": {"type": "string", "description": "Full UTF-8 file content."},
                        },
                        "required": ["path", "content"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "edit_file",
                    "description": "Replace one exact unique occurrence of old_text with new_text in an existing file.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "Relative file path."},
                            "old_text": {"type": "string", "description": "Exact existing text to replace (must occur once)."},
                            "new_text": {"type": "string", "description": "Replacement text."},
                        },
                        "required": ["path", "old_text", "new_text"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "run_command",
                    "description": "Execute a shell command inside the workspace root directory.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "command": {"type": "string", "description": "Shell command to execute."},
                            "timeout_sec": {"type": "integer", "default": 30},
                        },
                        "required": ["command"],
                    },
                },
            },
        ]

    @property
    def schemas(self) -> list[dict[str, Any]]:
        return self._schemas

    def has_tool(self, name: str) -> bool:
        return name in self._handlers

    def call_tool(self, name: str, args: dict[str, Any]) -> str:
        handler = self._handlers[name]
        result = handler(**args)
        return truncate_output(str(result), MAX_TOOL_OUTPUT_CHARS)

    def list_dir(self, path: str = ".") -> str:
        target = _resolve_in_workspace(self.workspace_root, path)
        if not target.exists():
            return f"Error: directory not found: {path}"
        if not target.is_dir():
            return f"Error: path is not a directory: {path}"
        entries: list[str] = []
        for child in sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
            if child.name in SKIP_DIRS:
                continue
            entries.append(f"{child.name}/" if child.is_dir() else child.name)
        if not entries:
            return "(empty directory)"
        return "\n".join(entries)

    def read_file(self, path: str, start_line: int = 1, end_line: int = 120) -> str:
        target = _resolve_in_workspace(self.workspace_root, path)
        if not target.exists():
            return f"Error: file not found: {path}"
        if target.is_dir():
            return f"Error: path is a directory, not a file: {path}"
        start = max(1, int(start_line))
        end = max(start, min(start + 249, int(end_line)))
        text = target.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        total = len(lines)
        if total == 0:
            return f"[File {path} is empty (0 lines)]"
        sliced = lines[start - 1 : end]
        if not sliced:
            return f"[No lines in range {start}-{end}; file has {total} total lines]"
        formatted = [f"{lineno}: {line}" for lineno, line in enumerate(sliced, start=start)]
        actual_end = start + len(sliced) - 1
        formatted.append(f"[Showing lines {start}-{actual_end} of {total} total lines]")
        return "\n".join(formatted)

    def grep_search(self, pattern: str, path: str = ".") -> str:
        if not pattern:
            return "Error: pattern must not be empty."
        target = _resolve_in_workspace(self.workspace_root, path)
        if not target.exists():
            return f"Error: path not found: {path}"
        try:
            regex = re.compile(pattern)
        except re.error:
            regex = re.compile(re.escape(pattern))

        files_to_scan: list[Path] = []
        if target.is_file():
            files_to_scan.append(target)
        else:
            for dirpath, dirnames, filenames in os.walk(target):
                dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
                for fname in sorted(filenames):
                    files_to_scan.append(Path(dirpath) / fname)

        matches: list[str] = []
        capped = False
        for fpath in files_to_scan:
            if _is_binary_file(fpath):
                continue
            try:
                content = fpath.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            rel = fpath.resolve().relative_to(self.workspace_root).as_posix()
            for lineno, line in enumerate(content.splitlines(), start=1):
                if regex.search(line):
                    matches.append(f"{rel}:{lineno}: {line}")
                    if len(matches) >= 50:
                        capped = True
                        break
            if capped:
                break

        if not matches:
            return f"No matches found for pattern: {pattern}"
        if capped:
            matches.append("... [capped at 50 matches]")
        return "\n".join(matches)

    def write_file(self, path: str, content: str) -> str:
        target = _resolve_in_workspace(self.workspace_root, path)
        if target.exists() and target.is_dir():
            return f"Error: path is a directory: {path}"
        rel = target.relative_to(self.workspace_root).as_posix()
        if not self._confirm(f"write_file('{rel}', {len(content)} chars)"):
            return f"Cancelled by user: write_file('{rel}')"
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(content)
        return f"Wrote {len(content)} chars to {rel}"

    def edit_file(self, path: str, old_text: str, new_text: str) -> str:
        target = _resolve_in_workspace(self.workspace_root, path)
        if not target.exists():
            return f"Error: file not found: {path}"
        if target.is_dir():
            return f"Error: path is a directory: {path}"
        if not old_text:
            return "Error: old_text must not be empty."
        existing = target.read_text(encoding="utf-8")
        occurrences = existing.count(old_text)
        if occurrences == 0:
            return f"Error: old_text not found in {path}."
        if occurrences > 1:
            return f"Error: ambiguous edit in {path}: old_text matched {occurrences} times (must match exactly once)."
        rel = target.relative_to(self.workspace_root).as_posix()
        if not self._confirm(f"edit_file('{rel}', replacing {len(old_text)} chars with {len(new_text)} chars)"):
            return f"Cancelled by user: edit_file('{rel}')"
        updated = existing.replace(old_text, new_text, 1)
        with open(target, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(updated)
        return f"Edited {rel} successfully (1 replacement)."

    def run_command(self, command: str, timeout_sec: int = 30) -> str:
        if not command or not command.strip():
            return "Error: command must not be empty."
        clamped_timeout = max(1, min(120, int(timeout_sec)))
        if not self._confirm(f"run_command({command!r}, timeout={clamped_timeout}s)"):
            return f"Cancelled by user: run_command({command!r})"

        env = os.environ.copy()
        py_dir = str(Path(sys.executable).parent)
        env["PATH"] = f"{py_dir}{os.pathsep}{env.get('PATH', '')}"
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"

        try:
            proc = subprocess.run(
                command,
                shell=True,
                cwd=str(self.workspace_root),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=clamped_timeout,
            )
            parts = [f"exit_code: {proc.returncode}"]
            if proc.stdout:
                parts.append(f"stdout:\n{proc.stdout.rstrip()}")
            if proc.stderr:
                parts.append(f"stderr:\n{proc.stderr.rstrip()}")
            return truncate_output("\n".join(parts), MAX_TOOL_OUTPUT_CHARS)
        except subprocess.TimeoutExpired as exc:
            out_text = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            err_text = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            parts = [f"Error: command timed out after {clamped_timeout}s."]
            if out_text:
                parts.append(f"partial_stdout:\n{out_text.rstrip()}")
            if err_text:
                parts.append(f"partial_stderr:\n{err_text.rstrip()}")
            return truncate_output("\n".join(parts), MAX_TOOL_OUTPUT_CHARS)


def compact_conversation(
    client: OpenAI,
    model_id: str,
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Summarize messages after system prompt without splitting tool_calls/tool pairs."""
    if len(messages) <= 2:
        return messages
    system_msg = messages[0]
    transcript_lines: list[str] = []
    for msg in messages[1:]:
        role = msg.get("role", "unknown")
        content = str(msg.get("content") or "").strip()
        if msg.get("tool_calls"):
            names = [tc.get("function", {}).get("name", "?") for tc in msg["tool_calls"]]
            transcript_lines.append(f"{role} [tool_calls: {', '.join(names)}]: {content[:300]}")
        else:
            transcript_lines.append(f"{role}: {content[:500]}")
    transcript = "\n".join(transcript_lines)
    resp = client.chat.completions.create(
        model=model_id,
        messages=[
            {
                "role": "system",
                "content": (
                    "Summarize this coding agent conversation concisely for continuation. "
                    "Include the user goal, files inspected or modified, test results, and remaining work."
                ),
            },
            {"role": "user", "content": truncate_output(transcript, 10000)},
        ],
        temperature=0.1,
    )
    summary = (resp.choices[0].message.content or "").strip() or "(empty summary)"
    return [
        system_msg,
        {"role": "user", "content": f"[Compacted conversation summary]\n{summary}"},
    ]


def _run_turn_loop(
    client: OpenAI,
    model_id: str,
    toolkit: WorkspaceToolkit,
    messages: list[dict[str, Any]],
    metrics: dict[str, Any],
    max_turns: int,
    compact_threshold: int,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run the OpenAI tool-calling loop until final assistant reply or abort."""
    loop_guard = ConsecutiveLoopGuard(warn_at=2, abort_at=4)

    for _ in range(max_turns):
        pruned = prune_old_tool_outputs(messages, threshold_chars=compact_threshold, keep_recent_tool_msgs=4)
        if pruned > 0:
            metrics["pruned_tool_messages"] += pruned

        turn_num = metrics["turns"] + 1
        t0 = time.perf_counter()
        response = client.chat.completions.create(
            model=model_id,
            messages=messages,
            tools=toolkit.schemas,
            temperature=0.1,
        )
        latency = time.perf_counter() - t0
        metrics["turns"] = turn_num
        metrics["total_latency_sec"] = round(metrics["total_latency_sec"] + latency, 3)

        choice = response.choices[0]
        msg = choice.message
        assistant_content = (msg.content or "").strip()
        raw_tool_calls = msg.tool_calls or []

        assistant_record: dict[str, Any] = {
            "role": "assistant",
            "content": msg.content or "",
        }
        if raw_tool_calls:
            assistant_record["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments or "{}",
                    },
                }
                for tc in raw_tool_calls
            ]
        messages.append(assistant_record)

        if not raw_tool_calls:
            if not assistant_content:
                metrics["empty_responses"] += 1
            metrics["final_answer"] = assistant_content
            metrics["turn_logs"].append(
                {
                    "turn": turn_num,
                    "latency_sec": round(latency, 3),
                    "tools": [],
                    "finish_reason": choice.finish_reason,
                }
            )
            if verbose:
                print(f"\n[Turn {turn_num} | {latency:.2f}s | final]\n{assistant_content}")
            return metrics

        turn_tool_names: list[str] = []
        aborted = False
        for tc in raw_tool_calls:
            fn_name = tc.function.name
            raw_args = tc.function.arguments or "{}"
            turn_tool_names.append(fn_name)
            metrics["tool_calls_total"] += 1

            try:
                parsed_args = json.loads(raw_args) if raw_args.strip() else {}
                if not isinstance(parsed_args, dict):
                    raise ValueError("Tool arguments JSON must be an object.")
            except (json.JSONDecodeError, ValueError) as exc:
                metrics["json_parse_errors"] += 1
                tool_output = f"Error: invalid JSON arguments for '{fn_name}': {exc}"
                parsed_args = None

            if parsed_args is not None:
                if not toolkit.has_tool(fn_name):
                    metrics["unknown_tool_errors"] += 1
                    tool_output = f"Error: unknown tool '{fn_name}'."
                else:
                    _, warn_loop, abort_loop = loop_guard.record(fn_name, parsed_args)
                    metrics["duplicate_tool_calls"] = loop_guard.duplicate_tool_calls
                    metrics["max_consecutive_duplicates"] = loop_guard.max_consecutive_duplicates
                    try:
                        tool_output = toolkit.call_tool(fn_name, parsed_args)
                    except (TypeError, ValueError) as exc:
                        tool_output = f"Error calling '{fn_name}': {exc}"
                    except Exception as exc:
                        tool_output = f"Tool runtime error in '{fn_name}': {exc}"

                    if warn_loop:
                        tool_output += (
                            "\n[Loop warning: you repeated this exact tool call consecutively. "
                            "Try a different approach or finish.]"
                        )
                    if abort_loop:
                        metrics["aborted_reason"] = "infinite_loop"
                        aborted = True

            tool_output = truncate_output(tool_output, MAX_TOOL_OUTPUT_CHARS)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": tool_output,
                }
            )

        metrics["turn_logs"].append(
            {
                "turn": turn_num,
                "latency_sec": round(latency, 3),
                "tools": turn_tool_names,
                "finish_reason": choice.finish_reason,
            }
        )
        if verbose:
            print(f"[Turn {turn_num} | {latency:.2f}s] tools={turn_tool_names}")

        if aborted:
            return metrics

    metrics["aborted_reason"] = "max_turns_exceeded"
    return metrics


def run_agent_task(
    task: str,
    workspace: str | Path = ".",
    model: Optional[str] = None,
    context_length: int = 8192,
    max_turns: int = 20,
    compact_threshold: int = 14000,
    auto_approve: bool = False,
    auto_load: bool = False,
    with_web: bool = False,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Programmatic entrypoint for headless single-task execution."""
    resolved_base_url = base_url or os.getenv("LM_STUDIO_BASE_URL", "http://localhost:1234/v1")
    resolved_api_key = api_key or os.getenv("LM_STUDIO_API_KEY", "lm-studio")
    requested_model = model or os.getenv("LM_STUDIO_MODEL", "qwen3.8-27b")

    live_model_id = ensure_lmstudio_model(
        resolved_base_url,
        requested_model,
        context_length=context_length,
        auto_load=auto_load,
    )
    client = OpenAI(base_url=resolved_base_url, api_key=resolved_api_key, timeout=180.0)
    toolkit = WorkspaceToolkit(
        workspace_root=Path(workspace),
        auto_approve=auto_approve,
        with_web=with_web,
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
        {"role": "user", "content": task},
    ]
    metrics: dict[str, Any] = {
        "model": live_model_id,
        "context_length": context_length,
        "turns": 0,
        "total_latency_sec": 0.0,
        "tool_calls_total": 0,
        "json_parse_errors": 0,
        "unknown_tool_errors": 0,
        "duplicate_tool_calls": 0,
        "max_consecutive_duplicates": 0,
        "pruned_tool_messages": 0,
        "compactions_triggered": 0,
        "empty_responses": 0,
        "aborted_reason": None,
        "final_answer": "",
        "turn_logs": [],
    }
    return _run_turn_loop(
        client=client,
        model_id=live_model_id,
        toolkit=toolkit,
        messages=messages,
        metrics=metrics,
        max_turns=max_turns,
        compact_threshold=compact_threshold,
        verbose=verbose,
    )


def run_interactive_repl(args: argparse.Namespace) -> None:
    """Interactive REPL supporting /compact, /stats, and /quit."""
    base_url = os.getenv("LM_STUDIO_BASE_URL", "http://localhost:1234/v1")
    api_key = os.getenv("LM_STUDIO_API_KEY", "lm-studio")
    live_model_id = ensure_lmstudio_model(
        base_url,
        args.model,
        context_length=args.context_length,
        auto_load=args.auto_load,
    )
    client = OpenAI(base_url=base_url, api_key=api_key, timeout=180.0)
    toolkit = WorkspaceToolkit(
        workspace_root=Path(args.workspace),
        auto_approve=args.auto_approve,
        with_web=args.with_web,
    )
    messages: list[dict[str, Any]] = [{"role": "system", "content": DEFAULT_SYSTEM_PROMPT}]
    metrics: dict[str, Any] = {
        "model": live_model_id,
        "context_length": args.context_length,
        "turns": 0,
        "total_latency_sec": 0.0,
        "tool_calls_total": 0,
        "json_parse_errors": 0,
        "unknown_tool_errors": 0,
        "duplicate_tool_calls": 0,
        "max_consecutive_duplicates": 0,
        "pruned_tool_messages": 0,
        "compactions_triggered": 0,
        "empty_responses": 0,
        "aborted_reason": None,
        "final_answer": "",
        "turn_logs": [],
    }

    print(f"mini_agent ready | model={live_model_id} | workspace={toolkit.workspace_root}")
    print("Commands: /compact, /stats, /quit")

    while True:
        try:
            user_input = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if not user_input:
            continue
        if user_input == "/quit":
            break
        if user_input == "/stats":
            print(json.dumps({k: v for k, v in metrics.items() if k != "final_answer"}, indent=2))
            continue
        if user_input == "/compact":
            messages = compact_conversation(client, live_model_id, messages)
            metrics["compactions_triggered"] += 1
            print(f"[Compacted conversation to {len(messages)} messages]")
            continue

        messages.append({"role": "user", "content": user_input})
        metrics["aborted_reason"] = None
        _run_turn_loop(
            client=client,
            model_id=live_model_id,
            toolkit=toolkit,
            messages=messages,
            metrics=metrics,
            max_turns=args.max_turns,
            compact_threshold=args.compact_threshold,
            verbose=True,
        )
        if metrics["aborted_reason"]:
            print(f"[Aborted: {metrics['aborted_reason']}]")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Local LM Studio CLI coding agent.")
    parser.add_argument("--workspace", default=".", help="Workspace root directory (default: current directory).")
    parser.add_argument("--model", default=os.getenv("LM_STUDIO_MODEL", "qwen3.8-27b"), help="LM Studio model ID.")
    parser.add_argument("--context-length", type=int, default=8192, help="Context length for LM Studio auto-load.")
    parser.add_argument("--max-turns", type=int, default=20, help="Max LLM turns per task.")
    parser.add_argument("--compact-threshold", type=int, default=14000, help="Char threshold for tool output pruning.")
    parser.add_argument("--task", default=None, help="Run a single headless task and exit.")
    parser.add_argument("--auto-approve", action="store_true", help="Auto-approve write_file, edit_file, run_command.")
    parser.add_argument("--auto-load", action="store_true", help="Auto-load model via lms CLI if not loaded.")
    parser.add_argument("--with-web", action="store_true", help="Also register web_search, fetch_webpage, search_notes.")
    parser.add_argument("--report", default=None, help="Optional JSON path to save RunMetrics report.")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.task:
        metrics = run_agent_task(
            task=args.task,
            workspace=args.workspace,
            model=args.model,
            context_length=args.context_length,
            max_turns=args.max_turns,
            compact_threshold=args.compact_threshold,
            auto_approve=args.auto_approve,
            auto_load=args.auto_load,
            with_web=args.with_web,
            verbose=True,
        )
        if args.report:
            report_path = Path(args.report)
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    else:
        run_interactive_repl(args)


if __name__ == "__main__":
    main()
