import argparse
import asyncio
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

# Force CPU-only RAG embeddings/reranker BEFORE importing mcp_server or RAG modules
os.environ["EMBEDDING_DEVICE"] = "cpu"
os.environ["RERANKER_DEVICE"] = "cpu"
os.environ.setdefault("PYTHONUNBUFFERED", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dotenv import load_dotenv

_REPO_ENV = REPO_ROOT / ".env"
if _REPO_ENV.exists():
    load_dotenv(_REPO_ENV, override=False)

import httpx
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from openai import OpenAI

import mcp_server


WEB_SEARCH_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": "Search the public web via DuckDuckGo and return titles, URLs, and snippets.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query string."},
                "max_results": {
                    "type": "integer",
                    "description": "Number of results to return (1-10).",
                    "default": 5,
                },
            },
            "required": ["query"],
        },
    },
}

SEARCH_NOTES_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "search_notes",
        "description": "Search local course notes using the hybrid RAG engine.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query for local notes."},
                "top_k": {
                    "type": "integer",
                    "description": "Number of note chunks to return (1-10).",
                    "default": 5,
                },
            },
            "required": ["query"],
        },
    },
}


def _extract_tool_text(call_result: Any) -> str:
    content = getattr(call_result, "content", None) or []
    parts: list[str] = []
    for block in content:
        text = getattr(block, "text", None)
        parts.append(text if text is not None else str(block))
    return "\n".join(parts)


async def run_test_a_stdio_mcp() -> None:
    """Test A: Real MCP Stdio Client test (CPU-only, 0% GPU)."""
    print("\n=== Test A: Real MCP Stdio Client (CPU-only) ===")
    server_path = REPO_ROOT / "mcp_server.py"
    rag_dir = os.getenv("RAG_DIR", r"D:\Other\Notes\.rag")

    server_params = StdioServerParameters(
        command=sys.executable,
        args=[str(server_path)],
        env={
            **os.environ,
            "RAG_DIR": rag_dir,
            "EMBEDDING_DEVICE": "cpu",
            "RERANKER_DEVICE": "cpu",
            "PYTHONUNBUFFERED": "1",
            "TOKENIZERS_PARALLELISM": "false",
        },
    )

    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()

            # 1. tools/list
            tools_result = await session.list_tools()
            tool_names = {t.name for t in tools_result.tools}
            print(f"[Test A] Registered MCP tools: {sorted(tool_names)}")
            expected = {"web_search", "fetch_webpage", "search_notes"}
            missing = expected - tool_names
            assert not missing, f"Missing expected MCP tools: {missing}"

            # 2. web_search
            t0 = time.perf_counter()
            ws_res = await session.call_tool("web_search", {"query": "Python 3.13 release", "max_results": 3})
            ws_text = _extract_tool_text(ws_res)
            print(f"[Test A] web_search completed in {time.perf_counter() - t0:.2f}s ({len(ws_text)} chars)")
            assert ws_text.strip(), "web_search returned empty output"
            assert re.search(r"https?://\S+", ws_text), f"web_search did not return real http/https URLs:\n{ws_text[:500]}"

            # 3. search_notes
            t0 = time.perf_counter()
            notes_res = await session.call_tool("search_notes", {"query": "KB2871997", "top_k": 3})
            notes_text = _extract_tool_text(notes_res)
            print(f"[Test A] search_notes completed in {time.perf_counter() - t0:.2f}s ({len(notes_text)} chars)")
            assert "W8 Note.md" in notes_text, f"Expected 'W8 Note.md' in search_notes output:\n{notes_text[:800]}"

            # 4. fetch_webpage SSRF check
            t0 = time.perf_counter()
            ssrf_res = await session.call_tool("fetch_webpage", {"url": "http://127.0.0.1:1234"})
            ssrf_text = _extract_tool_text(ssrf_res)
            print(f"[Test A] fetch_webpage SSRF check ({time.perf_counter() - t0:.2f}s): {ssrf_text}")
            assert "SSRF blocked" in ssrf_text, f"Expected 'SSRF blocked' error, got: {ssrf_text}"

    print("[Test A] PASS — All CPU-only MCP stdio assertions succeeded.")


def _ensure_lmstudio_model(base_url: str, requested_model: str, context_length: int) -> str:
    """Start LM Studio server if needed, load requested model, and return live model ID."""
    models_url = f"{base_url.rstrip('/')}/models"

    def _get_loaded_models() -> list[str]:
        try:
            resp = httpx.get(models_url, timeout=5.0)
            if resp.status_code == 200:
                data = resp.json().get("data", [])
                return [m.get("id", "") for m in data if m.get("id")]
        except Exception:
            pass
        return []

    loaded = _get_loaded_models()
    if not loaded:
        print("[Test B] Starting LM Studio server via `lms server start`...")
        subprocess.run(["lms", "server", "start"], check=False)
        time.sleep(2)
        loaded = _get_loaded_models()

    if not any(requested_model.lower() in m.lower() for m in loaded):
        print(f"[Test B] Loading model '{requested_model}' (context_length={context_length}) via `lms load`...")
        cmd = ["lms", "load", requested_model, "--context-length", str(context_length), "-y"]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Failed to load model '{requested_model}' via lms CLI (exit {proc.returncode}):\n"
                f"stdout: {proc.stdout}\nstderr: {proc.stderr}"
            )
        time.sleep(2)
        loaded = _get_loaded_models()

    if not loaded:
        raise RuntimeError(f"No models reported by {models_url} after `lms load`.")

    for model_id in loaded:
        if requested_model.lower() in model_id.lower():
            return model_id
    return loaded[0]


def run_test_b_lmstudio(model: str, context_length: int, max_rounds: int) -> None:
    """Test B: Live LM Studio multi-turn tool-calling stability loop (uses GPU)."""
    print(f"\n=== Test B: Live LM Studio Tool-Calling Loop (model={model}, ctx={context_length}) ===")
    base_url = os.getenv("LM_STUDIO_BASE_URL", "http://localhost:1234/v1")
    api_key = os.getenv("LM_STUDIO_API_KEY", "lm-studio")

    live_model_id = _ensure_lmstudio_model(base_url, model, context_length)
    print(f"[Test B] Active LM Studio model ID: {live_model_id}")

    client = OpenAI(base_url=base_url, api_key=api_key, timeout=180)
    tools = [WEB_SEARCH_SCHEMA, SEARCH_NOTES_SCHEMA]

    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "You are a concise technical assistant with access to web_search and search_notes tools. "
                "When asked about both local course notes and current web information, call both tools before answering."
            ),
        },
        {
            "role": "user",
            "content": (
                "Please do two things and summarize both concisely: "
                "1) Search my local course notes for KB2871997 and explain what it covers. "
                "2) Search the web for the latest Python 3.13 release date."
            ),
        },
    ]

    called_tools: set[str] = set()
    seen_call_signatures: set[str] = set()
    final_answer = ""

    for turn in range(1, max_rounds + 2):
        t0 = time.perf_counter()
        response = client.chat.completions.create(
            model=live_model_id,
            messages=messages,
            tools=tools,
            temperature=0.1,
        )
        latency = time.perf_counter() - t0
        choice = response.choices[0]
        msg = choice.message
        finish_reason = choice.finish_reason

        raw_tool_calls = []
        if msg.tool_calls:
            for tc in msg.tool_calls:
                raw_tool_calls.append(
                    {
                        "id": tc.id,
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    }
                )

        print(
            f"[Test B][Turn {turn}] latency={latency:.2f}s | finish_reason={finish_reason} | "
            f"tool_calls={json.dumps(raw_tool_calls, ensure_ascii=False)}"
        )

        if not msg.tool_calls:
            final_answer = (msg.content or "").strip()
            break

        if turn > max_rounds:
            raise AssertionError(f"Exceeded max_rounds={max_rounds} without a final assistant answer.")

        messages.append(
            {
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in msg.tool_calls
                ],
            }
        )

        for tc in msg.tool_calls:
            fn_name = tc.function.name
            raw_args = tc.function.arguments or "{}"
            parse_error = None
            try:
                parsed_args = json.loads(raw_args)
                if not isinstance(parsed_args, dict):
                    parse_error = f"Arguments JSON is not an object: {type(parsed_args).__name__}"
                    parsed_args = {}
            except json.JSONDecodeError as exc:
                parse_error = str(exc)
                parsed_args = {}

            sig = f"{fn_name}:{json.dumps(parsed_args, sort_keys=True)}"
            is_duplicate = sig in seen_call_signatures
            seen_call_signatures.add(sig)

            print(
                f"  -> Tool '{fn_name}' | parse_error={parse_error} | duplicate={is_duplicate}"
            )

            if parse_error:
                tool_output = f"Error: invalid JSON tool arguments ({parse_error})."
            elif fn_name == "web_search":
                called_tools.add("web_search")
                tool_output = mcp_server.web_search(
                    query=str(parsed_args.get("query", "")),
                    max_results=int(parsed_args.get("max_results", 5)),
                )
            elif fn_name == "search_notes":
                called_tools.add("search_notes")
                tool_output = mcp_server.search_notes(
                    query=str(parsed_args.get("query", "")),
                    top_k=int(parsed_args.get("top_k", 5)),
                )
            else:
                tool_output = f"Error: unknown tool '{fn_name}'."

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": tool_output,
                }
            )

    print(f"\n[Test B] Invoked tools: {sorted(called_tools)}")
    print(f"[Test B] Final answer ({len(final_answer)} chars):\n{final_answer[:1000]}")

    assert "web_search" in called_tools, f"Model failed to invoke web_search (invoked: {called_tools})"
    assert "search_notes" in called_tools, f"Model failed to invoke search_notes (invoked: {called_tools})"
    assert final_answer, "Final assistant answer is empty."
    lower_ans = final_answer.lower()
    assert not (
        lower_ans.startswith("error:") or "i cannot" in lower_ans[:80] or "i'm sorry, i can't" in lower_ans[:80]
    ), f"Final answer looks like an error or refusal:\n{final_answer[:400]}"

    print("[Test B] PASS — Live LM Studio tool-calling loop succeeded.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Test MCP stdio server and LM Studio tool calling.")
    parser.add_argument(
        "--skip-lmstudio",
        action="store_true",
        help="Run only Test A (CPU-only MCP stdio suite, 0% GPU).",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("LM_STUDIO_MODEL", "qwen3.8-27b"),
        help="LM Studio model ID to test in Test B.",
    )
    parser.add_argument(
        "--context-length",
        type=int,
        default=8192,
        help="Context length to pass to `lms load` in Test B.",
    )
    parser.add_argument(
        "--max-rounds",
        type=int,
        default=4,
        help="Maximum tool-calling rounds in Test B.",
    )
    args = parser.parse_args()

    asyncio.run(run_test_a_stdio_mcp())

    if not args.skip_lmstudio:
        run_test_b_lmstudio(
            model=args.model,
            context_length=args.context_length,
            max_rounds=args.max_rounds,
        )
    else:
        print("\n[Info] --skip-lmstudio set: skipped Test B (0% GPU used).")


if __name__ == "__main__":
    main()
