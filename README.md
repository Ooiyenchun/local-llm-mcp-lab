# Local LLM MCP Lab (Phase 1)

This project provides a local MCP (Model Context Protocol) stdio server that gives LM Studio models three tools:

1. `web_search(query, max_results=5)` — Live DuckDuckGo web search via `ddgs`.
2. `fetch_webpage(url, max_chars=4000)` — SSRF-safe webpage reader with manual redirect validation, 1 MB download cap, and HTML text extraction.
3. `search_notes(query, top_k=5)` — Local hybrid RAG search (BM25 + dense + cross-encoder reranker) connected to your course notes in `D:\Other\Notes\.rag`.

## Setup

1. Install Python dependencies:
   ```powershell
   C:\Users\User\.pyenv\pyenv-win\versions\3.10.11\python.exe -m pip install -r requirements.txt
   ```
2. Copy `.env.example` to `.env` and adjust paths or model names if needed.
3. LM Studio loads this server automatically from `C:\Users\User\.lmstudio\mcp.json` with `EMBEDDING_DEVICE=cpu` and `RERANKER_DEVICE=cpu` so it leaves your GPU VRAM free for the LLM.

## Running Tests

### Test A — CPU-Only MCP Stdio Suite (0% GPU)

Tests the real MCP stdio server (`tools/list`, `web_search`, `search_notes`, and SSRF blocking in `fetch_webpage`) without touching your GPU:

```powershell
C:\Users\User\.pyenv\pyenv-win\versions\3.10.11\python.exe tests\test_toolcalling.py --skip-lmstudio
```

### Test B — Live LM Studio Tool-Calling Loop (Uses GPU)

Runs both Test A and a multi-turn tool-calling stability test against LM Studio. Use `--model` to test standard models (`qwen3.8-27b`) or abliterated/heretic models:

```powershell
C:\Users\User\.pyenv\pyenv-win\versions\3.10.11\python.exe tests\test_toolcalling.py --model qwen3.8-27b --context-length 8192
```

Example with another model ID:

```powershell
C:\Users\User\.pyenv\pyenv-win\versions\3.10.11\python.exe tests\test_toolcalling.py --model <your-abliterated-model-id> --context-length 8192
```

## Phase 2 — Local Coding Agent (`mini_agent.py`) & Long-Task Stability Benchmark

### Interactive / Headless CLI Agent (`mini_agent.py`)

Interactive REPL mode (supports `/compact`, `/stats`, `/quit`):

```powershell
C:\Users\User\.pyenv\pyenv-win\versions\3.10.11\python.exe mini_agent.py --workspace . --model qwen3.8-27b --auto-load
```

Headless single-task mode with JSON telemetry report (add `--with-web` to also expose `web_search`, `fetch_webpage`, and `search_notes`):

```powershell
C:\Users\User\.pyenv\pyenv-win\versions\3.10.11\python.exe mini_agent.py --workspace <dir> --model qwen3.8-27b --auto-load --auto-approve --task "Inspect files and fix failing tests" --report report.json
```

### CPU-Only Unit Tests & Sandbox Dry-Run (0% GPU)

```powershell
C:\Users\User\.pyenv\pyenv-win\versions\3.10.11\python.exe tests\test_mini_agent.py
C:\Users\User\.pyenv\pyenv-win\versions\3.10.11\python.exe benchmarks\long_task_stability.py --dry-run-sandbox
```

### Live Multi-Model Stability Benchmark (Uses GPU)

Runs an isolated 5-file debugging task with SHA-256 test-tamper detection and an independent 12-test grader, saving JSON scorecards to `benchmarks\results\`:

```powershell
C:\Users\User\.pyenv\pyenv-win\versions\3.10.11\python.exe benchmarks\long_task_stability.py --models qwen3.8-9b qwen3.8-27b --context-length 8192
```
