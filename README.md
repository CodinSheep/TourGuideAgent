# agent-pj — Cleveland Museum of Art Tour Guide

An LLM-powered conversational agent that helps visitors explore the Cleveland Museum of Art. Supports both CLI and web-based chat interfaces with streaming responses, tool use, persistent long-term memory, and A\* pathfinding across the museum floor plan.

## Features

- **Conversational museum guide** — search artworks via the Cleveland Museum of Art Open Access API, navigate between galleries with A\* pathfinding, and read SOP documents
- **Streaming responses** — real-time token streaming in both CLI and web UI
- **Tool use** — the agent autonomously calls tools (artwork search, pathfinding, SOP lookup, memory recall) as needed
- **Two-tier memory system** — work memory with auto-compaction plus persistent long-term memory with hybrid BM25 + dense retrieval and cross-encoder reranking
- **Web frontend** — single-page chat UI with markdown rendering, live clock, tool status display, and path map visualization
- **CLI mode** — terminal-based interaction for development and testing

## Architecture

```
User Input → ToolAgent (agent loop)
               ├── LLM (DeepSeek/Qwen via OpenAI-compatible API)
               ├── ToolHandler
               │     ├── search_cma_artworks  (CMA Open Access API)
               │     ├── search_path          (A* on occupancy grid)
               │     ├── read_sop_doc         (SOP markdown files)
               │     ├── recall               (long-term memory retrieval)
               │     └── read_session         (full session recall)
               └── Memory
                     ├── Work Memory (short-term, auto-compacts)
                     └── Long-Term Memory (persistent, BM25 + RAG)
```

### Memory System

**Work Memory** keeps recent conversation context. When token usage exceeds 80% of the limit, the agent prompts the LLM to generate a structured `<summary>` with user profile, historical events, and current state. The summary replaces the raw message history, preventing context window overflow.

**Long-Term Memory** persists compacted sessions to disk as embeddings (`FlagEmbedding BGE-small-en-v1.5`) with metadata. Retrieval uses a hybrid approach:
1. **BM25** (lexical) + **dense retrieval** (cosine similarity over chunk embeddings)
2. Results merged and **reranked** with a cross-encoder (`BGE-reranker-v2-m3`)
3. Recalled sessions provide event summaries (not raw messages) to avoid context bloat

A persistent **user profile** is updated on each compaction, allowing the agent to remember visitor preferences across sessions.

## Project Structure

```
agent-pj/
├── src/
│   ├── my_agent.py       # ToolHandler, ToolAgent, create_agent(), main()
│   ├── web_app.py        # FastAPI server with SSE streaming endpoint
│   ├── memory.py         # Memory: work memory + long-term memory
│   ├── llm.py            # OpenAI-compatible LLM client wrapper
│   ├── embedder.py       # Embedding model + cross-encoder reranker
│   ├── summarize.py      # Batch session summarization (benchmark helper)
│   ├── config.py         # Path configuration
│   ├── logger.py         # Logging setup
│   └── evaluation/       # QA and retrieval evaluation scripts
├── assets/
│   ├── system_prompt.md  # Agent system prompt
│   ├── llm_config.json   # LLM API configuration
│   └── web/
│       └── index.html    # Web chat UI
├── mem/
│   ├── layout.md         # Museum floor plan description
│   ├── sop_list.md       # SOP document index
│   ├── tool_schema.json  # Tool definitions for the LLM
│   ├── rooms_detected.json  # Gallery coordinates for pathfinding
│   ├── grid_map.png      # Occupancy grid (black = wall, white = walkable)
│   ├── true_map.png      # Museum floor plan for path visualization
│   ├── search_path_result.png  # Generated path overlay (transient)
│   ├── sop/              # SOP markdown documents
│   └── user/franxx/      # Long-term memory persistence
├── data/                 # Benchmark datasets
├── logs/                 # Agent logs
├── pyproject.toml        # Project configuration and dependencies
└── uv.lock               # Dependency lock file
```

## Setup

### Prerequisites

- Python ≥ 3.10
- [uv](https://docs.astral.sh/uv/) package manager

### Installation

```bash
cd agent-pj
uv sync
```

### Configuration

Edit `assets/llm_config.json` with your LLM API credentials:

```json
{
  "deepseek": {
    "base_url": "https://api.deepseek.com",
    "api_key": "your-api-key"
  }
}
```

The agent is configured to use `deepseek-chat` by default. Other OpenAI-compatible providers can be added to the config.

## Usage

### Web Interface

```bash
uv run python3 src/web_app.py
```

Open `http://localhost:8000` in a browser. Type a message and press Enter or click Send. The assistant streams its response in real-time, renders markdown, and displays tool execution status.

### CLI Mode

```bash
uv run python3 src/my_agent.py
```

Commands available in CLI:
- Type your message and press Enter to interact
- `/memory` — print the current work memory
- `/exit` — quit the agent

## Tools

The agent has access to these tools:

| Tool | Description |
|---|---|
| `search_cma_artworks` | Search artworks in visible second-floor galleries via the CMA Open Access API. Takes a gallery number and/or keyword query. |
| `search_path` | Find the shortest walking path between two galleries using A\* search on the museum floor plan. Visualizes the result on the map. |
| `read_sop_doc` | Read a Standard Operating Procedure document by ID. The agent follows SOP instructions when relevant to the user's request. |
| `recall` | Search long-term memory for relevant past conversations using hybrid retrieval. |
| `read_session` | Read the full messages of a specific past session by ID. |

## SSE Event Protocol

The web frontend communicates with the backend via Server-Sent Events:

| Event | Payload | Description |
|---|---|---|
| `token` | `string` | A chunk of streamed response text |
| `tool_call` | `{name, arguments, id}` | LLM requested a tool execution |
| `tool_result` | `{name, tool_call_id, content}` | Tool execution completed |
| `done` | `string` | Turn finished with final content |
| `error` | `string` or `{error}` | Error occurred |

## Evaluation

Evaluation scripts for the LongMemEval benchmark are in `src/evaluation/`. The memory module was validated on long-context retrieval tasks measuring BM25 + RAG recall and LLM-filtered precision.

## Dependencies

- **LLM**: OpenAI-compatible API (DeepSeek, Qwen)
- **Embeddings**: FlagEmbedding (`BAAI/bge-small-en-v1.5`)
- **Reranker**: FlagReranker (`BAAI/bge-reranker-v2-m3`)
- **Web**: FastAPI + Uvicorn
- **Pathfinding**: NumPy, Matplotlib, PIL
- **Retrieval**: rank-bm25, NLTK
