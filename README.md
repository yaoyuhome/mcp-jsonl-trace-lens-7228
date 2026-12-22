# mcp-jsonl-trace-lens-7228

**[MCP/CLI] Agent JSONL 日志与调用链分析 MCP**

Zero-dependency Python 3.11+ CLI and JSON-RPC 2.0 `stdio` MCP server for streaming, filtering, aggregating token/latency statistics, reconstructing trace call trees, and isolating error spans across large JSONL AI agent transcripts and logs.

## Features

- **Zero External Dependencies**: Pure Python 3.11+ standard library—no `pip` bloat, instant startup.
- **Streaming O(1) Line Processing**: Handles large `.jsonl` / `.ndjson` / `.log` files, directories, and glob patterns while gracefully counting malformed lines.
- **Schema-Agnostic Extraction**: Automatically normalizes common OpenAI, Anthropic, OpenTelemetry, and custom agent log fields (`usage`, `latency_ms`, `duration_s`, `trace_id`, `span_id`, `parent_span_id`, `error`, `status`, `level`).
- **4 Core Tools (CLI + MCP)**:
  - `jsonl_stats` / `stats`: Token usage, cost, latency percentiles (`p50`/`p95`/`p99`), error rate, and breakdowns by model/role/tool.
  - `jsonl_filter` / `filter`: Filter by trace, model, role, tool, error status, latency/token thresholds, substring/regex, time range, pagination, and dot-path field projection.
  - `jsonl_error_spans` / `errors`: Isolate failing spans with grouped error signatures and surrounding before/after context records.
  - `jsonl_trace_tree` / `trace`: Reconstruct hierarchical `span_id -> parent_span_id` call trees (with ASCII visualization) or rank top erroring/slowest traces.

## Installation

Requires Python 3.11+.

```bash
# Run directly without installing
python3 server.py --help

# Or install editable as a console script
pip install -e .
mcp-jsonl-trace-lens --help
```

## MCP Configuration (`mcp_config.json`)

Add the following entry to your MCP host configuration (e.g., Claude Desktop, Cursor, Antigravity, Windsurf):

```json
{
  "mcpServers": {
    "jsonl-trace-lens": {
      "command": "python3",
      "args": ["/absolute/path/to/server.py", "--mcp"]
    }
  }
}
```

Or if installed via `pip install -e .`:

```json
{
  "mcpServers": {
    "jsonl-trace-lens": {
      "command": "mcp-jsonl-trace-lens",
      "args": ["mcp"]
    }
  }
}
```

## CLI Examples

```bash
# 1. Aggregate token usage, cost, and p50/p95/p99 latency stats
python3 server.py stats ./logs/agent.jsonl

# 2. Filter slow or high-token records with dot-path field projection
python3 server.py filter ./logs/ --min-latency-ms 500 --fields trace_id,span_id,model,usage.total_tokens --limit 20

# 3. Isolate error spans with 3 lines of before/after context
python3 server.py errors ./logs/agent.jsonl --context-lines 3

# 4. List top erroring/slowest traces, then render an ASCII call tree
python3 server.py trace ./logs/agent.jsonl --limit 10
python3 server.py trace ./logs/agent.jsonl --trace-id tr-001 --ascii
```

## Testing

```bash
python3 -m unittest discover -q
```

## Support & Open Source

If this tool saves you debugging time, you can transparently support open-source sustainability via Open Collective:

- [Support Open Source on Open Collective](https://opencollective.com/opensource)
