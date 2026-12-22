"""Focused unittest suite for mcp-jsonl-trace-lens-7228 (core logic + MCP JSON-RPC)."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path

import server


SAMPLE_LINES = [
    json.dumps(
        {
            "timestamp": "2026-12-20T10:00:00Z",
            "trace_id": "tr-001",
            "span_id": "sp-root",
            "role": "assistant",
            "model": "gpt-4.1",
            "latency_ms": 420.0,
            "usage": {"input_tokens": 120, "output_tokens": 80, "total_tokens": 200},
            "cost_usd": 0.004,
            "status": "ok",
        }
    ),
    json.dumps(
        {
            "timestamp": "2026-12-20T10:00:01Z",
            "trace_id": "tr-001",
            "span_id": "sp-tool-1",
            "parent_span_id": "sp-root",
            "role": "tool",
            "tool": "web_search",
            "latency_ms": 150.0,
            "status": "ok",
            "output": "Found 3 docs",
        }
    ),
    json.dumps(
        {
            "timestamp": "2026-12-20T10:00:02Z",
            "trace_id": "tr-001",
            "span_id": "sp-tool-2",
            "parent_span_id": "sp-root",
            "role": "tool",
            "tool": "sql_query",
            "latency_ms": 980.0,
            "status": "error",
            "error": {"type": "TimeoutError", "message": "Query exceeded 900ms limit"},
        }
    ),
    "{this is malformed json",
    json.dumps(
        {
            "timestamp": "2026-12-20T10:00:05Z",
            "trace_id": "tr-002",
            "span_id": "sp-200",
            "role": "assistant",
            "model": "claude-3-7-sonnet",
            "latency_ms": 210.0,
            "usage": {"prompt_tokens": 50, "completion_tokens": 30},
            "cost_usd": 0.0015,
            "status": "ok",
        }
    ),
]


class TestCoreLogic(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.log_path = Path(self._tmpdir.name) / "agent.jsonl"
        self.log_path.write_text("\n".join(SAMPLE_LINES) + "\n", encoding="utf-8")

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_analyze_stats(self) -> None:
        stats = server.analyze_stats(str(self.log_path))
        self.assertEqual(stats["files_scanned"], 1)
        self.assertEqual(stats["total_lines"], 5)
        self.assertEqual(stats["valid_records"], 4)
        self.assertEqual(stats["malformed_lines"], 1)
        self.assertEqual(stats["unique_traces"], 2)
        self.assertEqual(stats["errors"]["count"], 1)
        self.assertEqual(stats["tokens"]["input_tokens"], 170)
        self.assertEqual(stats["tokens"]["output_tokens"], 110)
        self.assertEqual(stats["tokens"]["total_tokens"], 280)
        self.assertAlmostEqual(stats["total_cost_usd"], 0.0055, places=6)
        self.assertEqual(stats["latency_ms"]["min_ms"], 150.0)
        self.assertEqual(stats["latency_ms"]["max_ms"], 980.0)
        self.assertIn("gpt-4.1", stats["by_model"])
        self.assertIn("sql_query", stats["by_tool"])

    def test_filter_records_and_projection(self) -> None:
        res = server.filter_records(
            str(self.log_path),
            trace_id="tr-001",
            min_latency_ms=200.0,
            fields=["span_id", "latency_ms", "usage.total_tokens"],
        )
        self.assertEqual(res["matched_count"], 2)
        self.assertEqual(res["returned_count"], 2)
        self.assertEqual(res["records"][0]["span_id"], "sp-root")
        self.assertEqual(res["records"][0]["usage.total_tokens"], 200)
        self.assertEqual(res["records"][1]["span_id"], "sp-tool-2")

    def test_isolate_error_spans_with_context(self) -> None:
        res = server.isolate_error_spans(str(self.log_path), context_lines=1)
        self.assertEqual(res["total_errors"], 1)
        self.assertEqual(res["returned_errors"], 1)
        span = res["error_spans"][0]
        self.assertEqual(span["span_id"], "sp-tool-2")
        self.assertEqual(span["error_type"], "TimeoutError")
        self.assertEqual(len(span["context_before"]), 1)
        self.assertEqual(span["context_before"][0]["span_id"], "sp-tool-1")
        self.assertEqual(len(span["context_after"]), 1)
        self.assertEqual(span["context_after"][0]["span_id"], "sp-200")

    def test_build_trace_tree_and_summary(self) -> None:
        summary = server.build_trace_tree(str(self.log_path))
        self.assertEqual(summary["mode"], "trace_summary")
        self.assertEqual(summary["total_traces"], 2)
        # Erroring trace tr-001 should rank first
        self.assertEqual(summary["traces"][0]["trace_id"], "tr-001")

        tree = server.build_trace_tree(str(self.log_path), trace_id="tr-001")
        self.assertEqual(tree["mode"], "trace_tree")
        self.assertEqual(tree["span_count"], 3)
        self.assertEqual(tree["error_count"], 1)
        self.assertEqual(len(tree["roots"]), 1)
        self.assertEqual(len(tree["roots"][0]["children"]), 2)
        self.assertIn("sp-tool-2", tree["ascii_tree"])
        self.assertIn("ERROR(TimeoutError)", tree["ascii_tree"])


class TestMCPJsonRpc(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.log_path = Path(self._tmpdir.name) / "agent.jsonl"
        self.log_path.write_text("\n".join(SAMPLE_LINES) + "\n", encoding="utf-8")

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_stdio_initialize_list_and_call(self) -> None:
        requests = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "jsonl_stats", "arguments": {"path": str(self.log_path)}},
            },
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "jsonl_error_spans", "arguments": {"path": str(self.log_path), "context_lines": 1}},
            },
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {"name": "nonexistent_tool", "arguments": {}},
            },
        ]
        stdin = io.StringIO("\n".join(json.dumps(r) for r in requests) + "\n")
        stdout = io.StringIO()

        rc = server.run_mcp_stdio(stdin=stdin, stdout=stdout)
        self.assertEqual(rc, 0)

        responses = [json.loads(line) for line in stdout.getvalue().splitlines() if line.strip()]
        # Notification produces no response, so 5 responses total
        self.assertEqual(len(responses), 5)

        # 1. initialize
        self.assertEqual(responses[0]["id"], 1)
        self.assertEqual(responses[0]["result"]["serverInfo"]["name"], server.SERVER_NAME)

        # 2. tools/list
        self.assertEqual(responses[1]["id"], 2)
        tool_names = [t["name"] for t in responses[1]["result"]["tools"]]
        self.assertEqual(tool_names, ["jsonl_stats", "jsonl_filter", "jsonl_error_spans", "jsonl_trace_tree"])

        # 3. tools/call -> jsonl_stats
        self.assertEqual(responses[2]["id"], 3)
        self.assertFalse(responses[2]["result"]["isError"])
        stats_payload = json.loads(responses[2]["result"]["content"][0]["text"])
        self.assertEqual(stats_payload["tokens"]["total_tokens"], 280)

        # 4. tools/call -> jsonl_error_spans
        self.assertEqual(responses[3]["id"], 4)
        self.assertFalse(responses[3]["result"]["isError"])
        err_payload = json.loads(responses[3]["result"]["content"][0]["text"])
        self.assertEqual(err_payload["total_errors"], 1)

        # 5. tools/call -> unknown tool returns JSON-RPC -32602
        self.assertEqual(responses[4]["id"], 5)
        self.assertEqual(responses[4]["error"]["code"], -32602)


if __name__ == "__main__":
    unittest.main()
