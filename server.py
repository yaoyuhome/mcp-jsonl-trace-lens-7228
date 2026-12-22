#!/usr/bin/env python3
"""mcp-jsonl-trace-lens-7228: Zero-dependency CLI & JSON-RPC 2.0 stdio MCP server.

Streams, filters, aggregates token/latency statistics, reconstructs trace call
trees, and isolates error spans across large JSONL AI agent transcripts.
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import glob
import io
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any, Iterator

__version__ = "0.1.0"
SERVER_NAME = "mcp-jsonl-trace-lens-7228"
MCP_PROTOCOL_VERSION = "2024-11-05"

ERROR_STATUSES = frozenset({"error", "failed", "failure", "exception", "timeout", "aborted"})
ERROR_LEVELS = frozenset({"error", "err", "critical", "fatal", "panic"})


# ---------------------------------------------------------------------------
# Path & Streaming Utilities
# ---------------------------------------------------------------------------


def resolve_jsonl_paths(target: str) -> list[Path]:
    """Resolve a file path, directory, or glob pattern into sorted JSONL paths."""
    if any(ch in target for ch in ("*", "?", "[")):
        matches = sorted(Path(p) for p in glob.glob(target, recursive=True) if os.path.isfile(p))
        if not matches:
            raise FileNotFoundError(f"No files matched pattern: {target}")
        return matches

    p = Path(target)
    if not p.exists():
        raise FileNotFoundError(f"Path not found: {target}")
    if p.is_file():
        return [p]
    if p.is_dir():
        files = sorted(
            f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in {".jsonl", ".ndjson", ".log"}
        )
        if not files:
            raise FileNotFoundError(f"No .jsonl/.ndjson/.log files found in directory: {target}")
        return files
    raise ValueError(f"Unsupported path type: {target}")


def iter_jsonl_records(paths: list[Path]) -> Iterator[tuple[str, int, dict[str, Any] | None, str | None]]:
    """Stream JSONL records line-by-line with O(1) memory overhead.

    Yields: (file_path, line_number_1based, parsed_dict_or_none, parse_error_or_none)
    """
    for path in paths:
        path_str = str(path)
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line_no, raw_line in enumerate(fh, start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    obj = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    yield path_str, line_no, None, f"JSONDecodeError: {exc.msg}"
                    continue
                if not isinstance(obj, dict):
                    yield path_str, line_no, None, f"Expected JSON object, got {type(obj).__name__}"
                    continue
                yield path_str, line_no, obj, None


# ---------------------------------------------------------------------------
# Schema-Agnostic Field Extraction Helpers
# ---------------------------------------------------------------------------


def _as_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val) if math.isfinite(val) else None
    if isinstance(val, str):
        try:
            f = float(val.strip())
            return f if math.isfinite(f) else None
        except ValueError:
            return None
    return None


def _as_int(val: Any) -> int | None:
    f = _as_float(val)
    return int(round(f)) if f is not None else None


def parse_timestamp(val: Any) -> float | None:
    """Parse ISO-8601 string or epoch seconds/ms into Unix timestamp seconds."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        if not math.isfinite(f):
            return None
        # Heuristic: > 1e12 is likely milliseconds, > 1e15 is microseconds
        if f > 1e15:
            return f / 1_000_000.0
        if f > 1e12:
            return f / 1_000.0
        return f
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        # Try numeric string first
        num = _as_float(s)
        if num is not None:
            return parse_timestamp(num)
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        try:
            parsed = dt.datetime.fromisoformat(s)
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=dt.timezone.utc)
            return parsed.timestamp()
        except ValueError:
            return None
    return None


def format_timestamp(epoch_s: float | None) -> str | None:
    if epoch_s is None:
        return None
    return dt.datetime.fromtimestamp(epoch_s, tz=dt.timezone.utc).isoformat().replace("+00:00", "Z")


def extract_timestamp(rec: dict[str, Any]) -> float | None:
    for key in ("timestamp", "ts", "created_at", "time", "start_time", "started_at", "end_time"):
        if key in rec:
            ts = parse_timestamp(rec[key])
            if ts is not None:
                return ts
    return None


def extract_trace_id(rec: dict[str, Any]) -> str | None:
    for key in ("trace_id", "traceId", "session_id", "sessionId", "run_id", "runId", "conversation_id"):
        val = rec.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
        if isinstance(val, int) and not isinstance(val, bool):
            return str(val)
    ctx = rec.get("context")
    if isinstance(ctx, dict):
        for key in ("trace_id", "traceId"):
            val = ctx.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    return None


def extract_span_id(rec: dict[str, Any]) -> str | None:
    for key in ("span_id", "spanId", "id", "event_id", "call_id"):
        val = rec.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
        if isinstance(val, int) and not isinstance(val, bool):
            return str(val)
    return None


def extract_parent_span_id(rec: dict[str, Any]) -> str | None:
    for key in ("parent_span_id", "parentSpanId", "parent_id", "parentId"):
        val = rec.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
        if isinstance(val, int) and not isinstance(val, bool):
            return str(val)
    return None


def extract_model(rec: dict[str, Any]) -> str | None:
    for key in ("model", "model_name", "model_id"):
        val = rec.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    meta = rec.get("metadata")
    if isinstance(meta, dict):
        val = meta.get("model")
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def extract_role_or_event(rec: dict[str, Any]) -> str:
    for key in ("role", "event", "type", "kind"):
        val = rec.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return "unknown"


def extract_tool(rec: dict[str, Any]) -> str | None:
    for key in ("tool", "tool_name", "function", "name"):
        val = rec.get(key)
        if isinstance(val, str) and val.strip():
            # Avoid treating generic message names if role is not tool unless explicit tool key
            if key in ("tool", "tool_name") or rec.get("type") in ("tool_call", "tool_result", "tool") or rec.get("role") == "tool":
                return val.strip()
    tool_call = rec.get("tool_call")
    if isinstance(tool_call, dict):
        name = tool_call.get("name")
        if isinstance(name, str) and name.strip():
            return name.strip()
    return None


def extract_level(rec: dict[str, Any]) -> str | None:
    for key in ("level", "severity"):
        val = rec.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip().lower()
    return None


def extract_status(rec: dict[str, Any]) -> str | None:
    val = rec.get("status")
    if isinstance(val, str) and val.strip():
        return val.strip().lower()
    if rec.get("ok") is False or rec.get("is_error") is True:
        return "error"
    if rec.get("ok") is True:
        return "ok"
    return None


def extract_tokens(rec: dict[str, Any]) -> dict[str, int]:
    """Extract normalized token counts from usage dicts or top-level keys."""
    usage = rec.get("usage")
    src = usage if isinstance(usage, dict) else rec

    inp = _as_int(src.get("input_tokens"))
    if inp is None:
        inp = _as_int(src.get("prompt_tokens"))
    out = _as_int(src.get("output_tokens"))
    if out is None:
        out = _as_int(src.get("completion_tokens"))
    cache_read = _as_int(src.get("cache_read_input_tokens"))
    if cache_read is None:
        cache_read = _as_int(src.get("cached_tokens"))
    cache_write = _as_int(src.get("cache_creation_input_tokens"))
    total = _as_int(src.get("total_tokens"))

    inp_i = inp or 0
    out_i = out or 0
    cr_i = cache_read or 0
    cw_i = cache_write or 0
    if total is None:
        total = inp_i + out_i

    return {
        "input_tokens": inp_i,
        "output_tokens": out_i,
        "cache_read_tokens": cr_i,
        "cache_write_tokens": cw_i,
        "total_tokens": total,
    }


def extract_cost_usd(rec: dict[str, Any]) -> float:
    for key in ("cost_usd", "cost"):
        val = _as_float(rec.get(key))
        if val is not None:
            return val
    usage = rec.get("usage")
    if isinstance(usage, dict):
        for key in ("cost_usd", "cost"):
            val = _as_float(usage.get(key))
            if val is not None:
                return val
    return 0.0


def extract_latency_ms(rec: dict[str, Any]) -> float | None:
    for key in ("latency_ms", "duration_ms", "elapsed_ms"):
        val = _as_float(rec.get(key))
        if val is not None and val >= 0:
            return val
    for key in ("latency_s", "duration_s", "elapsed_s", "duration"):
        val = _as_float(rec.get(key))
        if val is not None and val >= 0:
            return val * 1000.0
    start = parse_timestamp(rec.get("start_time") or rec.get("started_at"))
    end = parse_timestamp(rec.get("end_time") or rec.get("ended_at"))
    if start is not None and end is not None and end >= start:
        return (end - start) * 1000.0
    return None


def extract_error_info(rec: dict[str, Any]) -> tuple[bool, str | None, str | None]:
    """Return (is_error, error_type, error_message)."""
    err = rec.get("error")
    if isinstance(err, dict):
        etype = str(err.get("type") or err.get("code") or err.get("name") or "Error")
        emsg = str(err.get("message") or err.get("detail") or json.dumps(err, ensure_ascii=False))
        return True, etype, emsg
    if isinstance(err, str) and err.strip():
        return True, str(rec.get("error_type") or "Error"), err.strip()
    if err is True:
        return True, str(rec.get("error_type") or "Error"), str(rec.get("message") or "Unknown error")

    exc = rec.get("exception")
    if isinstance(exc, str) and exc.strip():
        return True, "Exception", exc.strip()

    status = extract_status(rec)
    level = extract_level(rec)
    if (status in ERROR_STATUSES) or (level in ERROR_LEVELS) or rec.get("is_error") is True or rec.get("ok") is False:
        msg = rec.get("message") or rec.get("stderr") or rec.get("output") or rec.get("content") or f"status={status or level}"
        if not isinstance(msg, str):
            msg = json.dumps(msg, ensure_ascii=False)
        return True, str(rec.get("error_type") or status or level or "Error"), msg[:500]

    return False, None, None


def extract_dot_field(rec: dict[str, Any], path: str) -> Any:
    """Resolve a dot-separated field path like 'usage.total_tokens'."""
    cur: Any = rec
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur


def percentile(sorted_values: list[float], p: float) -> float | None:
    """Compute linear-interpolated percentile (p in 0..100) from sorted values."""
    if not sorted_values:
        return None
    n = len(sorted_values)
    if n == 1:
        return round(sorted_values[0], 3)
    k = (p / 100.0) * (n - 1)
    lo = int(math.floor(k))
    hi = int(math.ceil(k))
    if lo == hi:
        return round(sorted_values[lo], 3)
    val = sorted_values[lo] + (k - lo) * (sorted_values[hi] - sorted_values[lo])
    return round(val, 3)


def _matches_filters(
    rec: dict[str, Any],
    *,
    trace_id: str | None = None,
    model: str | None = None,
    role: str | None = None,
    tool: str | None = None,
    level: str | None = None,
    status: str | None = None,
    errors_only: bool = False,
    min_latency_ms: float | None = None,
    min_tokens: int | None = None,
    contains: str | None = None,
    regex: re.Pattern[str] | None = None,
    since_ts: float | None = None,
    until_ts: float | None = None,
) -> bool:
    if trace_id and extract_trace_id(rec) != trace_id:
        return False
    if model and extract_model(rec) != model:
        return False
    if role and extract_role_or_event(rec) != role:
        return False
    if tool and extract_tool(rec) != tool:
        return False
    if level and extract_level(rec) != level.lower():
        return False
    if status and extract_status(rec) != status.lower():
        return False
    if errors_only:
        is_err, _, _ = extract_error_info(rec)
        if not is_err:
            return False
    if min_latency_ms is not None:
        lat = extract_latency_ms(rec)
        if lat is None or lat < min_latency_ms:
            return False
    if min_tokens is not None:
        tok = extract_tokens(rec)["total_tokens"]
        if tok < min_tokens:
            return False
    if since_ts is not None or until_ts is not None:
        ts = extract_timestamp(rec)
        if ts is None:
            return False
        if since_ts is not None and ts < since_ts:
            return False
        if until_ts is not None and ts > until_ts:
            return False
    if contains is not None or regex is not None:
        serialized = json.dumps(rec, ensure_ascii=False)
        if contains is not None and contains.lower() not in serialized.lower():
            return False
        if regex is not None and not regex.search(serialized):
            return False
    return True


# ---------------------------------------------------------------------------
# Core Analysis Functions
# ---------------------------------------------------------------------------


def analyze_stats(
    path: str,
    *,
    trace_id: str | None = None,
    model: str | None = None,
    role: str | None = None,
    tool: str | None = None,
    level: str | None = None,
    since: str | None = None,
    until: str | None = None,
) -> dict[str, Any]:
    """Stream JSONL files and aggregate token, cost, latency, and error stats."""
    paths = resolve_jsonl_paths(path)
    since_ts = parse_timestamp(since) if since else None
    until_ts = parse_timestamp(until) if until else None

    total_lines = 0
    valid_records = 0
    matched_records = 0
    malformed_lines = 0
    error_count = 0

    tokens_total = {
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_read_tokens": 0,
        "cache_write_tokens": 0,
        "total_tokens": 0,
    }
    total_cost_usd = 0.0
    latencies: list[float] = []

    by_model: dict[str, dict[str, Any]] = {}
    by_role: collections.Counter[str] = collections.Counter()
    by_tool: collections.Counter[str] = collections.Counter()
    by_status: collections.Counter[str] = collections.Counter()
    unique_traces: set[str] = set()

    first_ts: float | None = None
    last_ts: float | None = None

    for _, _, rec, err in iter_jsonl_records(paths):
        total_lines += 1
        if err is not None or rec is None:
            malformed_lines += 1
            continue
        valid_records += 1

        if not _matches_filters(
            rec,
            trace_id=trace_id,
            model=model,
            role=role,
            tool=tool,
            level=level,
            since_ts=since_ts,
            until_ts=until_ts,
        ):
            continue

        matched_records += 1

        ts = extract_timestamp(rec)
        if ts is not None:
            if first_ts is None or ts < first_ts:
                first_ts = ts
            if last_ts is None or ts > last_ts:
                last_ts = ts

        tid = extract_trace_id(rec)
        if tid:
            unique_traces.add(tid)

        tok = extract_tokens(rec)
        for k, v in tok.items():
            tokens_total[k] += v

        cost = extract_cost_usd(rec)
        total_cost_usd += cost

        lat = extract_latency_ms(rec)
        if lat is not None:
            latencies.append(lat)

        is_err, _, _ = extract_error_info(rec)
        if is_err:
            error_count += 1

        rec_model = extract_model(rec)
        if rec_model:
            mstat = by_model.setdefault(
                rec_model,
                {
                    "records": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "total_tokens": 0,
                    "cost_usd": 0.0,
                    "errors": 0,
                    "_latencies": [],
                },
            )
            mstat["records"] += 1
            mstat["input_tokens"] += tok["input_tokens"]
            mstat["output_tokens"] += tok["output_tokens"]
            mstat["total_tokens"] += tok["total_tokens"]
            mstat["cost_usd"] += cost
            if is_err:
                mstat["errors"] += 1
            if lat is not None:
                mstat["_latencies"].append(lat)

        by_role[extract_role_or_event(rec)] += 1
        rec_tool = extract_tool(rec)
        if rec_tool:
            by_tool[rec_tool] += 1
        rec_status = extract_status(rec) or ("error" if is_err else "ok")
        by_status[rec_status] += 1

    latencies.sort()
    latency_summary = {
        "count": len(latencies),
        "min_ms": round(latencies[0], 3) if latencies else None,
        "mean_ms": round(sum(latencies) / len(latencies), 3) if latencies else None,
        "p50_ms": percentile(latencies, 50),
        "p95_ms": percentile(latencies, 95),
        "p99_ms": percentile(latencies, 99),
        "max_ms": round(latencies[-1], 3) if latencies else None,
    }

    model_breakdown: dict[str, Any] = {}
    for m_name, mstat in sorted(by_model.items(), key=lambda kv: kv[1]["total_tokens"], reverse=True):
        mlats = sorted(mstat.pop("_latencies"))
        mstat["cost_usd"] = round(mstat["cost_usd"], 6)
        mstat["p50_latency_ms"] = percentile(mlats, 50)
        mstat["p95_latency_ms"] = percentile(mlats, 95)
        model_breakdown[m_name] = mstat

    return {
        "files_scanned": len(paths),
        "total_lines": total_lines,
        "valid_records": valid_records,
        "matched_records": matched_records,
        "malformed_lines": malformed_lines,
        "unique_traces": len(unique_traces),
        "errors": {
            "count": error_count,
            "rate": round(error_count / matched_records, 4) if matched_records else 0.0,
        },
        "tokens": tokens_total,
        "total_cost_usd": round(total_cost_usd, 6),
        "latency_ms": latency_summary,
        "time_range": {
            "first": format_timestamp(first_ts),
            "last": format_timestamp(last_ts),
            "span_ms": round((last_ts - first_ts) * 1000.0, 3) if (first_ts is not None and last_ts is not None) else None,
        },
        "by_model": model_breakdown,
        "by_role_or_event": dict(by_role.most_common(20)),
        "by_tool": dict(by_tool.most_common(20)),
        "by_status": dict(by_status.most_common(20)),
    }


def filter_records(
    path: str,
    *,
    trace_id: str | None = None,
    model: str | None = None,
    role: str | None = None,
    tool: str | None = None,
    level: str | None = None,
    status: str | None = None,
    errors_only: bool = False,
    min_latency_ms: float | None = None,
    min_tokens: int | None = None,
    contains: str | None = None,
    regex: str | None = None,
    since: str | None = None,
    until: str | None = None,
    fields: list[str] | None = None,
    limit: int = 50,
    offset: int = 0,
) -> dict[str, Any]:
    """Stream and filter JSONL records with pagination and optional field projection."""
    paths = resolve_jsonl_paths(path)
    since_ts = parse_timestamp(since) if since else None
    until_ts = parse_timestamp(until) if until else None
    compiled_re = re.compile(regex) if regex else None

    limit = max(1, min(int(limit), 500))
    offset = max(0, int(offset))

    scanned_lines = 0
    matched_count = 0
    results: list[dict[str, Any]] = []
    truncated = False

    for file_str, line_no, rec, err in iter_jsonl_records(paths):
        scanned_lines += 1
        if err is not None or rec is None:
            continue

        if not _matches_filters(
            rec,
            trace_id=trace_id,
            model=model,
            role=role,
            tool=tool,
            level=level,
            status=status,
            errors_only=errors_only,
            min_latency_ms=min_latency_ms,
            min_tokens=min_tokens,
            contains=contains,
            regex=compiled_re,
            since_ts=since_ts,
            until_ts=until_ts,
        ):
            continue

        matched_count += 1
        if matched_count <= offset:
            continue
        if len(results) >= limit:
            truncated = True
            continue

        if fields:
            projected = {f: extract_dot_field(rec, f) for f in fields}
            projected["_file"] = file_str
            projected["_line"] = line_no
            results.append(projected)
        else:
            item = dict(rec)
            item["_file"] = file_str
            item["_line"] = line_no
            results.append(item)

    return {
        "files_scanned": len(paths),
        "scanned_lines": scanned_lines,
        "matched_count": matched_count,
        "returned_count": len(results),
        "offset": offset,
        "limit": limit,
        "truncated": truncated,
        "records": results,
    }


def isolate_error_spans(
    path: str,
    *,
    trace_id: str | None = None,
    model: str | None = None,
    tool: str | None = None,
    context_lines: int = 2,
    limit: int = 50,
) -> dict[str, Any]:
    """Isolate error spans with surrounding context and grouped error signatures."""
    paths = resolve_jsonl_paths(path)
    context_lines = max(0, min(int(context_lines), 10))
    limit = max(1, min(int(limit), 200))

    error_spans: list[dict[str, Any]] = []
    signature_counts: collections.Counter[str] = collections.Counter()
    total_errors = 0
    scanned_lines = 0

    for file_path in paths:
        file_str = str(file_path)
        before_buf: collections.deque[dict[str, Any]] = collections.deque(maxlen=context_lines)
        pending_after: list[tuple[dict[str, Any], int]] = []

        for _, line_no, rec, err in iter_jsonl_records([file_path]):
            scanned_lines += 1
            if err is not None or rec is None:
                continue

            compact = {
                "line": line_no,
                "timestamp": format_timestamp(extract_timestamp(rec)),
                "trace_id": extract_trace_id(rec),
                "span_id": extract_span_id(rec),
                "role_or_event": extract_role_or_event(rec),
                "tool": extract_tool(rec),
                "model": extract_model(rec),
                "status": extract_status(rec),
                "latency_ms": extract_latency_ms(rec),
            }

            # Fill trailing context for previously captured errors in this file
            still_pending: list[tuple[dict[str, Any], int]] = []
            for err_entry, remaining in pending_after:
                if remaining > 0:
                    err_entry["context_after"].append(compact)
                    if remaining - 1 > 0:
                        still_pending.append((err_entry, remaining - 1))
            pending_after = still_pending

            if _matches_filters(rec, trace_id=trace_id, model=model, tool=tool, errors_only=True):
                _, etype, emsg = extract_error_info(rec)
                total_errors += 1
                sig = f"{etype}: {(emsg or '')[:120]}"
                signature_counts[sig] += 1

                if len(error_spans) < limit:
                    entry: dict[str, Any] = {
                        "file": file_str,
                        "line": line_no,
                        "timestamp": compact["timestamp"],
                        "trace_id": compact["trace_id"],
                        "span_id": compact["span_id"],
                        "parent_span_id": extract_parent_span_id(rec),
                        "role_or_event": compact["role_or_event"],
                        "model": compact["model"],
                        "tool": compact["tool"],
                        "latency_ms": compact["latency_ms"],
                        "tokens": extract_tokens(rec)["total_tokens"],
                        "error_type": etype,
                        "error_message": emsg,
                    }
                    if context_lines > 0:
                        entry["context_before"] = list(before_buf)
                        entry["context_after"] = []
                        pending_after.append((entry, context_lines))
                    error_spans.append(entry)

            if context_lines > 0:
                before_buf.append(compact)

    return {
        "files_scanned": len(paths),
        "scanned_lines": scanned_lines,
        "total_errors": total_errors,
        "returned_errors": len(error_spans),
        "truncated": total_errors > len(error_spans),
        "error_signatures": [
            {"signature": sig, "count": cnt} for sig, cnt in signature_counts.most_common(20)
        ],
        "error_spans": error_spans,
    }


def _render_ascii_tree(nodes: list[dict[str, Any]], prefix: str = "") -> list[str]:
    lines: list[str] = []
    for idx, node in enumerate(nodes):
        is_last = idx == len(nodes) - 1
        connector = "└─ " if is_last else "├─ "
        label_parts = [node.get("role_or_event") or "span"]
        if node.get("tool"):
            label_parts.append(f"tool={node['tool']}")
        if node.get("model"):
            label_parts.append(f"model={node['model']}")
        if node.get("latency_ms") is not None:
            label_parts.append(f"{node['latency_ms']:.1f}ms")
        if node.get("total_tokens"):
            label_parts.append(f"{node['total_tokens']}tok")
        if node.get("is_error"):
            label_parts.append(f"ERROR({node.get('error_type')})")
        lines.append(f"{prefix}{connector}[{node['span_id']}] " + " | ".join(label_parts))
        child_prefix = prefix + ("   " if is_last else "│  ")
        children = node.get("children") or []
        if children:
            lines.extend(_render_ascii_tree(children, child_prefix))
    return lines


def build_trace_tree(
    path: str,
    *,
    trace_id: str | None = None,
    limit: int = 10,
) -> dict[str, Any]:
    """Reconstruct call chain tree for a trace_id, or summarize top traces if omitted."""
    paths = resolve_jsonl_paths(path)
    limit = max(1, min(int(limit), 100))

    if not trace_id:
        traces: dict[str, dict[str, Any]] = {}
        for _, _, rec, err in iter_jsonl_records(paths):
            if err is not None or rec is None:
                continue
            tid = extract_trace_id(rec) or "<no_trace_id>"
            tstat = traces.setdefault(
                tid,
                {
                    "trace_id": tid,
                    "spans": 0,
                    "errors": 0,
                    "total_tokens": 0,
                    "total_latency_ms": 0.0,
                    "cost_usd": 0.0,
                    "first_ts": None,
                    "last_ts": None,
                },
            )
            tstat["spans"] += 1
            is_err, _, _ = extract_error_info(rec)
            if is_err:
                tstat["errors"] += 1
            tstat["total_tokens"] += extract_tokens(rec)["total_tokens"]
            tstat["cost_usd"] += extract_cost_usd(rec)
            lat = extract_latency_ms(rec)
            if lat is not None:
                tstat["total_latency_ms"] += lat
            ts = extract_timestamp(rec)
            if ts is not None:
                if tstat["first_ts"] is None or ts < tstat["first_ts"]:
                    tstat["first_ts"] = ts
                if tstat["last_ts"] is None or ts > tstat["last_ts"]:
                    tstat["last_ts"] = ts

        ranked = sorted(
            traces.values(),
            key=lambda x: (x["errors"] > 0, x["total_latency_ms"], x["total_tokens"]),
            reverse=True,
        )[:limit]
        for item in ranked:
            item["total_latency_ms"] = round(item["total_latency_ms"], 3)
            item["cost_usd"] = round(item["cost_usd"], 6)
            item["first_timestamp"] = format_timestamp(item.pop("first_ts"))
            item["last_timestamp"] = format_timestamp(item.pop("last_ts"))

        return {
            "mode": "trace_summary",
            "total_traces": len(traces),
            "returned_traces": len(ranked),
            "traces": ranked,
        }

    # Reconstruct full span tree for the specified trace_id
    nodes_by_id: dict[str, dict[str, Any]] = {}
    ordered_nodes: list[dict[str, Any]] = []
    total_tokens = 0
    total_cost = 0.0
    total_latency = 0.0
    error_count = 0

    for file_str, line_no, rec, err in iter_jsonl_records(paths):
        if err is not None or rec is None:
            continue
        if extract_trace_id(rec) != trace_id:
            continue
        sid = extract_span_id(rec) or f"line-{line_no}"
        pid = extract_parent_span_id(rec)
        tok = extract_tokens(rec)
        lat = extract_latency_ms(rec)
        cost = extract_cost_usd(rec)
        is_err, etype, emsg = extract_error_info(rec)

        total_tokens += tok["total_tokens"]
        total_cost += cost
        if lat is not None:
            total_latency += lat
        if is_err:
            error_count += 1

        node: dict[str, Any] = {
            "span_id": sid,
            "parent_span_id": pid,
            "file": file_str,
            "line": line_no,
            "timestamp": format_timestamp(extract_timestamp(rec)),
            "role_or_event": extract_role_or_event(rec),
            "model": extract_model(rec),
            "tool": extract_tool(rec),
            "latency_ms": lat,
            "total_tokens": tok["total_tokens"],
            "cost_usd": round(cost, 6) if cost else 0.0,
            "is_error": is_err,
            "error_type": etype,
            "error_message": emsg,
            "children": [],
        }
        # Avoid key collision if duplicate span_id appears
        unique_sid = sid if sid not in nodes_by_id else f"{sid}#{line_no}"
        node["span_id"] = unique_sid
        nodes_by_id[unique_sid] = node
        ordered_nodes.append(node)

    roots: list[dict[str, Any]] = []
    for node in ordered_nodes:
        pid = node["parent_span_id"]
        if pid and pid in nodes_by_id and pid != node["span_id"]:
            nodes_by_id[pid]["children"].append(node)
        else:
            roots.append(node)

    ascii_tree = "\n".join(_render_ascii_tree(roots)) if roots else ""
    return {
        "mode": "trace_tree",
        "trace_id": trace_id,
        "span_count": len(ordered_nodes),
        "error_count": error_count,
        "total_tokens": total_tokens,
        "total_latency_ms": round(total_latency, 3),
        "total_cost_usd": round(total_cost, 6),
        "ascii_tree": ascii_tree,
        "roots": roots,
    }


# ---------------------------------------------------------------------------
# MCP JSON-RPC 2.0 Tool Definitions & Handler
# ---------------------------------------------------------------------------

MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "jsonl_stats",
        "description": (
            "Stream one or more JSONL AI agent transcript/log files and aggregate token usage, "
            "cost, latency percentiles (p50/p95/p99), error rates, and breakdowns by model/role/tool."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path, directory, or glob pattern of JSONL logs."},
                "trace_id": {"type": "string", "description": "Optional trace/session ID filter."},
                "model": {"type": "string", "description": "Optional model name filter."},
                "role": {"type": "string", "description": "Optional role or event type filter."},
                "tool": {"type": "string", "description": "Optional tool name filter."},
                "level": {"type": "string", "description": "Optional log level filter (e.g. error, info)."},
                "since": {"type": "string", "description": "Optional ISO-8601 or epoch start timestamp."},
                "until": {"type": "string", "description": "Optional ISO-8601 or epoch end timestamp."},
            },
            "required": ["path"],
        },
    },
    {
        "name": "jsonl_filter",
        "description": (
            "Stream and filter records from large JSONL agent logs by trace_id, model, role, tool, "
            "latency/token thresholds, substring/regex, or error status, with pagination and field projection."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path, directory, or glob pattern of JSONL logs."},
                "trace_id": {"type": "string"},
                "model": {"type": "string"},
                "role": {"type": "string"},
                "tool": {"type": "string"},
                "level": {"type": "string"},
                "status": {"type": "string"},
                "errors_only": {"type": "boolean", "default": False},
                "min_latency_ms": {"type": "number"},
                "min_tokens": {"type": "integer"},
                "contains": {"type": "string", "description": "Case-insensitive substring match across JSON record."},
                "regex": {"type": "string", "description": "Regular expression match across JSON record."},
                "since": {"type": "string"},
                "until": {"type": "string"},
                "fields": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional dot-path fields to project (e.g. ['trace_id', 'usage.total_tokens']).",
                },
                "limit": {"type": "integer", "default": 50},
                "offset": {"type": "integer", "default": 0},
            },
            "required": ["path"],
        },
    },
    {
        "name": "jsonl_error_spans",
        "description": (
            "Isolate error spans across JSONL agent logs, group them by error signature, "
            "and attach surrounding before/after context records."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path, directory, or glob pattern of JSONL logs."},
                "trace_id": {"type": "string"},
                "model": {"type": "string"},
                "tool": {"type": "string"},
                "context_lines": {"type": "integer", "default": 2, "description": "Neighboring records before/after each error (0-10)."},
                "limit": {"type": "integer", "default": 50},
            },
            "required": ["path"],
        },
    },
    {
        "name": "jsonl_trace_tree",
        "description": (
            "Reconstruct the hierarchical span call tree (with ASCII visualization) for a specific trace_id, "
            "or summarize top erroring/slowest traces when trace_id is omitted."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path, directory, or glob pattern of JSONL logs."},
                "trace_id": {"type": "string", "description": "Trace ID to reconstruct. Omit to list top traces."},
                "limit": {"type": "integer", "default": 10, "description": "Max traces returned in summary mode."},
            },
            "required": ["path"],
        },
    },
]


def dispatch_tool_call(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Execute a named MCP tool with validated arguments."""
    if not isinstance(arguments, dict):
        raise ValueError("Tool arguments must be a JSON object")

    if name == "jsonl_stats":
        if "path" not in arguments:
            raise ValueError("Missing required argument: path")
        return analyze_stats(
            path=str(arguments["path"]),
            trace_id=arguments.get("trace_id"),
            model=arguments.get("model"),
            role=arguments.get("role"),
            tool=arguments.get("tool"),
            level=arguments.get("level"),
            since=arguments.get("since"),
            until=arguments.get("until"),
        )

    if name == "jsonl_filter":
        if "path" not in arguments:
            raise ValueError("Missing required argument: path")
        return filter_records(
            path=str(arguments["path"]),
            trace_id=arguments.get("trace_id"),
            model=arguments.get("model"),
            role=arguments.get("role"),
            tool=arguments.get("tool"),
            level=arguments.get("level"),
            status=arguments.get("status"),
            errors_only=bool(arguments.get("errors_only", False)),
            min_latency_ms=arguments.get("min_latency_ms"),
            min_tokens=arguments.get("min_tokens"),
            contains=arguments.get("contains"),
            regex=arguments.get("regex"),
            since=arguments.get("since"),
            until=arguments.get("until"),
            fields=arguments.get("fields"),
            limit=int(arguments.get("limit", 50)),
            offset=int(arguments.get("offset", 0)),
        )

    if name == "jsonl_error_spans":
        if "path" not in arguments:
            raise ValueError("Missing required argument: path")
        return isolate_error_spans(
            path=str(arguments["path"]),
            trace_id=arguments.get("trace_id"),
            model=arguments.get("model"),
            tool=arguments.get("tool"),
            context_lines=int(arguments.get("context_lines", 2)),
            limit=int(arguments.get("limit", 50)),
        )

    if name == "jsonl_trace_tree":
        if "path" not in arguments:
            raise ValueError("Missing required argument: path")
        return build_trace_tree(
            path=str(arguments["path"]),
            trace_id=arguments.get("trace_id"),
            limit=int(arguments.get("limit", 10)),
        )

    raise KeyError(f"Unknown tool: {name}")


def _jsonrpc_error(req_id: Any, code: int, message: str, data: Any = None) -> dict[str, Any]:
    err: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": req_id, "error": err}


def handle_jsonrpc_message(msg: Any) -> dict[str, Any] | None:
    """Process a single parsed JSON-RPC 2.0 message and return a response dict or None."""
    if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0" or "method" not in msg:
        req_id = msg.get("id") if isinstance(msg, dict) else None
        return _jsonrpc_error(req_id, -32600, "Invalid Request")

    method = msg["method"]
    req_id = msg.get("id")
    params = msg.get("params") or {}

    # Notifications (no "id" field) must not produce a response
    if "id" not in msg:
        return None

    if method == "initialize":
        client_version = params.get("protocolVersion") if isinstance(params, dict) else None
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": client_version or MCP_PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": SERVER_NAME, "version": __version__},
            },
        }

    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": MCP_TOOLS}}

    if method == "tools/call":
        if not isinstance(params, dict) or not isinstance(params.get("name"), str):
            return _jsonrpc_error(req_id, -32602, "Invalid params: 'name' is required")
        tool_name = params["name"]
        tool_args = params.get("arguments") or {}
        try:
            result = dispatch_tool_call(tool_name, tool_args)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False, indent=2)}],
                    "isError": False,
                },
            }
        except KeyError as exc:
            return _jsonrpc_error(req_id, -32602, str(exc))
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps({"error": str(exc)}, ensure_ascii=False)}],
                    "isError": True,
                },
            }

    return _jsonrpc_error(req_id, -32601, f"Method not found: {method}")


def run_mcp_stdio(
    stdin: io.TextIOBase | None = None,
    stdout: io.TextIOBase | None = None,
) -> int:
    """Run the JSON-RPC 2.0 MCP server over stdio (newline-delimited JSON)."""
    in_stream = stdin or sys.stdin
    out_stream = stdout or sys.stdout

    for raw_line in in_stream:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            resp = _jsonrpc_error(None, -32700, f"Parse error: {exc.msg}")
            out_stream.write(json.dumps(resp, ensure_ascii=False) + "\n")
            out_stream.flush()
            continue

        resp = handle_jsonrpc_message(msg)
        if resp is not None:
            out_stream.write(json.dumps(resp, ensure_ascii=False) + "\n")
            out_stream.flush()

    return 0


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mcp-jsonl-trace-lens",
        description=(
            "Zero-dependency CLI & stdio MCP server for streaming, filtering, "
            "aggregating token/latency stats, and isolating error spans across JSONL AI agent logs."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "--mcp",
        action="store_true",
        help="Run as a JSON-RPC 2.0 stdio MCP server (shorthand for the 'mcp' subcommand).",
    )

    sub = parser.add_subparsers(dest="command")

    # mcp
    sub.add_parser("mcp", help="Start the JSON-RPC 2.0 stdio MCP server.")

    # stats
    p_stats = sub.add_parser("stats", help="Aggregate token, cost, latency, and error statistics.")
    p_stats.add_argument("path", help="JSONL file, directory, or glob pattern.")
    p_stats.add_argument("--trace-id", dest="trace_id")
    p_stats.add_argument("--model")
    p_stats.add_argument("--role")
    p_stats.add_argument("--tool")
    p_stats.add_argument("--level")
    p_stats.add_argument("--since")
    p_stats.add_argument("--until")

    # filter
    p_filter = sub.add_parser("filter", help="Filter JSONL records with pagination and field projection.")
    p_filter.add_argument("path", help="JSONL file, directory, or glob pattern.")
    p_filter.add_argument("--trace-id", dest="trace_id")
    p_filter.add_argument("--model")
    p_filter.add_argument("--role")
    p_filter.add_argument("--tool")
    p_filter.add_argument("--level")
    p_filter.add_argument("--status")
    p_filter.add_argument("--errors-only", action="store_true")
    p_filter.add_argument("--min-latency-ms", type=float)
    p_filter.add_argument("--min-tokens", type=int)
    p_filter.add_argument("--contains")
    p_filter.add_argument("--regex")
    p_filter.add_argument("--since")
    p_filter.add_argument("--until")
    p_filter.add_argument("--fields", help="Comma-separated dot-path fields to project.")
    p_filter.add_argument("--limit", type=int, default=50)
    p_filter.add_argument("--offset", type=int, default=0)

    # errors
    p_errors = sub.add_parser("errors", help="Isolate error spans with surrounding context.")
    p_errors.add_argument("path", help="JSONL file, directory, or glob pattern.")
    p_errors.add_argument("--trace-id", dest="trace_id")
    p_errors.add_argument("--model")
    p_errors.add_argument("--tool")
    p_errors.add_argument("--context-lines", type=int, default=2)
    p_errors.add_argument("--limit", type=int, default=50)

    # trace
    p_trace = sub.add_parser("trace", help="Reconstruct a trace call tree or list top traces.")
    p_trace.add_argument("path", help="JSONL file, directory, or glob pattern.")
    p_trace.add_argument("--trace-id", dest="trace_id")
    p_trace.add_argument("--limit", type=int, default=10)
    p_trace.add_argument("--ascii", action="store_true", help="Print ASCII tree only (when --trace-id is set).")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.mcp or args.command == "mcp":
        return run_mcp_stdio()

    if not args.command:
        parser.print_help()
        return 0

    try:
        if args.command == "stats":
            result = analyze_stats(
                path=args.path,
                trace_id=args.trace_id,
                model=args.model,
                role=args.role,
                tool=args.tool,
                level=args.level,
                since=args.since,
                until=args.until,
            )
        elif args.command == "filter":
            fields = [f.strip() for f in args.fields.split(",") if f.strip()] if args.fields else None
            result = filter_records(
                path=args.path,
                trace_id=args.trace_id,
                model=args.model,
                role=args.role,
                tool=args.tool,
                level=args.level,
                status=args.status,
                errors_only=args.errors_only,
                min_latency_ms=args.min_latency_ms,
                min_tokens=args.min_tokens,
                contains=args.contains,
                regex=args.regex,
                since=args.since,
                until=args.until,
                fields=fields,
                limit=args.limit,
                offset=args.offset,
            )
        elif args.command == "errors":
            result = isolate_error_spans(
                path=args.path,
                trace_id=args.trace_id,
                model=args.model,
                tool=args.tool,
                context_lines=args.context_lines,
                limit=args.limit,
            )
        elif args.command == "trace":
            result = build_trace_tree(
                path=args.path,
                trace_id=args.trace_id,
                limit=args.limit,
            )
            if args.ascii and result.get("mode") == "trace_tree":
                print(result["ascii_tree"])
                return 0
        else:
            parser.print_help()
            return 2
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
