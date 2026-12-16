"""Lightweight runtime counters for health/admin observability."""

from __future__ import annotations

import threading
from collections import deque

_LOCK = threading.Lock()
_CHART_VISION_ERRORS = 0
_QUERY_TOTAL = 0
_QUERY_ERRORS = 0
_QUERY_LATENCIES_MS: deque[float] = deque(maxlen=200)


def record_chart_vision_error() -> None:
    global _CHART_VISION_ERRORS
    with _LOCK:
        _CHART_VISION_ERRORS += 1


def get_chart_vision_errors() -> int:
    with _LOCK:
        return _CHART_VISION_ERRORS


def record_query_metrics(latency_ms: float, failed: bool = False) -> None:
    global _QUERY_TOTAL, _QUERY_ERRORS
    with _LOCK:
        _QUERY_TOTAL += 1
        if failed:
            _QUERY_ERRORS += 1
        _QUERY_LATENCIES_MS.append(latency_ms)


def get_runtime_metrics() -> dict[str, float | int]:
    with _LOCK:
        lats = sorted(_QUERY_LATENCIES_MS)
        p50 = lats[len(lats) // 2] if lats else 0.0
        p95 = lats[min(len(lats) - 1, int(0.95 * len(lats)))] if lats else 0.0
        err_rate = round(_QUERY_ERRORS / _QUERY_TOTAL, 4) if _QUERY_TOTAL else 0.0
        return {
            "chart_vision_errors": _CHART_VISION_ERRORS,
            "query_total": _QUERY_TOTAL,
            "query_errors": _QUERY_ERRORS,
            "error_rate": err_rate,
            "p50_query_ms": round(p50, 2),
            "p95_query_ms": round(p95, 2),
        }
