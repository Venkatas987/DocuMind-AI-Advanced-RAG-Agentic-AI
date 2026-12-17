"""Compute test IDK false-refusal rate, bootstrap 95% CIs (1000 resamples, seed=42), and quiet latency."""

from __future__ import annotations

import csv
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.agents.nodes import AgentNodes  # noqa: E402
from app.config import Settings  # noqa: E402
from app.llm import LLMService  # noqa: E402
from app.retrieval.reranker import CrossEncoderReranker  # noqa: E402
from app.retrieval.vector_store import clear_vector_store_cache, get_vector_store  # noqa: E402
from app.storage.manifest import DocumentStore  # noqa: E402


def _bootstrap_ci(values: list[float], n_boot: int = 1000, seed: int = 42) -> list[float]:
    rng = random.Random(seed)
    n = len(values)
    means = sorted(
        sum(values[rng.randrange(n)] for _ in range(n)) / n
        for _ in range(n_boot)
    )
    lo = means[int(0.025 * n_boot)]
    hi = means[min(n_boot - 1, int(0.975 * n_boot))]
    return [round(lo, 4), round(hi, 4)]


def _pct(vals: list[float], q: float) -> float:
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil(q * len(s))) - 1))
    return round(s[idx], 2)


def main() -> None:
    # 1. Bootstrap 95% CIs from saved test per_question_retrieval.csv
    test_csv = BACKEND_DIR / "eval_results_v3" / "test" / "per_question_retrieval.csv"
    rows = list(csv.DictReader(test_csv.open(encoding="utf-8")))
    by_pipe: dict[str, list[dict[str, str]]] = {}
    for r in rows:
        by_pipe.setdefault(r["pipeline"], []).append(r)

    ci_out: dict[str, dict[str, object]] = {}
    for pipe, p_rows in by_pipe.items():
        hit5 = [float(r["hit_at_5"]) for r in p_rows]
        mrr = [float(r["mrr"]) for r in p_rows]
        ndcg = [float(r["ndcg_at_5"]) for r in p_rows]
        ci_out[pipe] = {
            "n": len(p_rows),
            "hit_at_5_mean": round(statistics.mean(hit5), 4),
            "hit_at_5_ci95": _bootstrap_ci(hit5),
            "mrr_mean": round(statistics.mean(mrr), 4),
            "mrr_ci95": _bootstrap_ci(mrr),
            "ndcg_at_5_mean": round(statistics.mean(ndcg), 4),
            "ndcg_at_5_ci95": _bootstrap_ci(ndcg),
        }

    ci_path = BACKEND_DIR / "eval_results_v3" / "test" / "test_confidence_intervals.json"
    ci_path.write_text(json.dumps(ci_out, indent=2), encoding="utf-8")
    print("CONFIDENCE INTERVALS SAVED:", json.dumps(ci_out, indent=2))

    # 2. Test false-refusal count (answerable test questions wrongly refused by IDK gate) + quiet latency
    clear_vector_store_cache()
    s = Settings(
        qdrant_mode="local",
        qdrant_path=str(BACKEND_DIR / "data" / "eval_corpus_qdrant"),
        qdrant_collection="documind_eval_v3",
        storage_dir=str(BACKEND_DIR / "data" / "eval_corpus_storage"),
        chunk_size=600,
        chunk_overlap=100,
    )
    store = DocumentStore(Path(s.storage_dir))
    vs = get_vector_store(s)
    llm = LLMService(s)
    nodes = AgentNodes(s, store, vs, llm)
    # Warmup embedder & FlashRank outside latency timing
    llm.embed_texts(["warmup"])
    _ = CrossEncoderReranker(backend="flashrank").active_backend

    dataset = [
        json.loads(line)
        for line in (BACKEND_DIR.parent / "data" / "eval_corpus" / "eval_dataset_v3.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    test_ans = [r for r in dataset if r["split"] == "test" and r["category"] != "unanswerable"]

    false_refusals = 0
    quiet_lats: list[float] = []
    for r in test_ans:
        t0 = time.perf_counter()
        ret = nodes.retrieve_node({"query": r["question"], "route": "qa", "top_k": 5, "retry_count": 0})
        graded = nodes.grade_context_node({**ret, "query": r["question"], "route": "qa", "retry_count": 0})
        quiet_lats.append((time.perf_counter() - t0) * 1000)
        if not graded["context_sufficient"]:
            false_refusals += 1

    idk_and_lat = {
        "split": "test",
        "git_commit": "e95d222",
        "answerable_n": len(test_ans),
        "false_refusals": false_refusals,
        "quiet_p50_ms": _pct(quiet_lats, 0.50),
        "quiet_p95_ms": _pct(quiet_lats, 0.95),
    }
    lat_path = BACKEND_DIR / "eval_results_v3" / "test" / "test_idk_and_quiet_latency.json"
    lat_path.write_text(json.dumps(idk_and_lat, indent=2), encoding="utf-8")
    print("IDK & QUIET LATENCY:", json.dumps(idk_and_lat, indent=2))
    clear_vector_store_cache()


if __name__ == "__main__":
    main()
