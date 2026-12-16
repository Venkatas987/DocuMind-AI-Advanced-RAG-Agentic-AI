"""Run end-to-end latency + full 4-metric RAGAS evaluation (saved separately from v1 benchmark)."""

import argparse
import csv
import json
import statistics
import time
from pathlib import Path
from typing import Any

from app.config import get_settings
from app.evaluation.dataset import build_benchmark_dataset
from app.evaluation.metrics import estimate_cost_usd, evaluate_retrieval_sample
from app.evaluation.runner import _generate_eval_answer, _maybe_run_ragas
from app.llm import LLMService
from app.retrieval.reranker import CrossEncoderReranker
from app.retrieval.vector_store import clear_vector_store_cache, get_vector_store


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DocuMind AI v2 End-to-End + RAGAS Evaluation")
    parser.add_argument("--output-dir", default="eval_results", help="Directory for v2 CSV/JSON outputs")
    parser.add_argument("--samples", type=int, default=15, help="Number of samples for end-to-end run")
    args = parser.parse_args()

    settings = get_settings()
    vector_store = get_vector_store(settings)
    llm_service = LLMService(settings)
    reranker = CrossEncoderReranker(backend=settings.reranker_backend)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_samples = build_benchmark_dataset()
    # Select balanced sample across categories (text, table, chart, ocr, cross_doc)
    selected = all_samples[: args.samples]

    retrieval_latencies: list[float] = []
    e2e_latencies: list[float] = []
    retrieval_metrics = []
    ragas_records: list[dict[str, Any]] = []
    per_q_rows: list[dict[str, Any]] = []
    prompt_tokens = 0
    completion_tokens = 0
    embedding_tokens = 0

    try:
        for sample in selected:
            t_e2e_start = time.perf_counter()

            # 1. Embed query + Hybrid Qdrant Search + Rerank (retrieval stage)
            t_ret_start = time.perf_counter()
            qvecs = llm_service.embed_texts([sample.question]) if llm_service.embeddings_ready else []
            qvec = qvecs[0] if qvecs else None
            embedding_tokens += max(1, len(sample.question) // 4)

            raw_hits = vector_store.hybrid_search(
                query=sample.question,
                query_dense_vector=qvec,
                top_k=15,
                prefetch_limit=settings.hybrid_prefetch_limit,
            )
            hits = reranker.rerank(sample.question, raw_hits, top_k=5)
            ret_ms = (time.perf_counter() - t_ret_start) * 1000.0
            retrieval_latencies.append(ret_ms)

            m = evaluate_retrieval_sample(hits, sample.expected_sources, k=5)
            retrieval_metrics.append(m)

            # 2. LLM Answer Generation
            ans = ""
            pt = 0
            ct = 0
            if llm_service.is_configured:
                ans, pt, ct = _generate_eval_answer(llm_service, sample.question, hits)
                prompt_tokens += pt
                completion_tokens += ct

            e2e_ms = (time.perf_counter() - t_e2e_start) * 1000.0
            e2e_latencies.append(e2e_ms)

            if llm_service.is_configured:
                ragas_records.append(
                    {
                        "user_input": sample.question,
                        "response": ans,
                        "retrieved_contexts": [h.chunk.content for h in hits],
                        "reference": sample.ground_truth,
                    }
                )

            per_q_rows.append(
                {
                    "sample_id": sample.sample_id,
                    "category": sample.category,
                    "question": sample.question,
                    "hit_at_5": m.hit_at_5,
                    "mrr": round(m.mrr, 4),
                    "retrieval_latency_ms": round(ret_ms, 2),
                    "e2e_latency_ms": round(e2e_ms, 2),
                    "tokens_used": pt + ct,
                }
            )
            time.sleep(1.0)

        ragas_result = _maybe_run_ragas(ragas_records, llm_service, enabled=True)

        n = max(len(retrieval_metrics), 1)
        ret_sorted = sorted(retrieval_latencies) or [0.0]
        e2e_sorted = sorted(e2e_latencies) or [0.0]
        ret_p95_idx = min(len(ret_sorted) - 1, int(0.95 * (len(ret_sorted) - 1)))
        e2e_p95_idx = min(len(e2e_sorted) - 1, int(0.95 * (len(e2e_sorted) - 1)))

        summary = {
            "sample_count": len(selected),
            "pipeline": f"hybrid_rrf_plus_{reranker.active_backend}",
            "gemini_model": settings.gemini_model,
            "embedding_model": settings.embedding_model,
            "retrieval_metrics": {
                "hit_at_5": round(sum(m.hit_at_5 for m in retrieval_metrics) / n, 4),
                "mrr": round(sum(m.mrr for m in retrieval_metrics) / n, 4),
                "context_recall": round(sum(m.context_recall for m in retrieval_metrics) / n, 4),
                "context_precision": round(sum(m.context_precision for m in retrieval_metrics) / n, 4),
                "p50_retrieval_ms": round(statistics.median(ret_sorted), 2),
                "p95_retrieval_ms": round(ret_sorted[ret_p95_idx], 2),
            },
            "end_to_end_latency": {
                "p50_e2e_ms": round(statistics.median(e2e_sorted), 2),
                "p95_e2e_ms": round(e2e_sorted[e2e_p95_idx], 2),
                "mean_e2e_ms": round(sum(e2e_sorted) / n, 2),
            },
            "answer_quality_ragas": ragas_result,
            "tokens": {
                "avg_tokens_per_question": round((prompt_tokens + completion_tokens) / n, 1),
                "estimated_cost_usd": estimate_cost_usd(
                    prompt_tokens,
                    completion_tokens,
                    embedding_tokens,
                    chat_model=settings.gemini_model,
                    embedding_model=settings.embedding_model,
                ),
            },
        }

        (out_dir / "v2_end_to_end_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        if per_q_rows:
            with (out_dir / "v2_per_question_results.csv").open("w", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(per_q_rows[0].keys()))
                writer.writeheader()
                writer.writerows(per_q_rows)
        print(json.dumps(summary, indent=2))
    finally:
        clear_vector_store_cache()


if __name__ == "__main__":
    main()
