import csv
import json
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from langchain_core.embeddings import Embeddings

from app.config import Settings
from app.evaluation.dataset import EvalSample, build_benchmark_dataset, save_dataset_jsonl
from app.evaluation.metrics import estimate_cost_usd, evaluate_retrieval_sample
from app.llm import LLMService
from app.retrieval.reranker import CrossEncoderReranker, RankedHit
from app.retrieval.vector_store import QdrantHybridStore


class _LocalEmbeddingsAdapter(Embeddings):
    """LangChain Embeddings adapter wrapping our local sentence-transformers LLMService."""

    def __init__(self, llm_service: LLMService) -> None:
        self.llm_service = llm_service

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.llm_service.embed_texts(texts)

    def embed_query(self, text: str) -> list[float]:
        vecs = self.llm_service.embed_texts([text])
        return vecs[0] if vecs else [0.0] * self.llm_service.settings.embedding_dim


@dataclass
class PipelineBenchmarkSummary:
    pipeline_name: str
    sample_count: int
    hit_at_5: float
    mrr: float
    context_recall: float
    context_precision: float
    p50_latency_ms: float
    p95_latency_ms: float
    mean_latency_ms: float
    avg_tokens_per_question: float
    cost_per_question_usd: float
    estimated_cost_usd: float
    ragas_evaluated: bool
    ragas_faithfulness: float | None = None
    ragas_answer_relevancy: float | None = None
    ragas_context_precision: float | None = None
    ragas_context_recall: float | None = None
    ragas_note: str = ""


def run_ab_benchmark(
    settings: Settings,
    vector_store: QdrantHybridStore,
    llm_service: LLMService,
    output_dir: Path,
    samples: list[EvalSample] | None = None,
    run_ragas: bool = True,
    max_ragas_samples: int = 12,
    batch_size: int = 5,
    batch_pause_seconds: float = 1.5,
) -> dict[str, Any]:
    """Compare Baseline, Hybrid, and Hybrid+Reranker in small batches with incremental saves."""
    eval_samples = samples or build_benchmark_dataset()
    output_dir.mkdir(parents=True, exist_ok=True)
    save_dataset_jsonl(eval_samples, output_dir / "benchmark_dataset.jsonl")

    query_vectors: dict[str, list[float] | None] = {}
    embedding_tokens = 0
    if llm_service.embeddings_ready:
        batch_texts = [s.question for s in eval_samples]
        vectors = llm_service.embed_texts(batch_texts)
        if vectors:
            for s, vec in zip(eval_samples, vectors, strict=True):
                query_vectors[s.sample_id] = vec
                embedding_tokens += max(1, len(s.question) // 4)
        else:
            for s in eval_samples:
                query_vectors[s.sample_id] = None
    else:
        for s in eval_samples:
            query_vectors[s.sample_id] = None

    improved_reranker = CrossEncoderReranker(backend=settings.reranker_backend)
    no_rerank = CrossEncoderReranker(backend="none")

    per_question_rows: list[dict[str, Any]] = []
    baseline_metrics_list: list[Any] = []
    hybrid_metrics_list: list[Any] = []
    improved_metrics_list: list[Any] = []
    baseline_latencies: list[float] = []
    hybrid_latencies: list[float] = []
    improved_latencies: list[float] = []

    ragas_records_baseline: list[dict[str, Any]] = []
    ragas_records_improved: list[dict[str, Any]] = []
    llm_prompt_tokens = 0
    llm_completion_tokens = 0

    for idx, sample in enumerate(eval_samples):
        qvec = query_vectors[sample.sample_id]

        # 1. Baseline: single-retriever (dense if available, else sparse) without reranker
        t0 = time.perf_counter()
        if qvec is not None:
            raw_base = vector_store.dense_search(query_dense_vector=qvec, top_k=5)
        else:
            raw_base = vector_store.sparse_search(query=sample.question, top_k=5)
        base_hits = no_rerank.rerank(sample.question, raw_base, top_k=5)
        base_ms = (time.perf_counter() - t0) * 1000.0
        base_m = evaluate_retrieval_sample(base_hits, sample.expected_sources, k=5)
        baseline_latencies.append(base_ms)
        baseline_metrics_list.append(base_m)

        # 2. Hybrid: Dense + Sparse BM25 RRF without reranker
        t_hyb = time.perf_counter()
        raw_hyb = vector_store.hybrid_search(
            query=sample.question,
            query_dense_vector=qvec,
            top_k=5,
            prefetch_limit=settings.hybrid_prefetch_limit,
        )
        hyb_hits = no_rerank.rerank(sample.question, raw_hyb, top_k=5)
        hyb_ms = (time.perf_counter() - t_hyb) * 1000.0
        hyb_m = evaluate_retrieval_sample(hyb_hits, sample.expected_sources, k=5)
        hybrid_latencies.append(hyb_ms)
        hybrid_metrics_list.append(hyb_m)

        # 3. Hybrid + Reranker
        t1 = time.perf_counter()
        raw_imp = vector_store.hybrid_search(
            query=sample.question,
            query_dense_vector=qvec,
            top_k=15,
            prefetch_limit=settings.hybrid_prefetch_limit,
        )
        imp_hits = improved_reranker.rerank(sample.question, raw_imp, top_k=5)
        imp_ms = (time.perf_counter() - t1) * 1000.0
        imp_m = evaluate_retrieval_sample(imp_hits, sample.expected_sources, k=5)
        improved_latencies.append(imp_ms)
        improved_metrics_list.append(imp_m)

        q_prompt_toks = 0
        q_comp_toks = 0
        if run_ragas and llm_service.is_configured and idx < max_ragas_samples:
            base_ans, pt1, ct1 = _generate_eval_answer(llm_service, sample.question, base_hits)
            imp_ans, pt2, ct2 = _generate_eval_answer(llm_service, sample.question, imp_hits)
            q_prompt_toks = pt1 + pt2
            q_comp_toks = ct1 + ct2
            llm_prompt_tokens += q_prompt_toks
            llm_completion_tokens += q_comp_toks
            ragas_records_baseline.append(
                {
                    "user_input": sample.question,
                    "response": base_ans,
                    "retrieved_contexts": [h.chunk.content for h in base_hits],
                    "reference": sample.ground_truth,
                }
            )
            ragas_records_improved.append(
                {
                    "user_input": sample.question,
                    "response": imp_ans,
                    "retrieved_contexts": [h.chunk.content for h in imp_hits],
                    "reference": sample.ground_truth,
                }
            )

        per_question_rows.append(
            {
                "sample_id": sample.sample_id,
                "category": sample.category,
                "question": sample.question,
                "baseline_hit_at_5": base_m.hit_at_5,
                "baseline_mrr": round(base_m.mrr, 4),
                "baseline_latency_ms": round(base_ms, 2),
                "hybrid_hit_at_5": hyb_m.hit_at_5,
                "hybrid_mrr": round(hyb_m.mrr, 4),
                "hybrid_latency_ms": round(hyb_ms, 2),
                "improved_hit_at_5": imp_m.hit_at_5,
                "improved_mrr": round(imp_m.mrr, 4),
                "improved_latency_ms": round(imp_ms, 2),
                "tokens_used": q_prompt_toks + q_comp_toks,
            }
        )

        # Save after each batch so progress is never lost
        if (idx + 1) % batch_size == 0 or (idx + 1) == len(eval_samples):
            _write_csv(output_dir / "per_question_results.csv", per_question_rows)
            if run_ragas and llm_service.is_configured and idx < max_ragas_samples:
                time.sleep(batch_pause_seconds)

    base_ragas = _maybe_run_ragas(ragas_records_baseline, llm_service, run_ragas)
    imp_ragas = _maybe_run_ragas(ragas_records_improved, llm_service, run_ragas)

    total_cost = estimate_cost_usd(
        prompt_tokens=llm_prompt_tokens,
        completion_tokens=llm_completion_tokens,
        embedding_tokens=embedding_tokens,
        chat_model=settings.gemini_model,
        embedding_model=settings.embedding_model,
    )
    avg_tokens = round((llm_prompt_tokens + llm_completion_tokens) / max(len(eval_samples), 1), 1)
    cost_per_q = round(total_cost / max(len(eval_samples), 1), 6)

    baseline_summary = _aggregate_summary(
        name="baseline_single_stage",
        metrics_list=baseline_metrics_list,
        latencies=baseline_latencies,
        avg_tokens=avg_tokens / 2,
        cost_per_q=cost_per_q / 2,
        cost_usd=round(total_cost / 2, 6),
        ragas_result=base_ragas,
    )
    hybrid_summary = _aggregate_summary(
        name="hybrid_dense_bm25_rrf",
        metrics_list=hybrid_metrics_list,
        latencies=hybrid_latencies,
        avg_tokens=0.0,
        cost_per_q=0.0,
        cost_usd=0.0,
        ragas_result={"evaluated": False, "note": "Retrieval ablation (no LLM generation)."},
    )
    improved_summary = _aggregate_summary(
        name=f"hybrid_rrf_plus_{improved_reranker.active_backend}",
        metrics_list=improved_metrics_list,
        latencies=improved_latencies,
        avg_tokens=avg_tokens / 2,
        cost_per_q=cost_per_q / 2,
        cost_usd=round(total_cost / 2, 6),
        ragas_result=imp_ragas,
    )

    summary_rows = [asdict(baseline_summary), asdict(hybrid_summary), asdict(improved_summary)]
    _write_csv(output_dir / "benchmark_summary.csv", summary_rows)

    payload = {
        "dataset_size": len(eval_samples),
        "gemini_configured": llm_service.is_configured,
        "gemini_model": settings.gemini_model,
        "embedding_model": settings.embedding_model,
        "reranker_backend": improved_reranker.active_backend,
        "summaries": summary_rows,
    }
    (output_dir / "benchmark_summary.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    return payload


def _generate_eval_answer(
    llm_service: LLMService,
    question: str,
    hits: list[RankedHit],
) -> tuple[str, int, int]:
    ctx = "\n\n".join(f"[p.{h.chunk.page_number}] {h.chunk.content}" for h in hits)
    prompt = (
        "Answer the question concisely using only the provided context.\n\n"
        f"Context:\n{ctx}\n\nQuestion: {question}"
    )
    answer = llm_service.chat_completion([{"role": "user", "content": prompt}], max_tokens=300)
    return answer, max(1, len(prompt) // 4), max(1, len(answer) // 4)


def _maybe_run_ragas(
    records: list[dict[str, Any]],
    llm_service: LLMService,
    enabled: bool,
) -> dict[str, Any]:
    if not enabled:
        return {"evaluated": False, "note": "RAGAS skipped via flag."}
    if not llm_service.is_configured or not records:
        return {
            "evaluated": False,
            "note": "RAGAS requires GEMINI_API_KEY and generated answers; skipped without assumptions.",
        }
    try:
        from datasets import Dataset  # type: ignore
        from ragas import evaluate  # type: ignore
        from ragas.embeddings import LangchainEmbeddingsWrapper  # type: ignore
        from ragas.llms import LangchainLLMWrapper  # type: ignore
        from ragas.metrics import (  # type: ignore
            AnswerRelevancy,
            context_precision,
            context_recall,
            faithfulness,
        )
        from ragas.run_config import RunConfig  # type: ignore

        judge_llm = LangchainLLMWrapper(llm_service.get_chat_model(temperature=0.0, max_output_tokens=1024))
        judge_emb = LangchainEmbeddingsWrapper(_LocalEmbeddingsAdapter(llm_service))
        relevancy_metric = AnswerRelevancy(strictness=1)

        ds = Dataset.from_list(records)
        result = evaluate(
            ds,
            metrics=[faithfulness, relevancy_metric, context_precision, context_recall],
            llm=judge_llm,
            embeddings=judge_emb,
            run_config=RunConfig(max_workers=1, timeout=60, max_retries=3),
            raise_exceptions=False,
        )
        df = result.to_pandas()
        return {
            "evaluated": True,
            "faithfulness": _safe_mean(df, "faithfulness"),
            "answer_relevancy": _safe_mean(df, "answer_relevancy"),
            "context_precision": _safe_mean(df, "context_precision"),
            "context_recall": _safe_mean(df, "context_recall"),
            "note": f"Evaluated via RAGAS ({llm_service.model_name}) on {len(records)} samples.",
        }
    except Exception as exc:
        return {
            "evaluated": False,
            "note": f"RAGAS unavailable or errored: {exc}",
        }


def _safe_mean(df: Any, col: str) -> float | None:
    if col not in df.columns:
        return None
    series = df[col].dropna()
    if len(series) == 0:
        return None
    return round(float(series.mean()), 4)


def _aggregate_summary(
    name: str,
    metrics_list: list[Any],
    latencies: list[float],
    avg_tokens: float,
    cost_per_q: float,
    cost_usd: float,
    ragas_result: dict[str, Any],
) -> PipelineBenchmarkSummary:
    n = max(len(metrics_list), 1)
    sorted_lat = sorted(latencies) or [0.0]
    p95_idx = min(len(sorted_lat) - 1, int(0.95 * (len(sorted_lat) - 1)))
    return PipelineBenchmarkSummary(
        pipeline_name=name,
        sample_count=len(metrics_list),
        hit_at_5=round(sum(m.hit_at_5 for m in metrics_list) / n, 4),
        mrr=round(sum(m.mrr for m in metrics_list) / n, 4),
        context_recall=round(sum(m.context_recall for m in metrics_list) / n, 4),
        context_precision=round(sum(m.context_precision for m in metrics_list) / n, 4),
        p50_latency_ms=round(statistics.median(sorted_lat), 2),
        p95_latency_ms=round(sorted_lat[p95_idx], 2),
        mean_latency_ms=round(sum(sorted_lat) / max(len(sorted_lat), 1), 2),
        avg_tokens_per_question=round(avg_tokens, 1),
        cost_per_question_usd=round(cost_per_q, 6),
        estimated_cost_usd=cost_usd,
        ragas_evaluated=bool(ragas_result.get("evaluated", False)),
        ragas_faithfulness=ragas_result.get("faithfulness"),
        ragas_answer_relevancy=ragas_result.get("answer_relevancy"),
        ragas_context_precision=ragas_result.get("context_precision"),
        ragas_context_recall=ragas_result.get("context_recall"),
        ragas_note=str(ragas_result.get("note", "")),
    )


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
