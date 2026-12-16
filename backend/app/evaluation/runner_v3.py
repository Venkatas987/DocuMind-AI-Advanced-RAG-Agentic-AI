"""Unified, reproducible v3 evaluation runner (retrieval ablations + end-to-end RAGAS).

Replaces separate v1/v2 scripts with one command, one output folder, dataset versioning,
fair fetch-15 no-rerank ablation, Heuristic vs FlashRank comparison, lexical-overlap analysis,
and honest end-to-end latency & RAGAS answer-quality scoring.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from langchain_core.embeddings import Embeddings

BACKEND_DIR = Path(__file__).resolve().parents[2]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import Settings  # noqa: E402
from app.evaluation.metrics import (  # noqa: E402
    compute_lexical_overlap,
    estimate_cost_usd,
    evaluate_retrieval_sample,
)
from app.llm import LLMService  # noqa: E402
from app.retrieval.citations import format_context_for_llm  # noqa: E402
from app.retrieval.reranker import CrossEncoderReranker, RankedHit  # noqa: E402
from app.retrieval.vector_store import get_vector_store  # noqa: E402
from app.storage.manifest import DocumentStore  # noqa: E402


class _LocalEmbeddingsAdapter(Embeddings):
    def __init__(self, llm_service: LLMService) -> None:
        self.llm_service = llm_service

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.llm_service.embed_texts(texts)

    def embed_query(self, text: str) -> list[float]:
        vecs = self.llm_service.embed_texts([text])
        return vecs[0] if vecs else [0.0] * self.llm_service.settings.embedding_dim


@dataclass
class V3PipelineSummary:
    dataset_version: str
    git_commit: str
    split: str
    pipeline_name: str
    reranker_backend: str
    embedding_model: str
    chunk_size: int
    chunk_overlap: int
    fetch_k: int
    top_k: int
    corpus_docs: int
    corpus_chunks: int
    answerable_count: int
    unanswerable_count: int
    hit_at_5: float
    hit_at_15: float
    mrr: float
    ndcg_at_5: float
    context_recall: float
    context_precision: float
    p50_retrieval_ms: float
    p95_retrieval_ms: float
    mean_retrieval_ms: float
    is_latency_row: bool = False
    e2e_sample_count: int = 0
    p50_e2e_ms: float | None = None
    p95_e2e_ms: float | None = None
    avg_tokens_per_question: float | None = None
    cost_per_question_usd: float | None = None
    unanswerable_idk_rate: float | None = None
    ragas_faithfulness: float | None = None
    ragas_answer_relevancy: float | None = None
    ragas_context_precision: float | None = None
    ragas_context_recall: float | None = None
    ragas_note: str = ""


def _get_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(BACKEND_DIR.parent),
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return out.strip() or "unknown"
    except Exception:
        return "unknown"


def _pct(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil(q * len(s))) - 1))
    return round(s[idx], 2)


def _load_dataset(dataset_path: Path, split: str) -> tuple[str, list[dict[str, Any]]]:
    rows = [
        json.loads(line)
        for line in dataset_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    version = rows[0].get("dataset_version", "v3.0") if rows else "v3.0"
    if split != "all":
        rows = [r for r in rows if r.get("split") == split]
    return str(version), rows


def _run_ragas_batch(
    llm_service: LLMService,
    records: list[dict[str, Any]],
) -> tuple[dict[str, float | None], str]:
    """Run RAGAS on generated answers using Gemini judge + local sentence-transformers."""
    if not records or not llm_service.is_configured:
        return {}, "Skipped (no records or GEMINI_API_KEY missing)."
    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics import (
            AnswerRelevancy,
            ContextPrecision,
            ContextRecall,
            Faithfulness,
        )
    except Exception as exc:
        return {}, f"RAGAS import error: {exc}"

    ds = Dataset.from_dict(
        {
            "question": [r["question"] for r in records],
            "answer": [r["answer"] for r in records],
            "contexts": [r["contexts"] for r in records],
            "ground_truth": [r["ground_truth"] for r in records],
        }
    )
    judge_llm = LangchainLLMWrapper(
        llm_service.get_chat_model(temperature=0.0, max_output_tokens=1024)
    )
    judge_emb = LangchainEmbeddingsWrapper(_LocalEmbeddingsAdapter(llm_service))
    metrics = [
        Faithfulness(llm=judge_llm),
        AnswerRelevancy(llm=judge_llm, embeddings=judge_emb),
        ContextPrecision(llm=judge_llm),
        ContextRecall(llm=judge_llm),
    ]

    try:
        result = evaluate(dataset=ds, metrics=metrics, raise_exceptions=False)
        df = result.to_pandas()

        def _col_mean(name: str) -> float | None:
            if name not in df.columns:
                return None
            vals = [float(v) for v in df[name].dropna().tolist() if not math.isnan(float(v))]
            return round(sum(vals) / len(vals), 4) if vals else None

        scores = {
            "faithfulness": _col_mean("faithfulness"),
            "answer_relevancy": _col_mean("answer_relevancy"),
            "context_precision": _col_mean("context_precision"),
            "context_recall": _col_mean("context_recall"),
        }
        return scores, f"Evaluated {len(records)} samples with {llm_service.model_name}."
    except Exception as exc:
        return {}, f"RAGAS failed: {exc}"


def run_v3_evaluation(
    split: str = "dev",
    dataset_path: Path | None = None,
    output_dir: Path | None = None,
    ragas_limit: int = 20,
    skip_ragas: bool = False,
) -> dict[str, Any]:
    data_file = dataset_path or (BACKEND_DIR.parent / "data" / "eval_corpus" / "eval_dataset_v3.jsonl")
    out_dir = output_dir or (BACKEND_DIR / "eval_results_v3" / split)
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset_version, samples = _load_dataset(data_file, split=split)
    git_commit = _get_git_commit()
    answerable = [s for s in samples if s.get("category") != "unanswerable"]
    unanswerable = [s for s in samples if s.get("category") == "unanswerable"]

    settings = Settings(
        qdrant_mode="local",
        qdrant_path=str(BACKEND_DIR / "data" / "eval_corpus_qdrant"),
        qdrant_collection="documind_eval_v3",
        storage_dir=str(BACKEND_DIR / "data" / "eval_corpus_storage"),
    )
    store = DocumentStore(Path(settings.storage_dir))
    vector_store = get_vector_store(settings)
    llm_service = LLMService(settings)

    corpus_docs = len(store.list_documents())
    corpus_chunks = int(
        vector_store.client.count(collection_name=vector_store.collection_name).count
    )

    # Warm up local embedder & FlashRank outside per-query timing
    if llm_service.embeddings_ready:
        llm_service.embed_texts(["warmup query"])
    reranker_none = CrossEncoderReranker(backend="none")
    reranker_heur = CrossEncoderReranker(backend="heuristic")
    reranker_flash = CrossEncoderReranker(backend="flashrank")

    pipelines = [
        ("baseline_dense_top5", "dense", 5, reranker_none),
        ("bm25_only_top5", "sparse", 5, reranker_none),
        ("hybrid_rrf_top5", "hybrid", 5, reranker_none),
        ("hybrid_rrf_fetch15_no_rerank", "hybrid", 15, reranker_none),
        ("hybrid_rrf_fetch15_heuristic", "hybrid", 15, reranker_heur),
        ("hybrid_rrf_fetch15_flashrank", "hybrid", 15, reranker_flash),
    ]

    # Pre-compute fixed question-to-GOLD-chunk overlap groups (same groups for all pipelines)
    chunks_by_doc: dict[str, list[Any]] = {}
    gold_overlap_by_id: dict[str, tuple[float, str]] = {}
    for sample in answerable:
        q = sample["question"]
        best_ov = 0.0
        for src in sample.get("expected_sources", []):
            stem = Path(str(src["doc_name"])).stem
            if stem not in chunks_by_doc:
                chunks_by_doc[stem] = store.get_chunks(stem)
            pages = set(src.get("pages", []))
            kws = [str(k).lower() for k in src.get("keywords", [])]
            for ch in chunks_by_doc[stem]:
                if ch.page_number in pages and (not kws or any(k in ch.content.lower() for k in kws)):
                    best_ov = max(best_ov, compute_lexical_overlap(q, ch.content))
        bucket = "low_overlap" if best_ov < 0.25 else "high_overlap"
        gold_overlap_by_id[sample["sample_id"]] = (round(best_ov, 3), bucket)

    per_q_rows: list[dict[str, Any]] = []
    summaries: list[V3PipelineSummary] = []
    overlap_buckets: dict[str, dict[str, list[tuple[float, float]]]] = {
        p_name: {"low_overlap": [], "high_overlap": []}
        for p_name, _, _, _ in pipelines
    }

    for p_name, mode, fetch_k, reranker in pipelines:
        hit5s: list[float] = []
        hit15s: list[float] = []
        mrrs: list[float] = []
        ndcgs: list[float] = []
        recalls: list[float] = []
        precisions: list[float] = []
        latencies: list[float] = []

        for sample in answerable:
            q = sample["question"]
            t0 = time.perf_counter()
            qvec: list[float] | None = None
            if mode in {"dense", "hybrid"} and llm_service.embeddings_ready:
                vecs = llm_service.embed_texts([q])
                qvec = vecs[0] if vecs else None

            if mode == "dense" and qvec is not None:
                raw = vector_store.dense_search(query_dense_vector=qvec, top_k=fetch_k)
            elif mode == "sparse":
                raw = vector_store.sparse_search(query=q, top_k=fetch_k)
            else:
                raw = vector_store.hybrid_search(
                    query=q,
                    query_dense_vector=qvec,
                    top_k=fetch_k,
                    prefetch_limit=max(settings.hybrid_prefetch_limit, fetch_k),
                )
            ranked = reranker.rerank(q, raw, top_k=5)
            lat_ms = round((time.perf_counter() - t0) * 1000, 2)

            m = evaluate_retrieval_sample(ranked, sample["expected_sources"], k=5)
            raw_as_ranked = reranker_none.rerank(q, raw, top_k=len(raw))
            m15 = evaluate_retrieval_sample(raw_as_ranked, sample["expected_sources"], k=max(5, fetch_k))
            hit5s.append(m.hit_at_5)
            hit15s.append(m15.hit_at_5)
            mrrs.append(m.mrr)
            ndcgs.append(m.ndcg_at_5)
            recalls.append(m.context_recall)
            precisions.append(m.context_precision)
            latencies.append(lat_ms)

            lex_ov, bucket = gold_overlap_by_id[sample["sample_id"]]
            overlap_buckets[p_name][bucket].append((m.hit_at_5, m.mrr))

            per_q_rows.append(
                {
                    "dataset_version": dataset_version,
                    "git_commit": git_commit,
                    "split": split,
                    "pipeline": p_name,
                    "reranker_backend": reranker.active_backend,
                    "sample_id": sample["sample_id"],
                    "category": sample["category"],
                    "hit_at_5": m.hit_at_5,
                    "hit_at_15": m15.hit_at_5,
                    "mrr": round(m.mrr, 4),
                    "ndcg_at_5": round(m.ndcg_at_5, 4),
                    "context_recall": round(m.context_recall, 4),
                    "context_precision": round(m.context_precision, 4),
                    "retrieval_ms": lat_ms,
                    "gold_lexical_overlap": lex_ov,
                    "overlap_group": bucket,
                }
            )

        summaries.append(
            V3PipelineSummary(
                dataset_version=dataset_version,
                git_commit=git_commit,
                split=split,
                pipeline_name=p_name,
                reranker_backend=reranker.active_backend,
                embedding_model=settings.embedding_model,
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
                fetch_k=fetch_k,
                top_k=5,
                corpus_docs=corpus_docs,
                corpus_chunks=corpus_chunks,
                answerable_count=len(answerable),
                unanswerable_count=len(unanswerable),
                hit_at_5=round(statistics.mean(hit5s), 4) if hit5s else 0.0,
                hit_at_15=round(statistics.mean(hit15s), 4) if hit15s else 0.0,
                mrr=round(statistics.mean(mrrs), 4) if mrrs else 0.0,
                ndcg_at_5=round(statistics.mean(ndcgs), 4) if ndcgs else 0.0,
                context_recall=round(statistics.mean(recalls), 4) if recalls else 0.0,
                context_precision=round(statistics.mean(precisions), 4) if precisions else 0.0,
                p50_retrieval_ms=_pct(latencies, 0.50),
                p95_retrieval_ms=_pct(latencies, 0.95),
                mean_retrieval_ms=round(statistics.mean(latencies), 2) if latencies else 0.0,
                is_latency_row=(p_name == "hybrid_rrf_fetch15_no_rerank"),
            )
        )

    # Save retrieval per-question CSV
    ret_csv = out_dir / "per_question_retrieval.csv"
    if per_q_rows:
        with ret_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(per_q_rows[0].keys()))
            writer.writeheader()
            writer.writerows(per_q_rows)

    # Save lexical overlap comparison
    overlap_report: dict[str, Any] = {
        "dataset_version": dataset_version,
        "git_commit": git_commit,
        "split": split,
        "answerable_count": len(answerable),
        "threshold": 0.25,
        "pipelines": {},
    }
    for p_name, buckets in overlap_buckets.items():
        overlap_report["pipelines"][p_name] = {
            b_name: {
                "count": len(vals),
                "hit_at_5": round(statistics.mean([v[0] for v in vals]), 4) if vals else 0.0,
                "mrr": round(statistics.mean([v[1] for v in vals]), 4) if vals else 0.0,
                "note": "inconclusive (n < 10)" if len(vals) < 10 else "sufficient_n",
            }
            for b_name, vals in buckets.items()
        }
    (out_dir / "lexical_overlap_analysis.json").write_text(
        json.dumps(overlap_report, indent=2), encoding="utf-8"
    )

    # End-to-End + RAGAS evaluation on baseline vs flashrank (if enabled and key present)
    if not skip_ragas and llm_service.is_configured and ragas_limit > 0:
        e2e_targets = [
            ("baseline_dense_top5", "dense", 5, reranker_none),
            ("hybrid_rrf_fetch15_flashrank", "hybrid", 15, reranker_flash),
        ]
        e2e_rows: list[dict[str, Any]] = []
        summary_by_name = {s.pipeline_name: s for s in summaries}

        selected_ans = answerable[:ragas_limit]
        selected_unans = unanswerable

        for p_name, mode, fetch_k, reranker in e2e_targets:
            e2e_lats: list[float] = []
            tokens_list: list[int] = []
            ragas_records: list[dict[str, Any]] = []
            idk_correct = 0

            for sample in selected_ans + selected_unans:
                q = sample["question"]
                is_unans = sample.get("category") == "unanswerable"
                t0 = time.perf_counter()
                qvec = llm_service.embed_texts([q])[0] if llm_service.embeddings_ready else None
                if mode == "dense" and qvec is not None:
                    raw = vector_store.dense_search(query_dense_vector=qvec, top_k=fetch_k)
                else:
                    raw = vector_store.hybrid_search(
                        query=q,
                        query_dense_vector=qvec,
                        top_k=fetch_k,
                        prefetch_limit=max(settings.hybrid_prefetch_limit, fetch_k),
                    )
                ranked: list[RankedHit] = reranker.rerank(q, raw, top_k=5)
                ctx = format_context_for_llm(ranked)
                messages = [
                    {
                        "role": "system",
                        "content": (
                            "Answer ONLY using the numbered sources below. Cite [1], [2], etc. "
                            "If the sources do not contain the answer, respond exactly with: "
                            "\"I don't know based on the provided documents.\""
                        ),
                    },
                    {"role": "user", "content": f"Sources:\n{ctx}\n\nQuestion: {q}"},
                ]
                try:
                    answer = llm_service.chat_completion(messages, temperature=0.1)
                except Exception as exc:
                    answer = f"ERROR: {exc}"
                lat_ms = round((time.perf_counter() - t0) * 1000, 2)
                e2e_lats.append(lat_ms)
                tok = max(1, (len(ctx) + len(q) + len(answer)) // 4)
                tokens_list.append(tok)

                if is_unans:
                    if "don't know" in answer.lower() or "not contain" in answer.lower():
                        idk_correct += 1
                elif not answer.startswith("ERROR:"):
                    ragas_records.append(
                        {
                            "question": q,
                            "answer": answer,
                            "contexts": [h.chunk.content for h in ranked],
                            "ground_truth": sample["ground_truth"],
                        }
                    )

                e2e_rows.append(
                    {
                        "dataset_version": dataset_version,
                        "git_commit": git_commit,
                        "split": split,
                        "pipeline": p_name,
                        "reranker_backend": reranker.active_backend,
                        "sample_id": sample["sample_id"],
                        "category": sample["category"],
                        "e2e_ms": lat_ms,
                        "tokens_est": tok,
                        "answer_preview": answer[:200].replace("\n", " "),
                    }
                )
                time.sleep(0.5)

            ragas_scores, ragas_note = _run_ragas_batch(llm_service, ragas_records)
            s_obj = summary_by_name[p_name]
            s_obj.e2e_sample_count = len(selected_ans) + len(selected_unans)
            s_obj.p50_e2e_ms = _pct(e2e_lats, 0.50)
            s_obj.p95_e2e_ms = _pct(e2e_lats, 0.95)
            s_obj.avg_tokens_per_question = round(statistics.mean(tokens_list), 1) if tokens_list else 0.0
            s_obj.cost_per_question_usd = estimate_cost_usd(
                int(s_obj.avg_tokens_per_question), 120, 16, chat_model=settings.gemini_model
            )
            s_obj.unanswerable_idk_rate = (
                round(idk_correct / len(selected_unans), 4) if selected_unans else None
            )
            s_obj.ragas_faithfulness = ragas_scores.get("faithfulness")
            s_obj.ragas_answer_relevancy = ragas_scores.get("answer_relevancy")
            s_obj.ragas_context_precision = ragas_scores.get("context_precision")
            s_obj.ragas_context_recall = ragas_scores.get("context_recall")
            s_obj.ragas_note = ragas_note

        if e2e_rows:
            e2e_csv = out_dir / "per_question_e2e.csv"
            with e2e_csv.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(e2e_rows[0].keys()))
                writer.writeheader()
                writer.writerows(e2e_rows)

    summary_payload = {
        "dataset_version": dataset_version,
        "git_commit": git_commit,
        "split": split,
        "corpus_docs": corpus_docs,
        "corpus_chunks": corpus_chunks,
        "answerable_count": len(answerable),
        "unanswerable_count": len(unanswerable),
        "summaries": [asdict(s) for s in summaries],
    }
    (out_dir / "eval_summary.json").write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )
    summary_csv = out_dir / "eval_summary.csv"
    dict_rows = [asdict(s) for s in summaries]
    with summary_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(dict_rows[0].keys()))
        writer.writeheader()
        writer.writerows(dict_rows)

    return summary_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run unified v3 DocuMind evaluation.")
    parser.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    parser.add_argument("--ragas-limit", type=int, default=15)
    parser.add_argument("--skip-ragas", action="store_true")
    args = parser.parse_args()

    res = run_v3_evaluation(
        split=args.split,
        ragas_limit=args.ragas_limit,
        skip_ragas=args.skip_ragas,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
