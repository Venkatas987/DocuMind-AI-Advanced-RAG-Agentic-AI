"""Run quota-safe cached RAGAS (Faithfulness, AnswerRelevancy strictness=1, ContextPrecision, ContextRecall)."""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from langchain_core.embeddings import Embeddings

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.agents.nodes import DATA_ONLY_GUARD  # noqa: E402
from app.config import Settings  # noqa: E402
from app.llm import LLMService  # noqa: E402
from app.retrieval.citations import format_context_for_llm  # noqa: E402
from app.retrieval.reranker import CrossEncoderReranker  # noqa: E402
from app.retrieval.vector_store import clear_vector_store_cache, get_vector_store  # noqa: E402


class _LocalEmb(Embeddings):
    def __init__(self, llm: LLMService) -> None:
        self.llm = llm

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.llm.embed_texts(texts)

    def embed_query(self, text: str) -> list[float]:
        vecs = self.llm.embed_texts([text])
        return vecs[0] if vecs else [0.0] * self.llm.settings.embedding_dim


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(BACKEND_DIR.parent),
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test"], required=True)
    parser.add_argument("--limit", type=int, default=12)
    args = parser.parse_args()

    out_dir = BACKEND_DIR / "eval_results_v3" / args.split
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / f"ragas_answers_cache_{args.split}.json"

    dataset = [
        json.loads(line)
        for line in (BACKEND_DIR.parent / "data" / "eval_corpus" / "eval_dataset_v3.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    samples = [r for r in dataset if r["split"] == args.split and r["category"] != "unanswerable"][: args.limit]

    settings = Settings(
        qdrant_mode="local",
        qdrant_path=str(BACKEND_DIR / "data" / "eval_corpus_qdrant"),
        qdrant_collection="documind_eval_v3",
        storage_dir=str(BACKEND_DIR / "data" / "eval_corpus_storage"),
        chunk_size=600,
        chunk_overlap=100,
        gemini_daily_cap=0,  # Offline eval script uses Gemini directly with retry
    )
    clear_vector_store_cache()
    vs = get_vector_store(settings)
    llm = LLMService(settings)
    reranker = CrossEncoderReranker(backend="flashrank")
    llm.embed_texts(["warmup"])

    cached: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))

    records: list[dict[str, Any]] = []
    for s in samples:
        sid = s["sample_id"]
        if sid in cached and not str(cached[sid].get("answer", "")).startswith("ERROR:"):
            records.append(cached[sid])
            continue

        q = s["question"]
        qvec = llm.embed_texts([q])[0]
        raw = vs.hybrid_search(q, qvec, top_k=15, prefetch_limit=24)
        ranked = reranker.rerank(q, raw, top_k=5)
        ctx = format_context_for_llm(ranked)
        messages = [
            {
                "role": "system",
                "content": DATA_ONLY_GUARD
                + (
                    "You are DocuMind AI. Answer the question concisely and directly using ONLY "
                    "the numbered sources below. Cite [1], [2], etc. "
                    "If the sources lack the answer, say: \"I don't know based on the provided documents.\""
                ),
            },
            {"role": "user", "content": f"Sources:\n{ctx}\n\nQuestion: {q}"},
        ]
        try:
            ans = llm.chat_completion(messages, temperature=0.1, max_tokens=600)
        except Exception as exc:
            ans = f"ERROR: {exc}"
        rec = {
            "sample_id": sid,
            "question": q,
            "answer": ans,
            "contexts": [h.chunk.content for h in ranked],
            "ground_truth": s["ground_truth"],
        }
        cached[sid] = rec
        cache_path.write_text(json.dumps(cached, indent=2), encoding="utf-8")
        records.append(rec)
        print(f"Generated {sid}: {ans[:80].replace(chr(10), ' ')}")
        time.sleep(1.5)

    valid = [r for r in records if not str(r["answer"]).startswith("ERROR:")]
    print(f"Valid generated answers: {len(valid)}/{len(records)}")

    from datasets import Dataset
    from ragas import RunConfig, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness

    judge_llm = LangchainLLMWrapper(llm.get_chat_model(temperature=0.0, max_output_tokens=1024))
    judge_emb = LangchainEmbeddingsWrapper(_LocalEmb(llm))
    metrics = [
        Faithfulness(llm=judge_llm),
        AnswerRelevancy(llm=judge_llm, embeddings=judge_emb, strictness=1),
        ContextPrecision(llm=judge_llm),
        ContextRecall(llm=judge_llm),
    ]
    run_cfg = RunConfig(max_workers=1, max_retries=4, timeout=90)

    all_rows: list[dict[str, Any]] = []
    for i in range(0, len(valid), 5):
        batch = valid[i : i + 5]
        ds = Dataset.from_dict(
            {
                "question": [r["question"] for r in batch],
                "answer": [r["answer"] for r in batch],
                "contexts": [r["contexts"] for r in batch],
                "ground_truth": [r["ground_truth"] for r in batch],
            }
        )
        res = evaluate(dataset=ds, metrics=metrics, run_config=run_cfg, raise_exceptions=False)
        df = res.to_pandas()
        for j, row in df.iterrows():
            all_rows.append(
                {
                    "sample_id": batch[j]["sample_id"],
                    "faithfulness": None if math.isnan(float(row.get("faithfulness", float("nan")))) else round(float(row["faithfulness"]), 4),
                    "answer_relevancy": None if math.isnan(float(row.get("answer_relevancy", float("nan")))) else round(float(row["answer_relevancy"]), 4),
                    "context_precision": None if math.isnan(float(row.get("context_precision", float("nan")))) else round(float(row["context_precision"]), 4),
                    "context_recall": None if math.isnan(float(row.get("context_recall", float("nan")))) else round(float(row["context_recall"]), 4),
                }
            )
        print(f"Scored batch {i // 5 + 1} ({len(all_rows)}/{len(valid)})")
        time.sleep(2.0)

    def _mean(col: str) -> tuple[float | None, int]:
        vals = [r[col] for r in all_rows if r[col] is not None]
        return (round(sum(vals) / len(vals), 4) if vals else None), len(vals)

    f_m, f_n = _mean("faithfulness")
    ar_m, ar_n = _mean("answer_relevancy")
    cp_m, cp_n = _mean("context_precision")
    cr_m, cr_n = _mean("context_recall")

    summary = {
        "dataset_version": "v3.0-real34",
        "git_commit": _git_commit(),
        "split": args.split,
        "requested_n": len(samples),
        "valid_answers_n": len(valid),
        "pipeline": "hybrid_rrf_fetch15_flashrank",
        "chunk_size": 600,
        "chunk_overlap": 100,
        "embedding_model": settings.embedding_model,
        "judge_model": settings.gemini_model,
        "answer_relevancy_strictness": 1,
        "faithfulness": f_m,
        "faithfulness_n": f_n,
        "answer_relevancy": ar_m,
        "answer_relevancy_n": ar_n,
        "context_precision": cp_m,
        "context_precision_n": cp_n,
        "context_recall": cr_m,
        "context_recall_n": cr_n,
    }
    (out_dir / f"ragas_summary_{args.split}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if all_rows:
        with (out_dir / f"ragas_per_sample_{args.split}.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
            w.writeheader()
            w.writerows(all_rows)
    print("RAGAS SUMMARY:", json.dumps(summary, indent=2))
    clear_vector_store_cache()


if __name__ == "__main__":
    main()
