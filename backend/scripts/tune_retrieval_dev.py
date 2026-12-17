"""Run Task 8 retrieval ablations on the DEV split only (never touches TEST).

Saves results to backend/eval_results_v3/dev/ablation_dev.json and ablation_dev.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import Settings  # noqa: E402
from app.evaluation.metrics import evaluate_retrieval_sample  # noqa: E402
from app.ingestion.chunker import ExtractedElement, chunk_extracted_elements  # noqa: E402
from app.llm import LLMService  # noqa: E402
from app.models.schemas import DocumentChunk  # noqa: E402
from app.retrieval.reranker import CrossEncoderReranker  # noqa: E402
from app.retrieval.sparse import tokenize  # noqa: E402
from app.retrieval.vector_store import QdrantHybridStore, clear_vector_store_cache, get_vector_store  # noqa: E402
from app.storage.manifest import DocumentStore  # noqa: E402

DATASET_PATH = BACKEND_DIR.parent / "data" / "eval_corpus" / "eval_dataset_v3.jsonl"
OUT_DIR = BACKEND_DIR / "eval_results_v3" / "dev"


def _pct(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil(q * len(s))) - 1))
    return round(s[idx], 2)


def _load_dev_answerable() -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in DATASET_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [r for r in rows if r["split"] == "dev" and r["category"] != "unanswerable"]


def _eval_store(
    name: str,
    samples: list[dict[str, Any]],
    vs: QdrantHybridStore,
    llm: LLMService,
    reranker: CrossEncoderReranker,
    fetch_k: int = 15,
    conditional_rewrite: bool = False,
    query_prefix: str = "",
) -> dict[str, Any]:
    hit5s, hit15s, mrrs, ndcgs, lats = [], [], [], [], []
    rerank_none = CrossEncoderReranker(backend="none")
    rewrites_triggered = 0

    for s in samples:
        q = s["question"]
        t0 = time.perf_counter()
        qvec = llm.embed_texts([f"{query_prefix}{q}"])[0]
        raw = vs.hybrid_search(q, qvec, top_k=fetch_k, prefetch_limit=max(24, fetch_k))
        ranked = reranker.rerank(q, raw, top_k=5)

        if conditional_rewrite and ranked and (ranked[0].rerank_score or 0.0) < 0.05:
            rewritten = " ".join(tokenize(q)[:12])
            if rewritten and rewritten != q:
                rewrites_triggered += 1
                qvec2 = llm.embed_texts([f"{query_prefix}{rewritten}"])[0]
                raw2 = vs.hybrid_search(rewritten, qvec2, top_k=fetch_k, prefetch_limit=max(24, fetch_k))
                seen = {h.chunk.chunk_id: h for h in raw}
                for h in raw2:
                    if h.chunk.chunk_id not in seen:
                        seen[h.chunk.chunk_id] = h
                ranked = reranker.rerank(q, list(seen.values()), top_k=5)

        lat_ms = round((time.perf_counter() - t0) * 1000, 2)
        m = evaluate_retrieval_sample(ranked, s["expected_sources"], k=5)
        m15 = evaluate_retrieval_sample(rerank_none.rerank(q, raw, top_k=len(raw)), s["expected_sources"], k=fetch_k)
        hit5s.append(m.hit_at_5)
        hit15s.append(m15.hit_at_5)
        mrrs.append(m.mrr)
        ndcgs.append(m.ndcg_at_5)
        lats.append(lat_ms)

    return {
        "experiment": name,
        "split": "dev",
        "n": len(samples),
        "hit_at_5": round(statistics.mean(hit5s), 4),
        "hit_at_15": round(statistics.mean(hit15s), 4),
        "mrr": round(statistics.mean(mrrs), 4),
        "ndcg_at_5": round(statistics.mean(ndcgs), 4),
        "p50_ms": _pct(lats, 0.50),
        "p95_ms": _pct(lats, 0.95),
        "rewrites_triggered": rewrites_triggered,
    }


def _rechunk_corpus(
    store: DocumentStore,
    chunk_size: int,
    chunk_overlap: int,
    add_table_title: bool = False,
) -> list[DocumentChunk]:
    all_chunks: list[DocumentChunk] = []
    for doc in store.list_documents():
        old_chunks = store.get_chunks(doc.doc_id)
        elems: list[ExtractedElement] = []
        for ch in old_chunks:
            content = ch.content
            if add_table_title and ch.element_type == "table" and ch.section:
                prefix = f"[Table: {ch.section}]\n"
                if not content.startswith(prefix):
                    content = prefix + content
            elems.append(
                ExtractedElement(
                    page_number=ch.page_number,
                    element_type=ch.element_type,
                    content=content,
                    section=ch.section,
                    markdown_table=ch.markdown_table,
                    chart_summary=ch.chart_summary,
                    bbox=ch.bbox,
                    metadata=ch.metadata,
                )
            )
        all_chunks.extend(
            chunk_extracted_elements(
                elems, doc.doc_id, doc.filename, chunk_size=chunk_size, chunk_overlap=chunk_overlap
            )
        )
    return all_chunks


def _build_temp_index(
    chunks: list[DocumentChunk],
    embedding_model: str,
    embedding_dim: int,
    passage_prefix: str = "",
) -> tuple[tempfile.TemporaryDirectory, QdrantHybridStore, LLMService]:
    tmp = tempfile.TemporaryDirectory()
    s = Settings(
        qdrant_mode="local",
        qdrant_path=tmp.name,
        qdrant_collection="ablation_tmp",
        embedding_model=embedding_model,
        embedding_dim=embedding_dim,
    )
    clear_vector_store_cache()
    vs = get_vector_store(s)
    llm = LLMService(s)
    texts = [f"{passage_prefix}{c.section}\n{c.content}".strip() for c in chunks]
    vecs: list[list[float]] = []
    for i in range(0, len(texts), 64):
        vecs.extend(llm.embed_texts(texts[i : i + 64]))
    for i in range(0, len(chunks), 200):
        vs.upsert_chunks(chunks[i : i + 200], dense_vectors=vecs[i : i + 200])
    return tmp, vs, llm


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["candidates", "chunking", "embeddings", "all"], default="all")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    samples = _load_dev_answerable()
    reranker = CrossEncoderReranker(backend="flashrank")
    results: list[dict[str, Any]] = []
    out_json = OUT_DIR / "ablation_dev.json"
    if out_json.exists():
        results = json.loads(out_json.read_text(encoding="utf-8"))

    def _upsert_result(row: dict[str, Any]) -> None:
        nonlocal results
        results = [r for r in results if r["experiment"] != row["experiment"]]
        results.append(row)
        out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        with (OUT_DIR / "ablation_dev.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(results[0].keys()))
            w.writeheader()
            w.writerows(results)
        print("SAVED:", json.dumps(row))

    base_settings = Settings(
        qdrant_mode="local",
        qdrant_path=str(BACKEND_DIR / "data" / "eval_corpus_qdrant"),
        qdrant_collection="documind_eval_v3",
        storage_dir=str(BACKEND_DIR / "data" / "eval_corpus_storage"),
    )
    store = DocumentStore(Path(base_settings.storage_dir))

    if args.stage in {"candidates", "all"}:
        clear_vector_store_cache()
        vs = get_vector_store(base_settings)
        llm = LLMService(base_settings)
        llm.embed_texts(["warmup"])
        for fk in (10, 15, 25):
            _upsert_result(_eval_store(f"flashrank_k{fk}", samples, vs, llm, reranker, fetch_k=fk))
        _upsert_result(
            _eval_store("flashrank_k15_cond_rewrite", samples, vs, llm, reranker, fetch_k=15, conditional_rewrite=True)
        )
        clear_vector_store_cache()

    if args.stage in {"chunking", "all"}:
        for cs, ov, tbl_title in [(600, 100, False), (1200, 150, False), (900, 150, True)]:
            label = f"chunk_{cs}_{ov}" + ("_table_title" if tbl_title else "")
            chunks = _rechunk_corpus(store, cs, ov, add_table_title=tbl_title)
            tmp, vs, llm = _build_temp_index(chunks, "all-MiniLM-L6-v2", 384)
            try:
                _upsert_result(_eval_store(label, samples, vs, llm, reranker, fetch_k=15))
            finally:
                clear_vector_store_cache()
                tmp.cleanup()

    if args.stage in {"embeddings", "all"}:
        base_chunks = _rechunk_corpus(store, 900, 150, add_table_title=False)
        for model_name, dim, q_pre, p_pre in [
            ("BAAI/bge-small-en-v1.5", 384, "", ""),
            ("intfloat/e5-small-v2", 384, "query: ", "passage: "),
        ]:
            tmp, vs, llm = _build_temp_index(base_chunks, model_name, dim, passage_prefix=p_pre)
            try:
                _upsert_result(
                    _eval_store(f"embed_{model_name}", samples, vs, llm, reranker, fetch_k=15, query_prefix=q_pre)
                )
            finally:
                clear_vector_store_cache()
                tmp.cleanup()


if __name__ == "__main__":
    main()
