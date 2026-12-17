"""Re-index documind_eval_v3 with winning dev config (600/100 + table title) and measure cold vs cached speed."""

from __future__ import annotations

import json
import math
import shutil
import sys
import time
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import Settings  # noqa: E402
from app.ingestion.chunker import ExtractedElement, chunk_extracted_elements  # noqa: E402
from app.llm import LLMService  # noqa: E402
from app.retrieval.reranker import CrossEncoderReranker  # noqa: E402
from app.retrieval.vector_store import clear_vector_store_cache, get_vector_store  # noqa: E402
from app.storage.manifest import DocumentStore  # noqa: E402


def _pct(vals: list[float], q: float) -> float:
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil(q * len(s))) - 1))
    return round(s[idx], 2)


def main() -> None:
    qdrant_dir = BACKEND_DIR / "data" / "eval_corpus_qdrant"
    storage_dir = BACKEND_DIR / "data" / "eval_corpus_storage"
    clear_vector_store_cache()
    if qdrant_dir.exists():
        shutil.rmtree(qdrant_dir)

    settings = Settings(
        qdrant_mode="local",
        qdrant_path=str(qdrant_dir),
        qdrant_collection="documind_eval_v3",
        storage_dir=str(storage_dir),
        chunk_size=600,
        chunk_overlap=100,
    )
    store = DocumentStore(storage_dir)
    vs = get_vector_store(settings)
    llm = LLMService(settings)

    all_chunks = []
    for doc in store.list_documents():
        old_chunks = store.get_chunks(doc.doc_id)
        elems = []
        for ch in old_chunks:
            content = ch.content
            if ch.element_type == "table" and ch.section:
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
        new_chunks = chunk_extracted_elements(elems, doc.doc_id, doc.filename, chunk_size=600, chunk_overlap=100)
        doc.chunk_count = len(new_chunks)
        store.save_document(doc, new_chunks)
        all_chunks.extend(new_chunks)

    texts = [f"{c.section}\n{c.content}".strip() for c in all_chunks]
    vecs = []
    for i in range(0, len(texts), 64):
        vecs.extend(llm.embed_texts(texts[i : i + 64]))
    for i in range(0, len(all_chunks), 200):
        vs.upsert_chunks(all_chunks[i : i + 200], dense_vectors=vecs[i : i + 200])

    print(f"Re-indexed {len(store.list_documents())} docs, {len(all_chunks)} chunks (600/100 + table title).")

    # Measure cold vs cached retrieval latency on dev (n=51)
    dataset = [
        json.loads(line)
        for line in (BACKEND_DIR.parent / "data" / "eval_corpus" / "eval_dataset_v3.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    dev_ans = [r for r in dataset if r["split"] == "dev" and r["category"] != "unanswerable"]
    reranker = CrossEncoderReranker(backend="flashrank")
    _ = reranker.active_backend

    cold_lats = []
    for r in dev_ans:
        q = r["question"]
        t0 = time.perf_counter()
        qv = llm.embed_texts([q])[0]
        raw = vs.hybrid_search(q, qv, top_k=15, prefetch_limit=24)
        _ = reranker.rerank(q, raw, top_k=5)
        cold_lats.append((time.perf_counter() - t0) * 1000)

    cached_embed_lats = []
    for r in dev_ans:
        q = r["question"]
        t0 = time.perf_counter()
        qv = llm.embed_texts([q])[0]  # Hits _QUERY_EMBED_CACHE
        raw = vs.hybrid_search(q, qv, top_k=15, prefetch_limit=24)
        _ = reranker.rerank(q, raw, top_k=5)  # Hits _FLASHRANK_CACHE
        cached_embed_lats.append((time.perf_counter() - t0) * 1000)

    speed_report = {
        "split": "dev",
        "n": len(dev_ans),
        "corpus_chunks": len(all_chunks),
        "cold_embed_plus_flashrank": {
            "p50_ms": _pct(cold_lats, 0.50),
            "p95_ms": _pct(cold_lats, 0.95),
        },
        "cached_embed_and_flashrank": {
            "p50_ms": _pct(cached_embed_lats, 0.50),
            "p95_ms": _pct(cached_embed_lats, 0.95),
        },
    }
    out_path = BACKEND_DIR / "eval_results_v3" / "dev" / "speed_cache_dev.json"
    out_path.write_text(json.dumps(speed_report, indent=2), encoding="utf-8")
    print("SPEED REPORT:", json.dumps(speed_report, indent=2))
    clear_vector_store_cache()


if __name__ == "__main__":
    main()
