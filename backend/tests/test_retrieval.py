from app.models.schemas import DocumentChunk
from app.retrieval.citations import build_verified_citations
from app.retrieval.reranker import CrossEncoderReranker
from app.retrieval.vector_store import clear_vector_store_cache, get_vector_store


def test_qdrant_hybrid_retrieval_reranking_and_citations(tmp_settings):
    vs = get_vector_store(tmp_settings)
    try:
        chunks = [
            DocumentChunk(
                chunk_id="doc1_p1_c0",
                doc_id="doc1",
                doc_name="report_q3.pdf",
                page_number=1,
                chunk_index=0,
                element_type="text",
                section="Executive Summary",
                content="Acme Cloud Systems reported total Q3 2026 revenue of $205.0 million.",
            ),
            DocumentChunk(
                chunk_id="doc1_p2_c1",
                doc_id="doc1",
                doc_name="report_q3.pdf",
                page_number=2,
                chunk_index=1,
                element_type="table",
                section="Segment Breakdown",
                content="| Segment | Revenue |\n| AI Inference API | $58.0M (+68.4% YoY) |",
                markdown_table="| Segment | Revenue |\n| AI Inference API | $58.0M (+68.4% YoY) |",
            ),
            DocumentChunk(
                chunk_id="doc2_p2_c0",
                doc_id="doc2",
                doc_name="outlook_q4.pdf",
                page_number=2,
                chunk_index=0,
                element_type="ocr",
                section="Scanned Memo",
                content="Approved Q4 GPU cluster expansion budget is $48.0 million for 1,200 H200 GPUs.",
            ),
        ]

        # Deterministic 4-dim mock dense vectors matching config dim
        tmp_settings.embedding_dim = 4
        vs.dense_dim = 4
        dense_vecs = [
            [0.9, 0.1, 0.0, 0.0],
            [0.4, 0.8, 0.1, 0.0],
            [0.1, 0.2, 0.9, 0.1],
        ]
        inserted = vs.upsert_chunks(chunks, dense_vectors=dense_vecs)
        assert inserted == 3

        hits = vs.hybrid_search(
            query="What is the Q4 GPU cluster expansion budget for H200?",
            query_dense_vector=[0.1, 0.1, 0.95, 0.1],
            top_k=3,
        )
        assert len(hits) == 3
        assert hits[0].chunk.doc_id == "doc2"
        assert hits[0].chunk.page_number == 2

        reranker = CrossEncoderReranker(backend="heuristic")
        ranked = reranker.rerank("Q4 GPU cluster H200 budget", hits, top_k=2)
        assert len(ranked) == 2
        assert ranked[0].chunk.chunk_id == "doc2_p2_c0"

        citations = build_verified_citations("Budget is $48.0 million [1]. Invalid [99].", ranked)
        assert len(citations) == 1
        assert citations[0].doc_name == "outlook_q4.pdf"
        assert citations[0].page_number == 2
        assert citations[0].element_type == "ocr"
    finally:
        clear_vector_store_cache()
