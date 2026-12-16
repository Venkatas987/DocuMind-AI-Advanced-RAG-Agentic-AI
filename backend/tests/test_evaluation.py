from app.evaluation.dataset import build_benchmark_dataset
from app.evaluation.metrics import estimate_cost_usd, evaluate_retrieval_sample
from app.evaluation.runner import run_ab_benchmark
from app.llm import LLMService
from app.models.schemas import DocumentChunk
from app.retrieval.reranker import RankedHit
from app.retrieval.vector_store import clear_vector_store_cache, get_vector_store


def test_benchmark_dataset_has_50_to_100_pairs():
    samples = build_benchmark_dataset()
    assert 50 <= len(samples) <= 100
    categories = {s.category for s in samples}
    assert {"text", "table", "chart", "ocr", "cross_doc"}.issubset(categories)


def test_retrieval_metrics_and_benchmark_runner(tmp_settings, tmp_path):
    vs = get_vector_store(tmp_settings)
    llm = LLMService(tmp_settings)
    try:
        chunks = [
            DocumentChunk(
                chunk_id="c1",
                doc_id="d1",
                doc_name="Acme_Q3_2026_Financial_Performance.pdf",
                page_number=1,
                chunk_index=0,
                element_type="text",
                content="In Q3 2026, Acme Cloud Systems delivered total revenue of $205.0 million.",
            ),
            DocumentChunk(
                chunk_id="c2",
                doc_id="d2",
                doc_name="Acme_Q4_2026_Strategic_Outlook_Scanned.pdf",
                page_number=2,
                chunk_index=0,
                element_type="ocr",
                content="Approved capital allocation for Q4 2026 GPU inference clusters is $48.0 million for H200.",
            ),
        ]
        tmp_settings.embedding_dim = 4
        vs.dense_dim = 4
        vs.upsert_chunks(chunks, dense_vectors=[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])

        ranked = [RankedHit(chunk=chunks[0], fused_score=0.5, rerank_score=0.8, final_score=0.8)]
        m = evaluate_retrieval_sample(
            ranked,
            [{"doc_name": "Acme_Q3_2026_Financial_Performance.pdf", "pages": [1], "keywords": ["205.0"]}],
        )
        assert m.hit_at_5 == 1.0
        assert m.mrr == 1.0
        assert estimate_cost_usd(1000, 500, 2000) == 0.0

        subset = build_benchmark_dataset()[:4]
        out_dir = tmp_path / "eval_out"
        summary = run_ab_benchmark(
            settings=tmp_settings,
            vector_store=vs,
            llm_service=llm,
            output_dir=out_dir,
            samples=subset,
            run_ragas=False,
        )
        assert len(summary["summaries"]) == 3
        assert (out_dir / "benchmark_summary.json").exists()
        assert (out_dir / "benchmark_summary.csv").exists()
        assert (out_dir / "per_question_results.csv").exists()
    finally:
        clear_vector_store_cache()
