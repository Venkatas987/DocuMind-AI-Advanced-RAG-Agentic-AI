"""Unit tests for the stopword-filtered, score-aware 'I don't know' gate (20 off-topic queries)."""

from __future__ import annotations

from pathlib import Path

from app.agents.nodes import AgentNodes
from app.config import Settings
from app.llm import LLMService
from app.models.schemas import DocumentChunk
from app.retrieval.reranker import RankedHit
from app.retrieval.vector_store import clear_vector_store_cache, get_vector_store
from app.storage.manifest import DocumentStore


class _ShouldNotCallLLM(LLMService):
    @property
    def is_configured(self) -> bool:
        return True

    def chat_completion(self, messages, temperature: float = 0.1, max_tokens: int = 1200) -> str:
        raise AssertionError("LLM should not be called when grade_context_node rejects off-topic hits")


OFF_TOPIC_QUESTIONS = [
    "What was Nvidia's exact quarterly data center revenue in Q2 2026?",
    "Who won the 2024 Nobel Prize in Chemistry?",
    "What is the default PostgreSQL port and vacuum threshold?",
    "How many calories are in a standard Margherita pizza?",
    "What was the closing stock price of Apple Inc. on November 12, 2025?",
    "Which airline operates direct flights between Hyderabad and Zurich?",
    "What is the maximum towing capacity of a 2025 Ford F-150 Lightning?",
    "What GPU hourly rate does AWS charge for p5.48xlarge instances?",
    "What is the exact price of a SpaceX Falcon 9 rideshare launch per kilogram?",
    "Which Indian state produces the largest share of Robusta coffee beans?",
    "What is the boiling point of liquid helium at 2 atmospheres of pressure?",
    "How many active monthly users did Spotify report in Q1 2026?",
    "What is the default session timeout in Azure Active Directory B2C?",
    "Who holds the men's marathon world record as of 2025?",
    "What is the recommended tire pressure for a 2024 Honda Civic Sedan?",
    "What is the chemical formula for caffeine?",
    "How many goals were scored in the 2022 FIFA World Cup final?",
    "Which planet in the solar system has the strongest magnetic field?",
    "What is the capital city of Iceland?",
    "How many strings does a standard concert harp have?",
]


def test_20_off_topic_questions_blocked_by_idk_gate(tmp_path: Path) -> None:
    clear_vector_store_cache()
    settings = Settings(
        qdrant_mode="local",
        qdrant_path=str(tmp_path / "qdrant"),
        storage_dir=str(tmp_path / "storage"),
        local_embeddings_enabled=False,
        reranker_backend="heuristic",
    )
    store = DocumentStore(tmp_path / "storage")
    vs = get_vector_store(settings)
    llm = _ShouldNotCallLLM(settings)
    nodes = AgentNodes(settings, store, vs, llm)

    # Simulate low-relevance technical corpus chunks returned for each off-topic query
    irrelevant_chunk = DocumentChunk(
        chunk_id="doc1_p1_c0",
        doc_id="doc1",
        doc_name="RFC_8259_JSON.txt",
        page_number=1,
        chunk_index=0,
        element_type="text",
        section="JSON Syntax",
        content="JSON supports objects, arrays, numbers, strings, booleans, and null.",
        token_estimate=12,
    )
    low_flashrank_hit = RankedHit(
        chunk=irrelevant_chunk,
        fused_score=0.05,
        rerank_score=0.0005,
        final_score=0.0005,
    )

    for q in OFF_TOPIC_QUESTIONS:
        graded = nodes.grade_context_node(
            {
                "query": q,
                "route": "qa",
                "retrieved_hits": [low_flashrank_hit],
                "retrieval_stats": {"reranker_backend": "flashrank"},
                "retry_count": 1,
                "trace": [],
            }
        )
        assert graded["context_sufficient"] is False, f"Off-topic leaked: {q}"
        out = nodes.qa_synthesis_node(
            {
                "query": q,
                "retrieved_hits": [low_flashrank_hit],
                "context_sufficient": graded["context_sufficient"],
                "warnings": [],
                "trace": [],
            }
        )
        assert "don't know" in out["answer"].lower()
        assert out["citations"] == []

    # Verify a relevant hit passes cleanly
    good_hit = RankedHit(
        chunk=irrelevant_chunk,
        fused_score=0.8,
        rerank_score=0.92,
        final_score=0.92,
    )
    graded_good = nodes.grade_context_node(
        {
            "query": "What types does JSON support?",
            "route": "qa",
            "retrieved_hits": [good_hit],
            "retrieval_stats": {"reranker_backend": "flashrank"},
            "retry_count": 0,
            "trace": [],
        }
    )
    assert graded_good["context_sufficient"] is True
    clear_vector_store_cache()
