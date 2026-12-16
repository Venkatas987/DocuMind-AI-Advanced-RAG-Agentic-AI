import math
from dataclasses import dataclass
from typing import Any

from app.retrieval.reranker import RankedHit
from app.retrieval.sparse import tokenize

# Published per-1M token pricing (USD) for transparent cost tracking
_MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
}
_EMBEDDING_PRICE_PER_1M: dict[str, float] = {
    "text-embedding-3-small": 0.02,
    "text-embedding-3-large": 0.13,
}


@dataclass
class RetrievalSampleMetrics:
    hit_at_5: float
    mrr: float
    context_recall: float
    context_precision: float
    ndcg_at_5: float = 0.0


def compute_ndcg_at_k(relevant_positions: list[int], total_expected: int, k: int = 5) -> float:
    """Compute binary nDCG@K from 1-based relevant rank positions."""
    if not relevant_positions or total_expected <= 0:
        return 0.0
    dcg = sum(1.0 / math.log2(rank + 1) for rank in relevant_positions if rank <= k)
    ideal_hits = min(k, total_expected, len(relevant_positions))
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return (dcg / idcg) if idcg > 0 else 0.0


def compute_lexical_overlap(query: str, text: str) -> float:
    """Compute fraction of query tokens present in text (0.0 to 1.0)."""
    q_tokens = set(tokenize(query))
    if not q_tokens:
        return 0.0
    t_tokens = set(tokenize(text))
    return len(q_tokens & t_tokens) / len(q_tokens)


def _hit_matches_expected(
    hit: RankedHit,
    expected_doc: str,
    expected_pages: list[int],
    expected_keywords: list[str] | None = None,
) -> bool:
    doc_match = expected_doc.lower() in hit.chunk.doc_name.lower()
    page_match = hit.chunk.page_number in expected_pages
    if not (doc_match and page_match):
        return False
    if expected_keywords:
        lowered = hit.chunk.content.lower()
        return any(kw.lower() in lowered for kw in expected_keywords)
    return True


def evaluate_retrieval_sample(
    hits: list[RankedHit],
    expected_sources: list[dict[str, Any]],
    k: int = 5,
) -> RetrievalSampleMetrics:
    """Compute Hit@K, MRR, Context Recall, and Context Precision for one query."""
    top_hits = hits[:k]
    if not top_hits or not expected_sources:
        return RetrievalSampleMetrics(0.0, 0.0, 0.0, 0.0)

    first_relevant_rank: int | None = None
    matched_sources: set[int] = set()
    relevant_positions: list[int] = []

    for rank, hit in enumerate(top_hits, start=1):
        hit_is_rel = False
        for src_idx, src in enumerate(expected_sources):
            if _hit_matches_expected(
                hit,
                expected_doc=str(src["doc_name"]),
                expected_pages=list(src["pages"]),
                expected_keywords=src.get("keywords"),
            ):
                hit_is_rel = True
                matched_sources.add(src_idx)
        if hit_is_rel:
            relevant_positions.append(rank)
            if first_relevant_rank is None:
                first_relevant_rank = rank

    hit_at_k = 1.0 if first_relevant_rank is not None else 0.0
    mrr = (1.0 / first_relevant_rank) if first_relevant_rank is not None else 0.0
    recall = len(matched_sources) / len(expected_sources)

    # Average precision at k over relevant ranks
    if not relevant_positions:
        precision = 0.0
    else:
        running_rel = 0
        ap_sum = 0.0
        for rank in range(1, len(top_hits) + 1):
            if rank in relevant_positions:
                running_rel += 1
                ap_sum += running_rel / rank
        precision = ap_sum / len(relevant_positions)

    ndcg = compute_ndcg_at_k(relevant_positions, len(expected_sources), k=k)
    return RetrievalSampleMetrics(
        hit_at_5=hit_at_k,
        mrr=mrr,
        context_recall=recall,
        context_precision=precision,
        ndcg_at_5=ndcg,
    )


def estimate_cost_usd(
    prompt_tokens: int,
    completion_tokens: int,
    embedding_tokens: int,
    chat_model: str = "gemini-3.5-flash-lite",
    embedding_model: str = "all-MiniLM-L6-v2",
) -> float:
    """Estimate cost (0.0 for free-tier Gemini & local sentence-transformers)."""
    if chat_model.startswith("gemini") and embedding_model == "all-MiniLM-L6-v2":
        return 0.0
    in_price, out_price = _MODEL_PRICING_PER_1M.get(chat_model, (0.0, 0.0))
    emb_price = _EMBEDDING_PRICE_PER_1M.get(embedding_model, 0.0)
    cost = (
        (prompt_tokens / 1_000_000) * in_price
        + (completion_tokens / 1_000_000) * out_price
        + (embedding_tokens / 1_000_000) * emb_price
    )
    return round(cost, 6)
