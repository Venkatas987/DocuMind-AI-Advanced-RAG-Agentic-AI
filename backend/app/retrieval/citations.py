import re

from app.models.schemas import Citation
from app.retrieval.reranker import RankedHit

_CITATION_TAG_RE = re.compile(r"\[(\d+)\]")


def format_context_for_llm(hits: list[RankedHit]) -> str:
    """Format ranked chunks with explicit 1-based source tags for grounded generation."""
    blocks: list[str] = []
    for idx, hit in enumerate(hits, start=1):
        chunk = hit.chunk
        header = (
            f"[{idx}] Document: {chunk.doc_name} | Page: {chunk.page_number} "
            f"| Type: {chunk.element_type}"
        )
        if chunk.section:
            header += f" | Section: {chunk.section}"
        blocks.append(f"{header}\n{chunk.content}")
    return "\n\n---\n\n".join(blocks)


def build_verified_citations(
    answer_text: str,
    hits: list[RankedHit],
    include_all_if_untagged: bool = True,
) -> list[Citation]:
    """Extract and verify [n] citations against retrieved chunks."""
    if not hits:
        return []

    referenced_indices: list[int] = []
    seen: set[int] = set()
    for match in _CITATION_TAG_RE.finditer(answer_text):
        idx = int(match.group(1))
        if 1 <= idx <= len(hits) and idx not in seen:
            seen.add(idx)
            referenced_indices.append(idx)

    if not referenced_indices and include_all_if_untagged:
        referenced_indices = list(range(1, min(len(hits), 4) + 1))

    citations: list[Citation] = []
    for idx in referenced_indices:
        hit = hits[idx - 1]
        chunk = hit.chunk
        snippet = chunk.content.strip()
        if len(snippet) > 360:
            snippet = snippet[:357].rstrip() + "..."
        citations.append(
            Citation(
                citation_index=idx,
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                doc_name=chunk.doc_name,
                page_number=chunk.page_number,
                element_type=chunk.element_type,
                section=chunk.section,
                snippet=snippet,
                score=round(hit.final_score, 4),
                dense_score=round(hit.dense_score, 4) if hit.dense_score is not None else None,
                sparse_score=round(hit.sparse_score, 4) if hit.sparse_score is not None else None,
                rerank_score=round(hit.rerank_score, 4) if hit.rerank_score is not None else None,
                bbox=chunk.bbox,
                page_image_url=f"/api/documents/{chunk.doc_id}/pages/{chunk.page_number}/image",
            )
        )
    return citations
