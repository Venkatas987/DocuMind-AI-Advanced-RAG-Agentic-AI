from dataclasses import dataclass
from typing import Any, Literal

from app.models.schemas import DocumentChunk
from app.retrieval.sparse import tokenize
from app.retrieval.vector_store import SearchHit

RerankerBackend = Literal["auto", "flashrank", "heuristic", "none"]
_FLASHRANK_CACHE: dict[str, Any] = {}


@dataclass
class RankedHit:
    chunk: DocumentChunk
    fused_score: float
    rerank_score: float | None
    final_score: float
    dense_score: float | None = None
    sparse_score: float | None = None


class CrossEncoderReranker:
    """Reranks fused hybrid retrieval candidates using FlashRank or lexical-semantic scoring."""

    def __init__(self, backend: RerankerBackend = "auto") -> None:
        self.backend = backend
        self._flashrank_ranker = None
        self._resolved_backend: str | None = None

    @property
    def active_backend(self) -> str:
        if self._resolved_backend is not None:
            return self._resolved_backend
        if self.backend == "none":
            self._resolved_backend = "none"
            return self._resolved_backend
        if self.backend == "heuristic":
            self._resolved_backend = "heuristic"
            return self._resolved_backend
        if self.backend in {"auto", "flashrank"}:
            try:
                model_key = "ms-marco-MiniLM-L-12-v2"
                if model_key not in _FLASHRANK_CACHE:
                    from concurrent.futures import ThreadPoolExecutor

                    from flashrank import Ranker  # type: ignore

                    pool = ThreadPoolExecutor(max_workers=1)
                    try:
                        fut = pool.submit(Ranker, model_name=model_key)
                        _FLASHRANK_CACHE[model_key] = fut.result(timeout=10)
                    finally:
                        pool.shutdown(wait=False, cancel_futures=True)
                self._flashrank_ranker = _FLASHRANK_CACHE[model_key]
                self._resolved_backend = "flashrank"
                return self._resolved_backend
            except Exception:
                if self.backend == "flashrank":
                    raise
                self._resolved_backend = "heuristic"
                return self._resolved_backend
        self._resolved_backend = "heuristic"
        return self._resolved_backend

    def rerank(self, query: str, hits: list[SearchHit], top_k: int) -> list[RankedHit]:
        if not hits:
            return []

        backend = self.active_backend
        if backend == "none":
            return [
                RankedHit(
                    chunk=h.chunk,
                    fused_score=h.score,
                    rerank_score=None,
                    final_score=h.score,
                    dense_score=h.dense_score,
                    sparse_score=h.sparse_score,
                )
                for h in hits[:top_k]
            ]

        if backend == "flashrank" and self._flashrank_ranker is not None:
            try:
                return self._rerank_flashrank(query, hits, top_k)
            except Exception:
                # Fall back cleanly to heuristic reranking if model inference fails
                return self._rerank_heuristic(query, hits, top_k)

        return self._rerank_heuristic(query, hits, top_k)

    def _rerank_flashrank(
        self, query: str, hits: list[SearchHit], top_k: int
    ) -> list[RankedHit]:
        from flashrank import RerankRequest  # type: ignore

        passages = []
        hit_by_id: dict[str, SearchHit] = {}
        for idx, hit in enumerate(hits):
            pid = str(idx)
            hit_by_id[pid] = hit
            text = hit.chunk.content
            if hit.chunk.section:
                text = f"[{hit.chunk.section}] {text}"
            passages.append({"id": pid, "text": text})

        results = self._flashrank_ranker.rerank(RerankRequest(query=query, passages=passages))
        ranked: list[RankedHit] = []
        for item in results:
            pid = str(item["id"])
            hit = hit_by_id[pid]
            r_score = float(item["score"])
            ranked.append(
                RankedHit(
                    chunk=hit.chunk,
                    fused_score=hit.score,
                    rerank_score=r_score,
                    final_score=r_score,
                    dense_score=hit.dense_score,
                    sparse_score=hit.sparse_score,
                )
            )
        ranked.sort(key=lambda r: r.final_score, reverse=True)
        return ranked[:top_k]

    def _rerank_heuristic(
        self, query: str, hits: list[SearchHit], top_k: int
    ) -> list[RankedHit]:
        query_tokens = tokenize(query)
        query_set = set(query_tokens)
        query_lower = query.lower()
        wants_table_or_chart = any(
            kw in query_lower
            for kw in ("table", "chart", "figure", "graph", "revenue", "percent", "%", "metric")
        )

        max_fused = max((h.score for h in hits), default=1.0) or 1.0
        ranked: list[RankedHit] = []
        for hit in hits:
            doc_tokens = set(tokenize(f"{hit.chunk.section} {hit.chunk.content}"))
            overlap = len(query_set & doc_tokens) / max(len(query_set), 1)
            phrase_bonus = 0.2 if len(query_lower) > 5 and query_lower in hit.chunk.content.lower() else 0.0
            multimodal_bonus = (
                0.12
                if wants_table_or_chart and hit.chunk.element_type in {"table", "chart"}
                else 0.0
            )
            norm_fused = hit.score / max_fused
            r_score = round(0.55 * overlap + 0.30 * norm_fused + phrase_bonus + multimodal_bonus, 6)
            ranked.append(
                RankedHit(
                    chunk=hit.chunk,
                    fused_score=hit.score,
                    rerank_score=r_score,
                    final_score=r_score,
                    dense_score=hit.dense_score,
                    sparse_score=hit.sparse_score,
                )
            )

        ranked.sort(key=lambda r: r.final_score, reverse=True)
        return ranked[:top_k]
