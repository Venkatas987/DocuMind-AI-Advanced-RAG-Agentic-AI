import logging
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient, models

from app.config import Settings
from app.models.schemas import DocumentChunk
from app.retrieval.sparse import encode_sparse_vector

logger = logging.getLogger(__name__)

_CLIENT_CACHE: dict[tuple[str, str], QdrantClient] = {}


@dataclass
class SearchHit:
    chunk: DocumentChunk
    score: float
    dense_score: float | None = None
    sparse_score: float | None = None


def clear_vector_store_cache() -> None:
    """Close and clear cached Qdrant clients (useful in tests)."""
    for client in _CLIENT_CACHE.values():
        try:
            client.close()
        except Exception as exc:
            logger.debug("Ignoring Qdrant client close error (%s): %s", type(exc).__name__, exc)
    _CLIENT_CACHE.clear()


def _get_qdrant_client(settings: Settings) -> QdrantClient:
    if settings.qdrant_mode == "remote":
        key = ("remote", settings.qdrant_url)
        if key not in _CLIENT_CACHE:
            _CLIENT_CACHE[key] = QdrantClient(
                url=settings.qdrant_url,
                api_key=settings.qdrant_api_key or None,
                timeout=30.0,
            )
        return _CLIENT_CACHE[key]

    resolved_path = str(settings.resolved_qdrant_path.resolve())
    key = ("local", resolved_path)
    if key not in _CLIENT_CACHE:
        _CLIENT_CACHE[key] = QdrantClient(path=resolved_path)
    return _CLIENT_CACHE[key]


class QdrantHybridStore:
    """Qdrant vector store supporting dense + sparse BM25 hybrid retrieval with RRF."""

    def __init__(self, client: QdrantClient, collection_name: str, dense_dim: int = 384) -> None:
        self.client = client
        self.collection_name = collection_name
        self.dense_dim = dense_dim

    def ensure_collection(self, dense_dim: int | None = None) -> None:
        dim = dense_dim or self.dense_dim
        if self.client.collection_exists(self.collection_name):
            return
        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config={
                "dense": models.VectorParams(
                    size=dim,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                "sparse": models.SparseVectorParams(
                    modifier=models.Modifier.IDF,
                )
            },
        )

    def health_status(self) -> tuple[bool, int]:
        try:
            self.client.get_collections()
            if not self.client.collection_exists(self.collection_name):
                return True, 0
            count_result = self.client.count(collection_name=self.collection_name, exact=True)
            return True, int(count_result.count)
        except Exception as exc:
            logger.warning("Qdrant health_status failed (%s): %s", type(exc).__name__, exc)
            return False, 0

    def upsert_chunks(
        self,
        chunks: list[DocumentChunk],
        dense_vectors: list[list[float]] | None = None,
    ) -> int:
        if not chunks:
            return 0

        dim = len(dense_vectors[0]) if dense_vectors and dense_vectors[0] else self.dense_dim
        self.ensure_collection(dense_dim=dim)

        points: list[models.PointStruct] = []
        for idx, chunk in enumerate(chunks):
            searchable_text = self._searchable_text(chunk)
            vectors: dict[str, Any] = {
                "sparse": encode_sparse_vector(searchable_text),
            }
            if dense_vectors is not None and idx < len(dense_vectors):
                vectors["dense"] = dense_vectors[idx]
            else:
                vectors["dense"] = [0.0] * dim

            point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, chunk.chunk_id))
            payload = chunk.model_dump(mode="json")
            payload["file_type"] = Path(chunk.doc_name).suffix.lstrip(".").lower()
            points.append(
                models.PointStruct(
                    id=point_id,
                    vector=vectors,
                    payload=payload,
                )
            )

        self.client.upsert(collection_name=self.collection_name, points=points, wait=True)
        return len(points)

    def hybrid_search(
        self,
        query: str,
        query_dense_vector: list[float] | None = None,
        doc_ids: list[str] | None = None,
        element_types: list[str] | None = None,
        page_min: int | None = None,
        page_max: int | None = None,
        file_types: list[str] | None = None,
        top_k: int = 12,
        prefetch_limit: int = 24,
    ) -> list[SearchHit]:
        if not self.client.collection_exists(self.collection_name):
            return []

        q_filter = self._build_filter(
            doc_ids=doc_ids,
            element_types=element_types,
            page_min=page_min,
            page_max=page_max,
            file_types=file_types,
        )
        sparse_query = encode_sparse_vector(query)
        fetch_n = max(top_k, prefetch_limit)

        if query_dense_vector and any(abs(v) > 1e-12 for v in query_dense_vector):
            prefetch = [
                models.Prefetch(
                    query=query_dense_vector,
                    using="dense",
                    limit=fetch_n,
                    filter=q_filter,
                ),
                models.Prefetch(
                    query=sparse_query,
                    using="sparse",
                    limit=fetch_n,
                    filter=q_filter,
                ),
            ]
            response = self.client.query_points(
                collection_name=self.collection_name,
                prefetch=prefetch,
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=top_k,
                with_payload=True,
            )
            return [
                SearchHit(
                    chunk=DocumentChunk.model_validate(pt.payload),
                    score=float(pt.score),
                )
                for pt in response.points
                if pt.payload is not None
            ]

        return self.sparse_search(
            query=query,
            doc_ids=doc_ids,
            element_types=element_types,
            page_min=page_min,
            page_max=page_max,
            file_types=file_types,
            top_k=top_k,
        )

    def dense_search(
        self,
        query_dense_vector: list[float],
        doc_ids: list[str] | None = None,
        element_types: list[str] | None = None,
        page_min: int | None = None,
        page_max: int | None = None,
        file_types: list[str] | None = None,
        top_k: int = 10,
    ) -> list[SearchHit]:
        if not self.client.collection_exists(self.collection_name):
            return []
        q_filter = self._build_filter(
            doc_ids=doc_ids,
            element_types=element_types,
            page_min=page_min,
            page_max=page_max,
            file_types=file_types,
        )
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_dense_vector,
            using="dense",
            query_filter=q_filter,
            limit=top_k,
            with_payload=True,
        )
        return [
            SearchHit(
                chunk=DocumentChunk.model_validate(pt.payload),
                score=float(pt.score),
                dense_score=float(pt.score),
            )
            for pt in response.points
            if pt.payload is not None
        ]

    def sparse_search(
        self,
        query: str,
        doc_ids: list[str] | None = None,
        element_types: list[str] | None = None,
        page_min: int | None = None,
        page_max: int | None = None,
        file_types: list[str] | None = None,
        top_k: int = 10,
    ) -> list[SearchHit]:
        if not self.client.collection_exists(self.collection_name):
            return []
        q_filter = self._build_filter(
            doc_ids=doc_ids,
            element_types=element_types,
            page_min=page_min,
            page_max=page_max,
            file_types=file_types,
        )
        sparse_query = encode_sparse_vector(query)
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=sparse_query,
            using="sparse",
            query_filter=q_filter,
            limit=top_k,
            with_payload=True,
        )
        return [
            SearchHit(
                chunk=DocumentChunk.model_validate(pt.payload),
                score=float(pt.score),
                sparse_score=float(pt.score),
            )
            for pt in response.points
            if pt.payload is not None
        ]

    def delete_document(self, doc_id: str) -> None:
        if not self.client.collection_exists(self.collection_name):
            return
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="doc_id",
                            match=models.MatchValue(value=doc_id),
                        )
                    ]
                )
            ),
            wait=True,
        )

    @staticmethod
    def _searchable_text(chunk: DocumentChunk) -> str:
        parts = [chunk.section, chunk.content]
        if chunk.markdown_table:
            parts.append(chunk.markdown_table)
        if chunk.chart_summary:
            parts.append(chunk.chart_summary)
        return "\n".join(part for part in parts if part).strip()

    @staticmethod
    def _build_filter(
        doc_ids: list[str] | None = None,
        element_types: list[str] | None = None,
        page_min: int | None = None,
        page_max: int | None = None,
        file_types: list[str] | None = None,
    ) -> models.Filter | None:
        conditions: list[models.Condition] = []
        if doc_ids:
            conditions.append(
                models.FieldCondition(
                    key="doc_id",
                    match=models.MatchAny(any=doc_ids),
                )
            )
        if element_types:
            conditions.append(
                models.FieldCondition(
                    key="element_type",
                    match=models.MatchAny(any=element_types),
                )
            )
        if file_types:
            normalized = [ft.lstrip(".").lower() for ft in file_types if ft]
            if normalized:
                conditions.append(
                    models.FieldCondition(
                        key="file_type",
                        match=models.MatchAny(any=normalized),
                    )
                )
        if page_min is not None or page_max is not None:
            conditions.append(
                models.FieldCondition(
                    key="page_number",
                    range=models.Range(gte=page_min, lte=page_max),
                )
            )
        if not conditions:
            return None
        return models.Filter(must=conditions)


def get_vector_store(settings: Settings) -> QdrantHybridStore:
    client = _get_qdrant_client(settings)
    return QdrantHybridStore(
        client=client,
        collection_name=settings.qdrant_collection,
        dense_dim=settings.embedding_dim,
    )
