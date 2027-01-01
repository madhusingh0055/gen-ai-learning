"""Persistent local Qdrant vector store and reusable vector DB operations.

Key concepts for learning:
- Why vector databases exist:
  - Traditional SQL/JSON stores excel at exact matches (`id == 'D001'`), not
    finding semantically similar embeddings across thousands or millions of docs.
- Collection, Point, Point ID, Vector, Payload:
  - Collection: named table/namespace storing vectors of one fixed dimension.
  - Point: one stored record = (id, vector, payload).
  - Point ID: unique deterministic identifier (UUIDv5 here) so re-indexing the
    same document updates in place instead of creating duplicates.
  - Payload: JSON metadata (document_id, title, category, content) stored with
    each point and used for metadata filtering.
- Upsert vs. insert:
  - Upsert = insert if ID is new, overwrite if ID already exists (idempotent).
- Metadata filtering:
  - Combines vector similarity with exact structured conditions (`must`,
    `should`, `must_not`, `MatchValue`, `MatchAny`).
- Local mode vs. Qdrant server (HNSW limitation):
  - Local `QdrantClient(path=...)` persists data to disk without Docker or a
    cloud account, but performs exact brute-force scans rather than server-side
    HNSW graph indexing. Never claim HNSW speed benchmarks from local mode.

Note on lazy imports:
- `qdrant-client` imports `grpcio` (`cygrpc` native DLL) at package import
  time. Importing it lazily inside helpers ensures the rest of the FastAPI
  service (all 23 prior endpoints) stays healthy even on Windows machines
  where Application Control blocks `cygrpc`.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

from rag_service.embeddings import embed_text

RAG_DIR = Path(__file__).resolve().parent
QDRANT_DATA_DIR = RAG_DIR / "qdrant_data"
COLLECTION_NAME = "clouddesk_knowledge"

_client: Any = None
_client_path: Path | None = None


def _import_qdrant() -> tuple[Any, Any]:
    """Lazily import QdrantClient and models, raising a clear error if blocked."""
    try:
        from qdrant_client import QdrantClient, models
    except ImportError as exc:
        raise RuntimeError(
            "Unable to import qdrant-client (on Windows, Application Control may "
            f"be blocking grpcio/cygrpc): {exc}"
        ) from exc
    return QdrantClient, models


def doc_id_to_point_id(document_id: str) -> str:
    """Convert a document ID (e.g., 'D001') into a deterministic UUID string."""
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"clouddesk:{document_id.strip()}"))


def get_meta_path() -> Path:
    return QDRANT_DATA_DIR / ".collection_meta.json"


def load_collection_meta() -> dict[str, Any] | None:
    meta_path = get_meta_path()
    if not meta_path.exists():
        return None
    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def save_collection_meta(meta: dict[str, Any]) -> None:
    QDRANT_DATA_DIR.mkdir(parents=True, exist_ok=True)
    get_meta_path().write_text(json.dumps(meta, indent=2), encoding="utf-8")


def get_qdrant_client(path: Path | None = None) -> Any:
    """Initialize (or reuse) a persistent local QdrantClient."""
    global _client, _client_path
    QdrantClient, _ = _import_qdrant()
    target = (path or QDRANT_DATA_DIR).resolve()
    if _client is not None and _client_path == target:
        return _client
    if _client is not None:
        close_qdrant_client()
    target.mkdir(parents=True, exist_ok=True)
    _client = QdrantClient(path=str(target))
    _client_path = target
    return _client


def close_qdrant_client() -> None:
    """Close the local QdrantClient cleanly on application shutdown."""
    global _client, _client_path
    if _client is not None:
        try:
            _client.close()
        finally:
            _client = None
            _client_path = None


def example_hnsw_config() -> dict[str, int]:
    """Educational HNSW configuration (used by Qdrant server mode, not local scan).

    - m: max bi-directional edges per node in the graph (higher = better recall, more RAM).
    - ef_construct: neighbors inspected while building the index (higher = slower build, better recall).
    """
    return {"m": 16, "ef_construct": 100}


def create_collection(
    collection_name: str = COLLECTION_NAME,
    *,
    vector_size: int,
    distance: str = "Cosine",
    recreate: bool = False,
) -> bool:
    """Create a Qdrant collection with dynamic vector size. Returns True if created."""
    _, models = _import_qdrant()
    client = get_qdrant_client()
    exists = client.collection_exists(collection_name)
    if exists and not recreate:
        return False
    if exists and recreate:
        client.delete_collection(collection_name)

    dist = getattr(models.Distance, distance.upper(), models.Distance.COSINE)
    hnsw_cfg = example_hnsw_config()
    client.create_collection(
        collection_name=collection_name,
        vectors_config=models.VectorParams(size=vector_size, distance=dist),
        hnsw_config=models.HnswConfigDiff(**hnsw_cfg),
    )
    return True


def list_collections() -> list[str]:
    """Return names of all Qdrant collections."""
    client = get_qdrant_client()
    return [c.name for c in client.get_collections().collections]


def get_collection_info(collection_name: str = COLLECTION_NAME) -> dict[str, Any]:
    """Return collection configuration, vector dimension, metric, and point count."""
    client = get_qdrant_client()
    if not client.collection_exists(collection_name):
        return {
            "collection": collection_name,
            "exists": False,
            "points_count": 0,
            "vector_size": None,
            "distance": None,
            "embedding_model": None,
        }

    info = client.get_collection(collection_name)
    vectors_cfg = info.config.params.vectors
    vector_size = getattr(vectors_cfg, "size", None)
    distance = str(
        getattr(
            getattr(vectors_cfg, "distance", None),
            "value",
            getattr(vectors_cfg, "distance", None),
        )
    )
    meta = load_collection_meta() or {}

    return {
        "collection": collection_name,
        "exists": True,
        "points_count": count_points(collection_name),
        "vector_size": vector_size,
        "distance": distance,
        "embedding_model": meta.get("model"),
        "status": str(getattr(info.status, "value", info.status)),
    }


def upsert_point(
    document_id: str,
    vector: list[float],
    payload: dict[str, Any],
    collection_name: str = COLLECTION_NAME,
) -> str:
    """Upsert a single point using a deterministic point ID."""
    _, models = _import_qdrant()
    client = get_qdrant_client()
    point_id = doc_id_to_point_id(document_id)
    client.upsert(
        collection_name=collection_name,
        points=[
            models.PointStruct(
                id=point_id,
                vector=vector,
                payload={**payload, "document_id": document_id},
            )
        ],
    )
    return point_id


def batch_upsert_points(
    points: list[Any],
    collection_name: str = COLLECTION_NAME,
    *,
    batch_size: int = 32,
) -> int:
    """Batch upsert Qdrant points and return the count upserted."""
    client = get_qdrant_client()
    for start in range(0, len(points), batch_size):
        client.upsert(
            collection_name=collection_name,
            points=points[start : start + batch_size],
        )
    return len(points)


def get_point(
    document_id: str,
    collection_name: str = COLLECTION_NAME,
) -> dict[str, Any] | None:
    """Retrieve a single indexed document by document_id."""
    client = get_qdrant_client()
    if not client.collection_exists(collection_name):
        return None
    point_id = doc_id_to_point_id(document_id)
    records = client.retrieve(
        collection_name=collection_name,
        ids=[point_id],
        with_payload=True,
        with_vectors=False,
    )
    if not records:
        return None
    rec = records[0]
    payload = rec.payload or {}
    return {
        "point_id": str(rec.id),
        "document_id": payload.get("document_id", document_id),
        "title": payload.get("title"),
        "category": payload.get("category"),
        "content": payload.get("content"),
        "payload": payload,
    }


def update_document(
    document_id: str,
    *,
    title: str,
    category: str,
    content: str,
    vector: list[float],
    collection_name: str = COLLECTION_NAME,
) -> str:
    """Update both a document's embedding and payload via idempotent upsert."""
    return upsert_point(
        document_id=document_id,
        vector=vector,
        payload={
            "document_id": document_id,
            "title": title,
            "category": category,
            "content": content,
        },
        collection_name=collection_name,
    )


def update_metadata(
    document_id: str,
    metadata: dict[str, Any],
    collection_name: str = COLLECTION_NAME,
) -> None:
    """Update payload metadata fields on an existing point without re-embedding."""
    client = get_qdrant_client()
    point_id = doc_id_to_point_id(document_id)
    client.set_payload(
        collection_name=collection_name,
        payload=metadata,
        points=[point_id],
    )


def delete_point(
    document_id: str,
    collection_name: str = COLLECTION_NAME,
) -> bool:
    """Delete an indexed document by document_id. Returns True if it existed."""
    existing = get_point(document_id, collection_name=collection_name)
    if existing is None:
        return False
    client = get_qdrant_client()
    point_id = doc_id_to_point_id(document_id)
    client.delete(collection_name=collection_name, points_selector=[point_id])
    return True


def count_points(collection_name: str = COLLECTION_NAME) -> int:
    """Return total number of stored points in a collection."""
    client = get_qdrant_client()
    if not client.collection_exists(collection_name):
        return 0
    return int(client.count(collection_name=collection_name, exact=True).count)


def build_filter_spec(
    *,
    category: str | None = None,
    categories: list[str] | None = None,
    document_id: str | None = None,
    exclude_categories: list[str] | None = None,
) -> dict[str, Any] | None:
    """Return a plain dict describing must/should/must_not filter conditions."""
    spec: dict[str, Any] = {}
    must: list[dict[str, Any]] = []
    should: list[dict[str, Any]] = []
    must_not: list[dict[str, Any]] = []

    if category:
        must.append({"key": "category", "match": {"value": category}})
    if document_id:
        must.append({"key": "document_id", "match": {"value": document_id}})
    if categories:
        should.append({"key": "category", "match": {"any": categories}})
    if exclude_categories:
        must_not.append({"key": "category", "match": {"any": exclude_categories}})

    if must:
        spec["must"] = must
    if should:
        spec["should"] = should
    if must_not:
        spec["must_not"] = must_not
    return spec or None


def build_filter(
    *,
    category: str | None = None,
    categories: list[str] | None = None,
    document_id: str | None = None,
    exclude_categories: list[str] | None = None,
) -> Any:
    """Build a Qdrant Filter demonstrating MatchValue, MatchAny, must, should, must_not."""
    _, models = _import_qdrant()
    must: list[Any] = []
    should: list[Any] = []
    must_not: list[Any] = []

    if category:
        must.append(
            models.FieldCondition(key="category", match=models.MatchValue(value=category))
        )
    if document_id:
        must.append(
            models.FieldCondition(
                key="document_id", match=models.MatchValue(value=document_id)
            )
        )
    if categories:
        should.append(
            models.FieldCondition(key="category", match=models.MatchAny(any=categories))
        )
    if exclude_categories:
        must_not.append(
            models.FieldCondition(
                key="category", match=models.MatchAny(any=exclude_categories)
            )
        )

    if not must and not should and not must_not:
        return None

    return models.Filter(
        must=must or None,
        should=should or None,
        must_not=must_not or None,
    )


def search_vectors(
    query_vector: list[float],
    *,
    top_k: int = 5,
    category: str | None = None,
    categories: list[str] | None = None,
    document_id: str | None = None,
    exclude_categories: list[str] | None = None,
    collection_name: str = COLLECTION_NAME,
) -> list[dict[str, Any]]:
    """Query Qdrant using the modern `query_points()` API."""
    client = get_qdrant_client()
    if not client.collection_exists(collection_name):
        raise RuntimeError(
            f"Collection '{collection_name}' does not exist yet. Call POST /vector/index first."
        )

    query_filter = build_filter(
        category=category,
        categories=categories,
        document_id=document_id,
        exclude_categories=exclude_categories,
    )
    response = client.query_points(
        collection_name=collection_name,
        query=query_vector,
        query_filter=query_filter,
        limit=top_k,
        with_payload=True,
    )

    results: list[dict[str, Any]] = []
    for rank, point in enumerate(response.points, start=1):
        payload = point.payload or {}
        results.append(
            {
                "document_id": payload.get("document_id", ""),
                "title": payload.get("title", ""),
                "category": payload.get("category", ""),
                "content": payload.get("content", ""),
                "score": round(float(point.score), 6),
                "rank": rank,
            }
        )
    return results


def search(
    query: str,
    top_k: int = 5,
    category: str | None = None,
    *,
    categories: list[str] | None = None,
    document_id: str | None = None,
    exclude_categories: list[str] | None = None,
    collection_name: str = COLLECTION_NAME,
) -> list[dict[str, Any]]:
    """Embed a query via NVIDIA NIM and retrieve matching docs from Qdrant."""
    clean_query = query.strip()
    if not clean_query:
        raise ValueError("Search query cannot be empty.")
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    query_vector = embed_text(clean_query, input_type="query")
    return search_vectors(
        query_vector,
        top_k=top_k,
        category=category,
        categories=categories,
        document_id=document_id,
        exclude_categories=exclude_categories,
        collection_name=collection_name,
    )
