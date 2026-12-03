import logging
import os

from fastembed import SparseTextEmbedding, TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from qdrant_client import QdrantClient, models

from app.ingest import get_collection_name

logger = logging.getLogger(__name__)

RERANKER_MODEL_NAME = "Xenova/ms-marco-MiniLM-L-6-v2"
PREFETCH_LIMIT = 30
FUSION_LIMIT = 30


def get_min_score() -> float:
    return float(os.environ.get("MIN_SCORE", "0.0"))


def retrieve(
    query: str,
    client: QdrantClient,
    dense_model: TextEmbedding,
    sparse_model: SparseTextEmbedding,
    reranker: TextCrossEncoder,
    top_k: int = 5,
    collection_name: str | None = None,
) -> list[dict]:
    """Run hybrid dense+BM25 RRF search in Qdrant, then cross-encoder rerank to top_k."""
    col = collection_name or get_collection_name()

    dense_query = next(dense_model.query_embed(query)).tolist()
    sparse_raw = next(sparse_model.query_embed(query))
    sparse_indices = sparse_raw.indices.tolist()
    sparse_values = sparse_raw.values.tolist()

    prefetches = [
        models.Prefetch(
            query=dense_query,
            using="dense",
            limit=PREFETCH_LIMIT,
        )
    ]
    if sparse_indices:
        prefetches.append(
            models.Prefetch(
                query=models.SparseVector(
                    indices=sparse_indices,
                    values=sparse_values,
                ),
                using="bm25",
                limit=PREFETCH_LIMIT,
            )
        )

    response = client.query_points(
        collection_name=col,
        prefetch=prefetches,
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=FUSION_LIMIT,
        with_payload=True,
    )

    points = [p for p in response.points if p.payload and p.payload.get("text")]
    if not points:
        logger.info("Hybrid search returned 0 candidates")
        return []

    candidate_texts = [p.payload["text"] for p in points]
    scores = [float(s) for s in reranker.rerank(query, candidate_texts)]

    ranked = sorted(zip(points, scores), key=lambda pair: pair[1], reverse=True)
    results = [
        {
            "text": point.payload["text"],
            "source": point.payload["source"],
            "page": point.payload.get("page"),
            "chunk_index": point.payload.get("chunk_index"),
            "score": score,
        }
        for point, score in ranked[:top_k]
    ]

    logger.info(
        "Retrieved %d candidates, top rerank score=%.4f (returning top %d)",
        len(points),
        results[0]["score"],
        len(results),
    )
    return results
