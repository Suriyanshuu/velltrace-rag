import io
import logging
import os
import re
import uuid
from pathlib import Path

from fastembed import SparseTextEmbedding, TextEmbedding
from pypdf import PdfReader
from qdrant_client import QdrantClient, models

logger = logging.getLogger(__name__)

DENSE_MODEL_NAME = "BAAI/bge-small-en-v1.5"
DENSE_DIM = 384
SPARSE_MODEL_NAME = "Qdrant/bm25"
ALLOWED_EXTENSIONS = {".pdf", ".md", ".txt"}
UPSERT_BATCH_SIZE = 64


def get_collection_name() -> str:
    return os.environ.get("QDRANT_COLLECTION", "internal_docs")


def ensure_collection(
    client: QdrantClient, collection_name: str | None = None
) -> None:
    name = collection_name or get_collection_name()
    if client.collection_exists(name):
        return

    logger.info("Creating Qdrant collection '%s'", name)
    client.create_collection(
        collection_name=name,
        vectors_config={
            "dense": models.VectorParams(
                size=DENSE_DIM,
                distance=models.Distance.COSINE,
            )
        },
        sparse_vectors_config={
            "bm25": models.SparseVectorParams(
                modifier=models.Modifier.IDF,
            )
        },
    )
    try:
        client.create_payload_index(
            collection_name=name,
            field_name="source",
            field_schema=models.PayloadSchemaType.KEYWORD,
        )
    except Exception:
        # In-memory Qdrant does not require payload indexes.
        logger.debug("Skipping payload index creation for '%s'", name)


def load_document(filename: str, content: bytes) -> list[tuple[str, int | None]]:
    """Return a list of (text, page) tuples. PDFs keep 1-based page numbers; MD/TXT use None."""
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file extension '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}"
        )

    if ext == ".pdf":
        reader = PdfReader(io.BytesIO(content))
        pages: list[tuple[str, int | None]] = []
        for idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append((text, idx))
        return pages

    text = content.decode("utf-8", errors="replace").strip()
    return [(text, None)] if text else []


def _split_long_paragraph(paragraph: str, chunk_size: int) -> list[str]:
    """Break a single oversized paragraph into segments <= chunk_size."""
    if len(paragraph) <= chunk_size:
        return [paragraph]

    # Try splitting on single newlines first, then sentences, then whitespace.
    pieces: list[str] = []
    lines = [ln.strip() for ln in paragraph.splitlines() if ln.strip()]
    if len(lines) > 1:
        units = lines
    else:
        units = [s.strip() for s in re.split(r"(?<=[.!?])\s+", paragraph) if s.strip()]

    buf = ""
    for unit in units:
        if len(unit) > chunk_size:
            if buf:
                pieces.append(buf)
                buf = ""
            # Hard split on word boundaries
            words = unit.split()
            word_buf = ""
            for w in words:
                if len(w) > chunk_size:
                    if word_buf:
                        pieces.append(word_buf)
                        word_buf = ""
                    for i in range(0, len(w), chunk_size):
                        pieces.append(w[i : i + chunk_size])
                elif not word_buf:
                    word_buf = w
                elif len(word_buf) + 1 + len(w) <= chunk_size:
                    word_buf = f"{word_buf} {w}"
                else:
                    pieces.append(word_buf)
                    word_buf = w
            if word_buf:
                pieces.append(word_buf)
            continue

        if not buf:
            buf = unit
        elif len(buf) + 1 + len(unit) <= chunk_size:
            buf = f"{buf} {unit}"
        else:
            pieces.append(buf)
            buf = unit

    if buf:
        pieces.append(buf)
    return pieces


def _tail_overlap(text: str, overlap: int) -> str:
    """Take up to `overlap` trailing characters snapped to a word boundary."""
    if overlap <= 0 or not text:
        return ""
    if len(text) <= overlap:
        return text
    tail = text[-overlap:]
    space_idx = tail.find(" ")
    if space_idx != -1 and space_idx < len(tail) - 1:
        tail = tail[space_idx + 1 :]
    return tail.strip()


def chunk_text(
    text: str, chunk_size: int = 1000, overlap: int = 150
) -> list[str]:
    """Split on blank lines and pack paragraphs into ~chunk_size chunks with ~overlap chars."""
    raw_paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
    if not raw_paragraphs:
        return []

    units: list[str] = []
    for para in raw_paragraphs:
        units.extend(_split_long_paragraph(para, chunk_size))

    chunks: list[str] = []
    i = 0
    prefix = ""

    while i < len(units):
        current = f"{prefix}\n\n{units[i]}" if prefix else units[i]
        i += 1

        while i < len(units) and len(current) + 2 + len(units[i]) <= chunk_size:
            current = f"{current}\n\n{units[i]}"
            i += 1

        chunks.append(current)
        if i < len(units):
            prefix = _tail_overlap(current, overlap)

    return chunks


def make_point_id(source: str, chunk_index: int) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source}:{chunk_index}"))


def ingest_file(
    filename: str,
    content: bytes,
    client: QdrantClient,
    dense_model: TextEmbedding,
    sparse_model: SparseTextEmbedding,
    collection_name: str | None = None,
) -> int:
    """Load, chunk, embed (dense + BM25), and replace all points for `filename`."""
    source = Path(filename).name
    col = collection_name or get_collection_name()
    chunk_size = int(os.environ.get("CHUNK_SIZE", "1000"))
    chunk_overlap = int(os.environ.get("CHUNK_OVERLAP", "150"))

    sections = load_document(source, content)

    records: list[dict] = []
    chunk_index = 0
    for section_text, page in sections:
        for chunk in chunk_text(section_text, chunk_size=chunk_size, overlap=chunk_overlap):
            records.append(
                {
                    "text": chunk,
                    "source": source,
                    "page": page,
                    "chunk_index": chunk_index,
                }
            )
            chunk_index += 1

    # Always delete previous points for this source so shorter re-ingested files leave no stale chunks.
    client.delete(
        collection_name=col,
        points_selector=models.FilterSelector(
            filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="source",
                        match=models.MatchValue(value=source),
                    )
                ]
            )
        ),
    )

    if not records:
        logger.info("Ingested '%s': 0 chunks (empty document)", source)
        return 0

    texts = [r["text"] for r in records]
    dense_vectors = list(dense_model.passage_embed(texts))
    sparse_vectors = list(sparse_model.embed(texts))

    points = [
        models.PointStruct(
            id=make_point_id(source, rec["chunk_index"]),
            vector={
                "dense": dense_vec.tolist(),
                "bm25": models.SparseVector(
                    indices=sparse_vec.indices.tolist(),
                    values=sparse_vec.values.tolist(),
                ),
            },
            payload=rec,
        )
        for rec, dense_vec, sparse_vec in zip(records, dense_vectors, sparse_vectors)
    ]

    for start in range(0, len(points), UPSERT_BATCH_SIZE):
        client.upsert(
            collection_name=col,
            points=points[start : start + UPSERT_BATCH_SIZE],
        )

    logger.info("Ingested '%s': %d chunks", source, len(points))
    return len(points)
