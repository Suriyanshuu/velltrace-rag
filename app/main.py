import hashlib
import hmac
import logging
import os
import secrets
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastembed import SparseTextEmbedding, TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from fastapi import Cookie, Depends, FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient, models

from app.answer import LLMServiceError, REFUSAL_MESSAGE, generate_answer
from app.ingest import (
    ALLOWED_EXTENSIONS,
    DENSE_MODEL_NAME,
    SPARSE_MODEL_NAME,
    ensure_collection,
    get_collection_name,
    ingest_file,
)
from app.search import RERANKER_MODEL_NAME, get_min_score, retrieve

WEB_DIR = Path(__file__).resolve().parent.parent / "web"
UI_COOKIE_NAME = "velltrace_ui"

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    qdrant_url = os.environ.get("QDRANT_URL", "http://localhost:6333")
    logger.info("Connecting to Qdrant at %s", qdrant_url)
    qdrant_client = QdrantClient(url=qdrant_url)

    for attempt in range(1, 11):
        try:
            ensure_collection(qdrant_client)
            break
        except Exception as exc:
            if attempt == 10:
                raise
            logger.warning(
                "Qdrant not ready yet (attempt %d/10): %s", attempt, exc
            )
            time.sleep(1.5)

    logger.info("Loading fastembed models once at startup...")
    app.state.qdrant = qdrant_client
    app.state.dense_model = TextEmbedding(model_name=DENSE_MODEL_NAME)
    app.state.sparse_model = SparseTextEmbedding(model_name=SPARSE_MODEL_NAME)
    app.state.reranker = TextCrossEncoder(model_name=RERANKER_MODEL_NAME)
    logger.info("All models loaded and ready.")

    try:
        yield
    finally:
        qdrant_client.close()


app = FastAPI(title="Internal Docs Hybrid RAG", lifespan=lifespan)


def _ui_session_token(api_key: str) -> str:
    return hmac.new(api_key.encode("utf-8"), b"velltrace-ui-session", hashlib.sha256).hexdigest()


def _ui_open_access() -> bool:
    return os.environ.get("UI_OPEN_ACCESS", "true").lower() in {"1", "true", "yes"}


def verify_api_key(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    ui_cookie: str | None = Cookie(default=None, alias=UI_COOKIE_NAME),
) -> None:
    expected = os.environ.get("API_KEY", "")
    if not expected:
        raise HTTPException(status_code=500, detail="Server API_KEY is not configured")
    if x_api_key and secrets.compare_digest(x_api_key, expected):
        return
    if _ui_open_access() and ui_cookie and secrets.compare_digest(ui_cookie, _ui_session_token(expected)):
        return
    raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)


class Citation(BaseModel):
    id: int
    source: str
    page: int | None = None
    quote: str


class QueryResponse(BaseModel):
    answer: str
    citations: list[Citation]
    verified: bool


@app.get("/health")
async def health(request: Request) -> dict:
    try:
        await run_in_threadpool(request.app.state.qdrant.get_collections)
    except Exception as exc:
        logger.error("Qdrant health check failed: %s", exc)
        raise HTTPException(status_code=503, detail="Qdrant is unreachable") from exc
    return {"status": "ok", "qdrant": "ok"}


@app.post("/ingest", dependencies=[Depends(verify_api_key)])
async def ingest_endpoint(
    request: Request,
    files: list[UploadFile] = File(...),
) -> dict:
    if not files:
        raise HTTPException(status_code=400, detail="No files provided")

    max_mb = float(os.environ.get("MAX_UPLOAD_MB", "20"))
    max_bytes = int(max_mb * 1024 * 1024)

    results: list[dict] = []
    total_chunks = 0

    for upload in files:
        filename = Path(upload.filename or "").name
        if not filename:
            raise HTTPException(status_code=400, detail="Uploaded file is missing a filename")

        ext = Path(filename).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type '{ext}' for '{filename}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}",
            )

        content = await upload.read(max_bytes + 1)
        if len(content) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"File '{filename}' exceeds max upload size of {max_mb:g} MB",
            )

        try:
            chunk_count = await run_in_threadpool(
                ingest_file,
                filename,
                content,
                request.app.state.qdrant,
                request.app.state.dense_model,
                request.app.state.sparse_model,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Failed to ingest '%s'", filename)
            raise HTTPException(
                status_code=400,
                detail=f"Failed to parse or ingest '{filename}': {exc}",
            ) from exc

        results.append({"source": filename, "chunks": chunk_count})
        total_chunks += chunk_count

    return {"ingested": results, "total_chunks": total_chunks}


@app.post("/query", response_model=QueryResponse, dependencies=[Depends(verify_api_key)])
async def query_endpoint(request: Request, body: QueryRequest) -> QueryResponse:
    question = body.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question must not be empty")

    chunks = await run_in_threadpool(
        retrieve,
        question,
        request.app.state.qdrant,
        request.app.state.dense_model,
        request.app.state.sparse_model,
        request.app.state.reranker,
        body.top_k,
    )

    min_score = get_min_score()
    if not chunks or chunks[0]["score"] < min_score:
        best = chunks[0]["score"] if chunks else None
        logger.info(
            "Skipping LLM call: best rerank score=%s < MIN_SCORE=%.4f",
            f"{best:.4f}" if best is not None else "None",
            min_score,
        )
        return QueryResponse(
            answer=REFUSAL_MESSAGE,
            citations=[],
            verified=False,
        )

    try:
        result = await run_in_threadpool(generate_answer, question, chunks)
    except LLMServiceError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return QueryResponse(**result)


def _list_documents(client: QdrantClient) -> dict:
    col = get_collection_name()
    counts: dict[str, int] = {}
    pages: dict[str, set[int]] = {}
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=col,
            limit=256,
            offset=offset,
            with_payload=["source", "page"],
            with_vectors=False,
        )
        for p in points:
            if not p.payload or not p.payload.get("source"):
                continue
            src = str(p.payload["source"])
            counts[src] = counts.get(src, 0) + 1
            pg = p.payload.get("page")
            if isinstance(pg, int):
                pages.setdefault(src, set()).add(pg)
        if offset is None:
            break

    docs = [
        {
            "source": src,
            "chunks": counts[src],
            "pages": len(pages[src]) if src in pages else None,
        }
        for src in sorted(counts)
    ]
    return {"documents": docs, "total_chunks": sum(counts.values())}


@app.get("/documents", dependencies=[Depends(verify_api_key)])
async def list_documents_endpoint(request: Request) -> dict:
    return await run_in_threadpool(_list_documents, request.app.state.qdrant)


@app.delete("/documents/{source}", dependencies=[Depends(verify_api_key)])
async def delete_document_endpoint(request: Request, source: str) -> dict:
    clean_source = Path(source).name
    if not clean_source:
        raise HTTPException(status_code=400, detail="Invalid document source")

    col = get_collection_name()
    await run_in_threadpool(
        request.app.state.qdrant.delete,
        collection_name=col,
        points_selector=models.FilterSelector(
            filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="source",
                        match=models.MatchValue(value=clean_source),
                    )
                ]
            )
        ),
    )
    return {"deleted": clean_source}


@app.get("/", include_in_schema=False)
async def index_page() -> FileResponse:
    index_file = WEB_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Frontend not built")
    response = FileResponse(index_file, media_type="text/html")
    expected = os.environ.get("API_KEY", "")
    if expected and _ui_open_access():
        response.set_cookie(
            key=UI_COOKIE_NAME,
            value=_ui_session_token(expected),
            httponly=True,
            samesite="strict",
        )
    response.set_cookie(
        key="velltrace_api",
        value="1",
        httponly=False,
        samesite="strict",
    )
    return response


@app.get("/app.js", include_in_schema=False)
async def app_js() -> FileResponse:
    return FileResponse(WEB_DIR / "app.js", media_type="application/javascript")


@app.get("/favicon.svg", include_in_schema=False)
async def favicon_svg() -> FileResponse:
    return FileResponse(WEB_DIR / "favicon.svg", media_type="image/svg+xml")


@app.get("/share.jpg", include_in_schema=False)
async def share_jpg() -> FileResponse:
    share_file = WEB_DIR / "share.jpg"
    if not share_file.exists():
        raise HTTPException(status_code=404, detail="Not found")
    return FileResponse(share_file, media_type="image/jpeg")


if (WEB_DIR / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=WEB_DIR / "assets"), name="assets")

