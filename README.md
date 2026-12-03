# Velltrace — Hybrid-Search RAG with Deterministic Citation Verification

A self-hosted RAG service over internal documents (PDF, Markdown, TXT) built with **FastAPI**, **Qdrant**, **FastEmbed** (CPU ONNX), and any **OpenAI-compatible LLM API** (Groq, Google AI Studio, Cerebras, Ollama).

Every answer must be grounded in retrieved passages, and every citation quote is deterministically verified against its source chunk before being returned.

## Architecture

1. **Ingest (`POST /ingest`)**: Reads PDFs page-by-page (`source`, 1-based `page`) and MD/TXT whole, packs paragraphs into ~1,000-character chunks with ~150-character overlap, embeds dense (`BAAI/bge-small-en-v1.5`) + sparse BM25 (`Qdrant/bm25` with `Modifier.IDF`), deletes prior points for the same `source`, and upserts deterministic `uuid5(source:chunk_index)` IDs.
2. **Retrieve (`POST /query`)**: Runs Qdrant server-side hybrid search (dense top-30 + BM25 top-30 fused via RRF), then reranks with `Xenova/ms-marco-MiniLM-L-6-v2` to select top-k chunks. If the top score sits below `MIN_SCORE`, the LLM is skipped and a refusal is returned immediately.
3. **Verify (`app/answer.py`)**: Prompts the LLM in JSON mode (`temperature=0`), normalizes case/whitespace/quotes, checks each cited quote as a substring of its chunk (with a `0.9` `difflib.SequenceMatcher` fallback), drops fabricated citations, strips orphaned `[n]` markers, and refuses (`verified: false`) if zero citations survive.
4. **Web UI (`GET /`)**: Interactive workspace to upload/remove files and run grounded queries directly in the browser.

## Quick Start

```bash
cp .env.example .env
# Edit .env and set GROQ_API_KEY (or another OpenAI-compatible key) and API_KEY

docker compose up -d --build
```

- Web App: `http://localhost:8001/`
- Swagger UI: `http://localhost:8001/docs`
- Health Check: `http://localhost:8001/health`
- Qdrant Dashboard: `http://localhost:6333/dashboard`

## API Usage

```bash
# Ingest documents
curl -X POST http://localhost:8001/ingest \
  -H "X-API-Key: your-api-key" \
  -F "files=@handbook.pdf" \
  -F "files=@runbook.md"

# Query documents
curl -X POST http://localhost:8001/query \
  -H "X-API-Key: your-api-key" \
  -H "Content-Type: application/json" \
  -d '{"question": "How many PTO days do full-time employees get?"}'
```

## Tests

```bash
pytest -v tests/test_verify.py
```
