import difflib
import json
import logging
import os
import re

from openai import OpenAI, OpenAIError, RateLimitError

logger = logging.getLogger(__name__)

REFUSAL_MESSAGE = "No relevant information found in the documents."
FUZZY_THRESHOLD = 0.9
DEFAULT_GROQ_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"

_QUOTE_TRANSLATION = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201b": "'",
        "`": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u201f": '"',
        "\u00ab": '"',
        "\u00bb": '"',
    }
)

SYSTEM_PROMPT = """You answer questions using ONLY the numbered context chunks provided by the user.
Do not use outside knowledge, do not guess, and do not extrapolate beyond the chunks.

You MUST respond with a valid JSON object matching one of these two shapes:
1. When the chunks answer the question:
{
  "answer": "Your concise answer with inline citations like [1] and [2].",
  "citations": [
    {"id": 1, "quote": "<exact sentence copied verbatim from chunk 1>"}
  ]
}
2. When the chunks do not contain the answer:
{
  "answer": "I don't know",
  "citations": []
}

Rules:
- Every citation id must match a chunk number [1]..[N] from the context.
- Every citation quote must be copied verbatim from that chunk.
- Only include claims supported by at least one citation."""


class LLMServiceError(RuntimeError):
    """Raised when the upstream Groq LLM API fails or rate-limits."""


def normalize_text(text: str) -> str:
    """Normalize case, fancy quotes, and whitespace for deterministic quote verification."""
    text = text.translate(_QUOTE_TRANSLATION).lower()
    return re.sub(r"\s+", " ", text).strip()


def quote_matches_chunk(
    quote: str, chunk_text: str, threshold: float = FUZZY_THRESHOLD
) -> bool:
    """Check whether `quote` appears verbatim in `chunk_text` (normalized), with >=0.9 fuzzy fallback."""
    norm_quote = normalize_text(quote)
    norm_chunk = normalize_text(chunk_text)
    if not norm_quote or not norm_chunk:
        return False

    if norm_quote in norm_chunk:
        return True

    # Direct comparison covers short chunks.
    if difflib.SequenceMatcher(None, norm_quote, norm_chunk).ratio() >= threshold:
        return True

    q_len = len(norm_quote)
    # Necessary length-ratio condition for SequenceMatcher.ratio() >= threshold:
    # 2*min/(min+max) >= t  <=>  min/max >= t / (2 - t)
    min_len_ratio = threshold / (2.0 - threshold)

    # Check sentence spans first (handles minor paraphrases of whole sentences).
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", norm_chunk) if s]
    for idx in range(len(sentences)):
        span = ""
        for end in range(idx, min(idx + 3, len(sentences))):
            span = sentences[end] if not span else f"{span} {sentences[end]}"
            shorter, longer = (q_len, len(span)) if q_len <= len(span) else (len(span), q_len)
            if longer == 0 or (shorter / longer) < min_len_ratio:
                continue
            matcher = difflib.SequenceMatcher(None, norm_quote, span)
            if matcher.quick_ratio() >= threshold and matcher.ratio() >= threshold:
                return True

    # Sliding word-window check handles partial sentences or unpunctuated PDF text.
    word_spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", norm_chunk)]
    if not word_spans:
        return False

    q_word_count = len(norm_quote.split())
    min_w = max(1, q_word_count - 3)
    max_w = q_word_count + 3

    for start_idx in range(len(word_spans)):
        start_char = word_spans[start_idx][0]
        max_end_idx = min(len(word_spans), start_idx + max_w)
        for end_idx in range(start_idx + min_w, max_end_idx + 1):
            end_char = word_spans[end_idx - 1][1]
            candidate = norm_chunk[start_char:end_char]
            c_len = len(candidate)
            shorter, longer = (q_len, c_len) if q_len <= c_len else (c_len, q_len)
            if (shorter / longer) < min_len_ratio:
                continue
            matcher = difflib.SequenceMatcher(None, norm_quote, candidate)
            if matcher.quick_ratio() >= threshold and matcher.ratio() >= threshold:
                return True

    return False


def strip_unverified_markers(answer: str, verified_ids: set[int]) -> str:
    """Remove any [n] citation marker from `answer` that has no verified citation."""

    def _replace(match: re.Match[str]) -> str:
        cid = int(match.group(1))
        return f"[{cid}]" if cid in verified_ids else ""

    cleaned = re.sub(r"\[\s*(\d+)\s*\]", _replace, answer)
    cleaned = re.sub(r"[ \t]+([.,;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = "\n".join(line.strip() for line in cleaned.splitlines())
    return cleaned.strip()


def verify_response(
    raw_answer: str,
    raw_citations: list[dict],
    chunks: list[dict],
) -> dict:
    """Deterministically verify citations against chunks; refuse if zero citations survive."""
    verified_citations: list[dict] = []
    seen: set[tuple[int, str]] = set()

    if isinstance(raw_citations, list):
        for item in raw_citations:
            if not isinstance(item, dict):
                continue
            cid = item.get("id")
            quote = item.get("quote")
            if isinstance(cid, bool) or not isinstance(cid, int):
                continue
            if cid < 1 or cid > len(chunks):
                continue
            if not isinstance(quote, str) or not quote.strip():
                continue

            chunk = chunks[cid - 1]
            if not quote_matches_chunk(quote, chunk["text"]):
                logger.info("Dropped unverified citation for chunk [%d]", cid)
                continue

            dedup_key = (cid, normalize_text(quote))
            if dedup_key in seen:
                continue
            seen.add(dedup_key)

            verified_citations.append(
                {
                    "id": cid,
                    "source": chunk["source"],
                    "page": chunk.get("page"),
                    "quote": quote.strip(),
                }
            )

    if not verified_citations:
        return {
            "answer": REFUSAL_MESSAGE,
            "citations": [],
            "verified": False,
        }

    verified_ids = {c["id"] for c in verified_citations}
    cleaned_answer = strip_unverified_markers(
        raw_answer if isinstance(raw_answer, str) else "", verified_ids
    )
    if not cleaned_answer:
        return {
            "answer": REFUSAL_MESSAGE,
            "citations": [],
            "verified": False,
        }

    return {
        "answer": cleaned_answer,
        "citations": verified_citations,
        "verified": True,
    }


def build_messages(question: str, chunks: list[dict]) -> list[dict]:
    parts: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        source = chunk.get("source", "unknown")
        page = chunk.get("page")
        header = f"[{idx}] source={source}" + (f", page={page}" if page is not None else "")
        parts.append(f"{header}\n{chunk['text']}")

    context = "\n\n".join(parts)
    user_prompt = f"Context chunks:\n\n{context}\n\nQuestion: {question}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def generate_answer(
    question: str,
    chunks: list[dict],
    client: OpenAI | None = None,
) -> dict:
    """Prompt Groq in JSON mode and verify every citation against the retrieved chunks."""
    if not chunks:
        return {
            "answer": REFUSAL_MESSAGE,
            "citations": [],
            "verified": False,
        }

    if client is None:
        api_key = os.environ.get("GROQ_API_KEY", "").strip()
        if not api_key:
            raise LLMServiceError("GROQ_API_KEY is not configured")
        client = OpenAI(
            api_key=api_key,
            base_url=os.environ.get("GROQ_BASE_URL", DEFAULT_GROQ_BASE_URL),
            max_retries=0,
        )

    model = os.environ.get("GROQ_MODEL", DEFAULT_GROQ_MODEL)
    messages = build_messages(question, chunks)

    logger.info("Calling Groq LLM model='%s' with %d chunks", model, len(chunks))
    try:
        completion = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0,
            response_format={"type": "json_object"},
        )
    except RateLimitError as exc:
        logger.warning("Groq rate limit hit: %s", exc)
        raise LLMServiceError("Upstream LLM rate limit exceeded (429)") from exc
    except OpenAIError as exc:
        logger.error("Groq API error: %s", exc)
        raise LLMServiceError(f"Upstream LLM error: {exc}") from exc

    raw_content = (completion.choices[0].message.content or "").strip()
    try:
        parsed = json.loads(raw_content)
    except json.JSONDecodeError:
        logger.warning("Failed to parse JSON from LLM output")
        return {
            "answer": REFUSAL_MESSAGE,
            "citations": [],
            "verified": False,
        }

    if not isinstance(parsed, dict):
        return {
            "answer": REFUSAL_MESSAGE,
            "citations": [],
            "verified": False,
        }

    return verify_response(
        raw_answer=parsed.get("answer", ""),
        raw_citations=parsed.get("citations", []),
        chunks=chunks,
    )
