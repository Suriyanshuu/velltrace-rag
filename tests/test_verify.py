from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest
from openai import APIStatusError, RateLimitError

from app.answer import (
    LLMServiceError,
    REFUSAL_MESSAGE,
    generate_answer,
    normalize_text,
    quote_matches_chunk,
    strip_unverified_markers,
    verify_response,
)

SAMPLE_CHUNKS = [
    {
        "text": (
            "All full-time employees receive 20 days of paid time off per calendar year. "
            "Up to 5 unused PTO days may roll over into the next year if approved by a manager."
        ),
        "source": "handbook.pdf",
        "page": 4,
        "chunk_index": 2,
    },
    {
        "text": (
            "Production deployments require two code reviews and a passing CI pipeline. "
            "Emergency hotfixes may use the “break-glass” procedure documented under incident code INC-9042."
        ),
        "source": "engineering.md",
        "page": None,
        "chunk_index": 0,
    },
]


def test_real_quote_passes():
    result = verify_response(
        raw_answer="Full-time employees get 20 days of PTO each year [1].",
        raw_citations=[
            {
                "id": 1,
                "quote": "All full-time employees receive 20 days of paid time off per calendar year.",
            }
        ],
        chunks=SAMPLE_CHUNKS,
    )

    assert result["verified"] is True
    assert result["answer"] == "Full-time employees get 20 days of PTO each year [1]."
    assert len(result["citations"]) == 1
    assert result["citations"][0] == {
        "id": 1,
        "source": "handbook.pdf",
        "page": 4,
        "quote": "All full-time employees receive 20 days of paid time off per calendar year.",
    }


def test_normalization_case_whitespace_and_curly_quotes():
    quote = 'emergency   hotfixes may use the "break-glass" procedure documented under incident code INC-9042.'
    assert quote_matches_chunk(quote, SAMPLE_CHUNKS[1]["text"]) is True
    assert normalize_text("  “Hello”\n\t‘World’ ") == '"hello" \'world\''


def test_small_paraphrase_passes_fuzzy_fallback():
    # Minor omission ("the") keeps SequenceMatcher ratio well above 0.9.
    paraphrased = "Up to 5 unused PTO days may roll over into next year if approved by a manager."
    result = verify_response(
        raw_answer="Up to 5 unused PTO days can roll over [1].",
        raw_citations=[{"id": 1, "quote": paraphrased}],
        chunks=SAMPLE_CHUNKS,
    )

    assert result["verified"] is True
    assert len(result["citations"]) == 1
    assert result["citations"][0]["id"] == 1


def test_fabricated_quote_is_dropped_and_marker_stripped():
    result = verify_response(
        raw_answer=(
            "Full-time staff get 20 PTO days [1], and contractors receive unlimited PTO [2]."
        ),
        raw_citations=[
            {
                "id": 1,
                "quote": "All full-time employees receive 20 days of paid time off per calendar year.",
            },
            {
                "id": 2,
                "quote": "Contractors receive unlimited paid time off starting day one.",
            },
        ],
        chunks=SAMPLE_CHUNKS,
    )

    assert result["verified"] is True
    assert [c["id"] for c in result["citations"]] == [1]
    assert "[1]" in result["answer"]
    assert "[2]" not in result["answer"]
    assert "unlimited PTO." in result["answer"]


def test_all_fabricated_citations_return_refusal():
    result = verify_response(
        raw_answer="Employees receive a $10,000 home office stipend [1] and free lunch daily [2].",
        raw_citations=[
            {"id": 1, "quote": "Every employee gets a $10,000 home office stipend."},
            {"id": 2, "quote": "Free lunch is served daily in every office."},
        ],
        chunks=SAMPLE_CHUNKS,
    )

    assert result["verified"] is False
    assert result["citations"] == []
    assert result["answer"] == REFUSAL_MESSAGE


def test_quote_from_wrong_chunk_id_is_rejected():
    # Quote exists in chunk 2, but citation points to chunk 1.
    result = verify_response(
        raw_answer="Deployments need two reviews [1].",
        raw_citations=[
            {
                "id": 1,
                "quote": "Production deployments require two code reviews and a passing CI pipeline.",
            }
        ],
        chunks=SAMPLE_CHUNKS,
    )

    assert result["verified"] is False
    assert result["citations"] == []
    assert result["answer"] == REFUSAL_MESSAGE


def test_invalid_ids_and_empty_citations_return_refusal():
    result = verify_response(
        raw_answer="Something [99] [1].",
        raw_citations=[
            {"id": 99, "quote": "All full-time employees receive 20 days of paid time off per calendar year."},
            {"id": True, "quote": "All full-time employees receive 20 days of paid time off per calendar year."},
            {"id": 1, "quote": "   "},
        ],
        chunks=SAMPLE_CHUNKS,
    )

    assert result["verified"] is False
    assert result["citations"] == []
    assert result["answer"] == REFUSAL_MESSAGE


def test_strip_unverified_markers_cleans_spacing():
    cleaned = strip_unverified_markers("Alpha [1] beta [2] [3]. Gamma [1]!", {1})
    assert cleaned == "Alpha [1] beta. Gamma [1]!"


def test_generate_answer_handles_rate_limit_and_api_errors():
    mock_client = MagicMock()
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    resp_429 = httpx.Response(429, request=req)
    mock_client.chat.completions.create.side_effect = RateLimitError(
        "rate limit", response=resp_429, body=None
    )

    with pytest.raises(LLMServiceError, match="429"):
        generate_answer("How much PTO?", SAMPLE_CHUNKS, client=mock_client)

    resp_500 = httpx.Response(500, request=req)
    mock_client.chat.completions.create.side_effect = APIStatusError(
        "server error", response=resp_500, body=None
    )
    with pytest.raises(LLMServiceError):
        generate_answer("How much PTO?", SAMPLE_CHUNKS, client=mock_client)


def test_generate_answer_invalid_json_returns_refusal():
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="not valid json"))]
    )

    result = generate_answer("How much PTO?", SAMPLE_CHUNKS, client=mock_client)
    assert result == {
        "answer": REFUSAL_MESSAGE,
        "citations": [],
        "verified": False,
    }
