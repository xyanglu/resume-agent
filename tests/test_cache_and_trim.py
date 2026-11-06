import os
import tempfile

os.environ.setdefault("ANSWER_CACHE_DB", os.path.join(tempfile.mkdtemp(), "cache.db"))

import answer_cache
from response_verifier import build_verification_context


def test_normalize_ignores_case_and_punctuation():
    assert answer_cache.normalize("What has Yang built?") == answer_cache.normalize("what has yang built")


def test_failed_verifications_are_not_cached():
    answer_cache.put("Have you shipped a RAG app?", "Yes, at yangresume.work.", "error")
    assert answer_cache.get("Have you shipped a RAG app?") is None


def test_revised_answers_are_cached_because_they_are_corrected():
    answer_cache.put("Do you know LangGraph?", "Yes, a LangGraph multi-step agent.", "revise")
    assert answer_cache.get("Do you know LangGraph?") == "Yes, a LangGraph multi-step agent."


def test_cache_round_trip_and_hit_counter():
    q = "Does he know LangGraph?"
    answer_cache.put(q, "Yes, StateGraph with typed state.", "pass")
    assert answer_cache.get(q) == "Yes, StateGraph with typed state."
    answer_cache.get(q)
    assert answer_cache.stats()["hits"] >= 1


def test_trim_keeps_evidence_and_drops_noise():
    resume = "\n".join([
        "Yang Lu | Toronto, Canada",
        "Built a RAG application with Chroma retrieval and a response verifier.",
        "Managed a team of five in a retail environment for three years.",
        "Python, Java, SQL, LangGraph, PostgreSQL.",
    ] * 6)
    trimmed = build_verification_context(
        "Does Yang have RAG experience?", "Yang built a RAG application with Chroma.", resume
    )
    assert "RAG application" in trimmed
    assert len(trimmed) < len(resume)


def test_trim_falls_back_to_full_resume_when_signal_is_thin():
    resume = "one\ntwo\nthree"
    assert build_verification_context("unrelated question", "unrelated", resume) == resume
