"""Suggested-question generation: preset phrasing, parsing, and disk cache.

Imports only suggested_questions.py, which is streamlit-free on purpose so the
CI eval suite (pytest + requests only) can collect it.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import suggested_questions as sq


def test_generic_title_never_doubles_role():
    jd = {"title": "this role", "company": "your company", "skills": ["python", "rag", "agents"]}
    qs = sq.generate_suggested_questions(jd)
    joined = " ".join(qs).lower()
    assert "role role" not in joined
    assert "this this" not in joined
    assert "your company" not in joined


def test_real_title_reads_naturally():
    jd = {"title": "AI Data Engineer", "company": "Citi", "skills": ["python", "sql"]}
    qs = sq.generate_suggested_questions(jd)
    assert any("AI Data Engineer" in q and "role role" not in q for q in qs)
    assert any("Citi" in q for q in qs)


def test_parse_questions_strips_numbering_and_drops_bad_lines():
    text = (
        "1. Where has Yang shipped agents in production?\n"
        "- What makes him a strong fit for the AI Data Engineer role?\n"
        '"Walk me through his most relevant project?"\n'
        "too short?\n"
        "What makes him a strong fit for this this role role?\n"
        "Where has Yang shipped agents in production?\n"
        "no question mark here\n"
    )
    qs = sq.parse_questions(text)
    assert all(q.endswith("?") for q in qs)
    assert all("role role" not in q.lower() for q in qs)
    assert len(qs) == len(set(qs))
    assert "Where has Yang shipped agents in production?" in qs


def test_llm_generation_disabled_by_test_env():
    jd = {"title": "AI Data Engineer", "company": "Citi", "description": "Python and SQL"}
    assert sq.llm_suggested_questions(jd, "resume text", llm_factory=None) is None


def test_get_suggested_questions_falls_back_signal():
    # disabled generation + empty cache -> None, caller shows presets
    jd = {"title": "AI Data Engineer", "company": "Citi", "description": "Python and SQL"}
    assert sq.get_suggested_questions(jd, "resume text", llm_factory=None) is None


def test_llm_factory_failure_returns_none():
    def broken(**kw):
        raise RuntimeError("provider down")

    jd = {"title": "AI Data Engineer", "company": "Citi", "description": "Python and SQL"}
    assert sq.llm_suggested_questions(jd, "resume text", llm_factory=broken) is None


def test_get_suggested_questions_uses_llm_and_caches(tmp_path, monkeypatch):
    monkeypatch.delenv("RESUME_AGENT_DISABLE_QUESTION_GEN", raising=False)
    cache = tmp_path / "q.json"

    class FakeLLM:
        def invoke(self, prompt):
            class R:
                content = "Where has Yang shipped agents in production?\nWhat makes him a strong fit for the AI Data Engineer role?\nWhere would he need to ramp up?\n"
            return R()

    jd = {"title": "AI Data Engineer", "company": "Citi", "description": "Python and SQL"}
    calls = []
    def factory(**kw):
        calls.append(kw)
        return FakeLLM()

    qs = sq.get_suggested_questions(jd, "resume", llm_factory=factory, cache_path=cache)
    assert len(qs) == 3
    assert cache.exists()
    # second call: cache hit, no new LLM work
    calls.clear()
    qs2 = sq.get_suggested_questions(jd, "resume", llm_factory=factory, cache_path=cache)
    assert qs2 == qs and not calls


def test_cache_round_trip_and_corrupt_file(tmp_path):
    key = "abc123"
    cache = tmp_path / "q.json"
    sq.save_cached_questions(key, ["Q one?", "Q two?", "Q three?"], cache_path=cache)
    assert sq.load_cached_questions(key, cache_path=cache) == ["Q one?", "Q two?", "Q three?"]
    assert sq.load_cached_questions("missing", cache_path=cache) is None
    cache.write_text("not json {")
    assert sq.load_cached_questions(key, cache_path=cache) is None
