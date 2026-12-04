"""Suggested-question generation: preset phrasing, parsing, and disk cache."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit_app as app


def test_generic_title_never_doubles_role():
    jd = {"title": "this role", "company": "your company", "skills": ["python", "rag", "agents"]}
    qs = app.generate_suggested_questions(jd)
    joined = " ".join(qs).lower()
    assert "role role" not in joined
    assert "this this" not in joined
    assert "your company" not in joined


def test_real_title_reads_naturally():
    jd = {"title": "AI Data Engineer", "company": "Citi", "skills": ["python", "sql"]}
    qs = app.generate_suggested_questions(jd)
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
    qs = app._parse_questions(text)
    assert all(q.endswith("?") for q in qs)
    assert all("role role" not in q.lower() for q in qs)
    assert len(qs) == len(set(qs))
    assert "Where has Yang shipped agents in production?" in qs


def test_llm_generation_disabled_by_test_env():
    jd = {"title": "AI Data Engineer", "company": "Citi", "description": "Python and SQL"}
    assert app.llm_suggested_questions(jd, "resume text") is None


def test_get_suggested_questions_falls_back_signal():
    # disabled generation + empty cache -> None, caller shows presets
    jd = {"title": "AI Data Engineer", "company": "Citi", "description": "Python and SQL"}
    assert app.get_suggested_questions(jd, "resume text") is None


def test_cache_round_trip(tmp_path):
    key = "abc123"
    app.save_cached_questions(key, ["Q one?", "Q two?", "Q three?"])
    assert app.load_cached_questions(key) == ["Q one?", "Q two?", "Q three?"]
    assert app.load_cached_questions("missing") is None
    # unreadable/bad file does not raise
    bad = app.SUGGEST_CACHE_PATH
    bad.write_text("not json {")
    assert app.load_cached_questions(key) is None
