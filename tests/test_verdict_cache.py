"""Verdict cache: judge results reused for identical question+answer pairs."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import answer_cache as ac


def test_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr(ac, "DB_PATH", str(tmp_path / "cache.db"))
    v = {"verdict": "pass", "issues": []}
    assert ac.get_verdict("What has Yang built?", "answer text") is None
    ac.put_verdict("What has Yang built?", "answer text", v)
    got = ac.get_verdict("What has Yang built?", "answer text")
    assert got == v
    # different answer text -> different key, no hit
    assert ac.get_verdict("What has Yang built?", "other text") is None


def test_ignores_question_formatting_and_answer_case_unchanged(tmp_path, monkeypatch):
    monkeypatch.setattr(ac, "DB_PATH", str(tmp_path / "cache.db"))
    v = {"verdict": "pass"}
    ac.put_verdict("What has Yang built?", "Same answer", v)
    # question normalization: punctuation/case ignored
    assert ac.get_verdict("what has yang built?", "Same answer") is not None


def test_revise_stored_with_final_response(tmp_path, monkeypatch):
    monkeypatch.setattr(ac, "DB_PATH", str(tmp_path / "cache.db"))
    v = {"verdict": "revise", "final_response": "fixed text"}
    ac.put_verdict("Q?", "draft", v)
    assert ac.get_verdict("Q?", "draft") == v


def test_error_verdict_not_cached(tmp_path, monkeypatch):
    monkeypatch.setattr(ac, "DB_PATH", str(tmp_path / "cache.db"))
    ac.put_verdict("Q?", "draft", {"verdict": "error"})
    assert ac.get_verdict("Q?", "draft") is None


def test_empty_answer_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(ac, "DB_PATH", str(tmp_path / "cache.db"))
    ac.put_verdict("Q?", "", {"verdict": "pass"})
    assert ac.get_verdict("Q?", "") is None


def test_corrupt_row_returns_none(tmp_path, monkeypatch):
    monkeypatch.setattr(ac, "DB_PATH", str(tmp_path / "cache.db"))
    ac.put_verdict("Q?", "answer", {"verdict": "pass"})
    import sqlite3
    key = ac._verdict_key("Q?", "answer", "")
    with ac._conn() as conn:
        conn.execute("UPDATE verdicts SET verdict_json='not json' WHERE key=?", (key,))
    assert ac.get_verdict("Q?", "answer") is None
