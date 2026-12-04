"""Answer cache for the resume agent.

Recruiters ask the same handful of questions, and every one of them currently pays
a full generation plus a verification pass. This caches the final, verified answer
keyed on a normalised question so a repeat costs a SQLite lookup instead of two
LLM calls.

Deliberately narrow:
- Only answers that passed verification are stored. A draft is never cached.
- The key ignores case, punctuation and surrounding whitespace, so
  "What has Yang built?" and "what has yang built" hit the same row.
- A question carrying a job description is NOT cached, because the answer depends
  on that JD, not only on the question.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import time

DB_PATH = os.environ.get("ANSWER_CACHE_DB", os.path.join(os.path.dirname(os.path.abspath(__file__)), "answer_cache.db"))
MAX_AGE_DAYS = int(os.environ.get("ANSWER_CACHE_DAYS", "30"))


def normalize(question: str) -> str:
    text = (question or "").lower().strip()
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, timeout=5)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS answers ("
        " key TEXT PRIMARY KEY,"
        " question TEXT NOT NULL,"
        " answer TEXT NOT NULL,"
        " verdict TEXT NOT NULL,"
        " created_at REAL NOT NULL,"
        " hits INTEGER NOT NULL DEFAULT 0)"
    )
    conn.execute(
        "CREATE TABLE IF NOT EXISTS verdicts ("
        " key TEXT PRIMARY KEY,"
        " verdict_json TEXT NOT NULL,"
        " created_at REAL NOT NULL)"
    )
    return conn


def _verdict_key(question: str, answer: str, fp: str) -> str:
    import hashlib
    ahash = hashlib.sha256((answer or "").encode("utf-8")).hexdigest()[:16]
    return f"{fp}:{normalize(question)}:{ahash}"


def get_verdict(question: str, answer: str, fp: str = "") -> dict | None:
    """Stored judge verdict for this exact question+answer pair, or None.

    Generation is stochastic, so the same question can regenerate an identical
    answer (JD-attached answers bypass the answer cache entirely). When that
    happens the judge would return the same verdict for the same text, so the
    call is redundant: skip it and reuse the stored verdict.
    """
    if not answer or not (answer or "").strip():
        return None
    key = _verdict_key(question, answer, fp)
    cutoff = time.time() - MAX_AGE_DAYS * 86400
    try:
        with _conn() as conn:
            row = conn.execute(
                "SELECT verdict_json FROM verdicts WHERE key = ? AND created_at >= ?", (key, cutoff)
            ).fetchone()
            if not row:
                return None
            obj = json.loads(row[0])
            if obj.get("verdict") not in {"pass", "revise"}:
                return None
            return obj
    except (sqlite3.Error, ValueError):
        return None


def put_verdict(question: str, answer: str, verdict_obj: dict, fp: str = "") -> None:
    verdict = (verdict_obj or {}).get("verdict")
    if not answer or verdict not in {"pass", "revise"}:
        return
    key = _verdict_key(question, answer, fp)
    try:
        with _conn() as conn:
            conn.execute(
                "INSERT INTO verdicts (key, verdict_json, created_at)"
                " VALUES (?, ?, ?)"
                " ON CONFLICT(key) DO UPDATE SET verdict_json=excluded.verdict_json,"
                " created_at=excluded.created_at",
                (key, json.dumps(verdict_obj, ensure_ascii=False), time.time()),
            )
    except sqlite3.Error:
        pass


def fingerprint(text: str) -> str:
    """Stable id for the résumé text. Seed answers are invalidated by editing the resume."""
    import hashlib
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()[:12]


def _key(question: str, fp: str) -> str:
    return f"{fp}:{normalize(question)}"


def get(question: str, fp: str = "") -> str | None:
    key = _key(question, fp)
    if not key:
        return None
    cutoff = time.time() - MAX_AGE_DAYS * 86400
    try:
        with _conn() as conn:
            row = conn.execute(
                "SELECT answer FROM answers WHERE key = ? AND created_at >= ?", (key, cutoff)
            ).fetchone()
            if not row:
                return None
            conn.execute("UPDATE answers SET hits = hits + 1 WHERE key = ?", (key,))
            return row[0]
    except sqlite3.Error:
        return None


def put(question: str, answer: str, verdict: str, fp: str = "") -> None:
    key = _key(question, fp)
    # `revise` is stored too: the stored text is the corrected version, so a repeat
    # gets the answer that passed, not the draft that needed fixing.
    if not key or not answer or verdict not in {"pass", "revise"}:
        return
    try:
        with _conn() as conn:
            conn.execute(
                "INSERT INTO answers (key, question, answer, verdict, created_at, hits)"
                " VALUES (?, ?, ?, ?, ?, 0)"
                " ON CONFLICT(key) DO UPDATE SET answer=excluded.answer, created_at=excluded.created_at",
                (key, question.strip(), answer, verdict, time.time()),
            )
    except sqlite3.Error:
        pass


def stats() -> dict:
    try:
        with _conn() as conn:
            total = conn.execute("SELECT COUNT(*) FROM answers").fetchone()[0]
            hits = conn.execute("SELECT COALESCE(SUM(hits), 0) FROM answers").fetchone()[0]
        return {"entries": total, "hits": hits}
    except sqlite3.Error:
        return {"entries": 0, "hits": 0}
