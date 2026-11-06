"""The session digest must carry the JD text, not just its length."""

import session_log


def _session(jd_text):
    turn = {
        "ts": "2026-11-05T21:00:00",
        "session_id": "abc123",
        "email": "recruiter@acme.com",
        "jd_title": "Senior AI Engineer",
        "jd_company": "Acme Corp",
        "jd_chars": len(jd_text),
        "jd_description": jd_text,
        "question": "Does Yang fit?",
        "answer": "Partly.",
        "verdict": "ok",
        "match_score": 71,
        "elapsed_ms": 900,
    }
    return {"session_id": "abc123", "email": "recruiter@acme.com",
            "turns": [turn], "start": turn["ts"], "end": turn["ts"]}


def test_digest_includes_jd_body():
    jd = "Requirements: 5+ years Python. RAG to production. Agno or LangChain."
    subject, body = session_log.render_digest(_session(jd))
    assert "Acme Corp" in subject
    assert "Job description as pasted" in body
    assert "RAG to production" in body


def test_digest_survives_missing_jd_body():
    subject, body = session_log.render_digest(_session(""))
    assert "Acme Corp" in subject
    assert "Job description as pasted" not in body
