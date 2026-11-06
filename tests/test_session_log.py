import json

import pytest

import session_log


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(session_log, "DIGEST_STATE", tmp_path / "digest-state.json")
    monkeypatch.delenv("OWNER_EMAILS", raising=False)
    monkeypatch.delenv("SMTP_USER", raising=False)
    monkeypatch.delenv("SMTP_PASS_FILE", raising=False)
    monkeypatch.delenv("SMTP_TO", raising=False)
    return tmp_path


def _row(**kw):
    base = {
        "ts": "2026-11-05T20:00:00",
        "session_id": "abc123",
        "email": "recruiter@acme.com",
        "internal": False,
        "jd_title": "AI Engineer",
        "jd_company": "Acme",
        "jd_chars": 1200,
        "question": "Does he know LangGraph?",
        "answer": "Yes, he has built agents with it.",
        "verdict": "pass",
        "match_score": 71,
        "elapsed_ms": 950,
    }
    base.update(kw)
    return base


def test_owners_from_env_parses_and_normalises(monkeypatch):
    monkeypatch.setenv("OWNER_EMAILS", " A@b.com , ,C@D.com ")
    assert session_log.owners_from_env() == {"a@b.com", "c@d.com"}


def test_is_internal_flags_owner_and_test_domains():
    owners = {"yang@example.org"}
    assert session_log.is_internal("yang@example.org", owners) is True
    assert session_log.is_internal("someone@example.com") is True
    assert session_log.is_internal("recruiter@acme.com") is False
    assert session_log.is_internal("") is False
    assert session_log.is_internal("not-an-email") is False


def test_append_and_read_roundtrip(isolated):
    path = isolated / "sessions.jsonl"
    assert session_log.append_turn(_row(), path=path) is True
    rows = session_log.read_turns(path)
    assert len(rows) == 1
    assert rows[0]["question"] == "Does he know LangGraph?"


def test_read_turns_survives_missing_file_and_bad_lines(isolated):
    assert session_log.read_turns(isolated / "nope.jsonl") == []
    path = isolated / "sessions.jsonl"
    path.write_text("{not json}\n" + json.dumps(_row()) + "\n")
    assert len(session_log.read_turns(path)) == 1


def test_pending_sessions_skips_internal_and_already_sent(isolated):
    rows = [
        _row(ts="2026-11-05T10:00:00", session_id="real"),
        _row(ts="2026-11-05T10:01:00", session_id="mine", email="owner@example.com", internal=True),
        _row(ts="2026-11-05T10:02:00", session_id="test", email="qa@example.com"),
    ]
    pending = session_log.pending_sessions(rows, owners=[])
    assert [s["session_id"] for s in pending] == ["real"]

    session_log._save_state({"last_ts": "2026-11-05T10:05:00"})
    assert session_log.pending_sessions(rows, owners=[]) == []


def test_render_digest_names_visitor_company_and_turns():
    sess = {"session_id": "abc123", "email": "recruiter@acme.com",
            "start": "2026-11-05T10:00:00", "end": "2026-11-05T10:02:00",
            "turns": [_row(), _row(question="And RAG?", answer="Yes.")]}
    subject, body = session_log.render_digest(sess)
    assert "recruiter@acme.com" in subject and "Acme" in subject and "2 questions" in subject
    assert "Q: Does he know LangGraph?" in body
    assert "verdict=pass" in body


def test_send_digests_without_credentials_skips_and_sends_nothing(isolated):
    rows = [_row()]
    result = session_log.send_digests(rows, dry_run=False)
    assert result["sent"] == 0
    assert "smtp not configured" in result["skipped"]


def test_send_digests_dry_run_previews_without_sending(isolated, monkeypatch):
    monkeypatch.setenv("SMTP_USER", "me@example.org")
    monkeypatch.setenv("SMTP_TO", "me@example.org")
    pass_file = isolated / "pass"
    pass_file.write_text("dummy")
    monkeypatch.setenv("SMTP_PASS_FILE", str(pass_file))
    result = session_log.send_digests([_row()], dry_run=True)
    assert result["sent"] == 0
    assert result["skipped"] == "dry run"
    assert len(result["previews"]) == 1
