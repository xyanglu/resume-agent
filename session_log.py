"""Session logging for the resume agent: per-turn JSONL plus an email digest.

Why a module: the served file (streamlit_app.py) cannot be imported by tests without
pulling in Streamlit, so the log/digest logic lives here where pytest can exercise it.

Design notes:
- Every turn is appended to one JSONL file. Writes are local and synchronous; there is no
  network call on the request path, so a mail failure can never break an answer.
- "Internal" accounts (the owner and anything @example.*) are logged but flagged, so the
  digest and any tallies can skip them without losing the record.
- The digest is idempotent: it advances a high-water-mark timestamp only after a successful
  send, so a crashed or unauthenticated run re-sends rather than silently dropping sessions.
"""

from __future__ import annotations

import json
import os
import smtplib
from datetime import datetime
from email.message import EmailMessage
from pathlib import Path
from typing import Any, Iterable

LOG_DIR = Path.home() / "Library" / "Logs" / "resume-agent"
SESSION_LOG = LOG_DIR / "sessions.jsonl"
DIGEST_STATE = LOG_DIR / "digest-state.json"

# Addresses that never count as real visitors. Kept out of the source of the served app
# because CI fails the build on a hardcoded address; callers pass the owner set in.
INTERNAL_DOMAINS = ("example.com", "example.org", "example.net", "localhost")


def owners_from_env(raw: str | None = None) -> set[str]:
    if raw is None:
        raw = os.environ.get("OWNER_EMAILS", "")
    return {part.strip().lower() for part in raw.split(",") if part.strip()}


def is_internal(email: str | None, owners: Iterable[str] = ()) -> bool:
    """True for the owner's own addresses and obvious test accounts."""
    addr = (email or "").strip().lower()
    if not addr or "@" not in addr:
        return False
    if addr in {o.strip().lower() for o in owners}:
        return True
    return addr.split("@", 1)[1] in INTERNAL_DOMAINS


def append_turn(row: dict[str, Any], path: Path = SESSION_LOG) -> bool:
    """Append one turn. Never raises; the request path must not fail on logging."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        return True
    except Exception:
        return False


def read_turns(path: Path = SESSION_LOG) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    except FileNotFoundError:
        return []
    return rows


def _state() -> dict[str, Any]:
    try:
        return json.loads(DIGEST_STATE.read_text())
    except Exception:
        return {"last_ts": ""}


def _save_state(state: dict[str, Any]) -> None:
    try:
        DIGEST_STATE.parent.mkdir(parents=True, exist_ok=True)
        DIGEST_STATE.write_text(json.dumps(state, indent=1))
    except Exception:
        pass


def pending_sessions(rows: list[dict[str, Any]], owners: Iterable[str] = ()) -> list[dict[str, Any]]:
    """Group unseen, non-internal turns into one record per session."""
    last = _state().get("last_ts", "")
    sessions: dict[str, dict[str, Any]] = {}
    for row in rows:
        ts = row.get("ts", "")
        if not ts or ts <= last:
            continue
        if row.get("internal") or is_internal(row.get("email"), owners):
            continue
        sid = row.get("session_id") or "unknown"
        sess = sessions.setdefault(sid, {"session_id": sid, "email": row.get("email", ""),
                                         "turns": [], "start": ts, "end": ts})
        sess["turns"].append(row)
        sess["end"] = max(sess["end"], ts)
    return list(sessions.values())


def render_digest(sess: dict[str, Any]) -> tuple[str, str]:
    """Subject and plain-text body for one session."""
    turns = sess["turns"]
    first = turns[0]
    company = first.get("jd_company") or "no JD"
    email = sess.get("email") or "unknown visitor"
    subject = f"[resume-agent] {email} · {company} · {len(turns)} question{'s' if len(turns) != 1 else ''}"
    lines = [
        f"Visitor: {email}",
        f"Session: {sess['session_id']}  ({sess['start']} to {sess['end']})",
        f"JD: {first.get('jd_title') or '-'} / {company} ({first.get('jd_chars') or 0} chars)",
        f"Match score: {first.get('match_score')}",
        "",
        "Transcript",
        "-" * 40,
    ]
    jd_body = (first.get("jd_description") or "").strip()
    if jd_body:
        lines += ["", "Job description as pasted", "-" * 40, jd_body[:6000], ""]
    for i, t in enumerate(turns, 1):
        lines += [f"[{i}] {t.get('ts','')}  verdict={t.get('verdict','?')}  {t.get('elapsed_ms','?')}ms",
                  f"Q: {t.get('question','')}",
                  f"A: {t.get('answer','')}",
                  ""]
    return subject, "\n".join(lines)


def smtp_settings() -> dict[str, Any]:
    return {
        "host": os.environ.get("SMTP_HOST", "smtp.gmail.com"),
        "port": int(os.environ.get("SMTP_PORT", "587")),
        "user": os.environ.get("SMTP_USER", ""),
        "pass_file": os.environ.get("SMTP_PASS_FILE", ""),
        "to": os.environ.get("SMTP_TO", "") or os.environ.get("SMTP_USER", ""),
    }


def send_digests(rows: list[dict[str, Any]] | None = None, dry_run: bool = False) -> dict[str, Any]:
    """Send one email per pending session. Returns a summary for logging/cron output."""
    owners = owners_from_env()
    rows = read_turns() if rows is None else rows
    sessions = pending_sessions(rows, owners)
    cfg = smtp_settings()
    result: dict[str, Any] = {"sessions": len(sessions), "sent": 0, "skipped": "", "errors": []}
    if not sessions:
        return result
    if not (cfg["user"] and cfg["pass_file"] and cfg["to"]):
        result["skipped"] = "smtp not configured (SMTP_USER / SMTP_PASS_FILE / SMTP_TO)"
        return result
    try:
        password = Path(cfg["pass_file"]).read_text().strip()
    except Exception as exc:
        result["skipped"] = f"cannot read pass file: {exc}"
        return result
    if dry_run:
        result["skipped"] = "dry run"
        result["previews"] = [render_digest(s)[0] for s in sessions]
        return result

    high = max(s["end"] for s in sessions)
    try:
        with smtplib.SMTP(cfg["host"], cfg["port"], timeout=30) as server:
            server.starttls()
            server.login(cfg["user"], password)
            for sess in sessions:
                subject, body = render_digest(sess)
                msg = EmailMessage()
                msg["From"] = cfg["user"]
                msg["To"] = cfg["to"]
                msg["Subject"] = subject
                msg.set_content(body)
                try:
                    server.send_message(msg)
                    result["sent"] += 1
                except Exception as exc:
                    result["errors"].append(f"{sess['session_id']}: {exc}")
    except Exception as exc:
        result["skipped"] = f"smtp failure: {exc}"
        return result
    if result["sent"]:
        _save_state({"last_ts": high, "updated": datetime.now().isoformat(timespec="seconds")})
    return result
