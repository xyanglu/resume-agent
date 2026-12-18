#!/usr/bin/env python3
"""External uptime probe for yangresume.work.

Run from a machine that is NOT the Mac (VPS cron / GitHub Actions). Every run
appends one JSON line to the probe log:

    {"ts": "...Z", "ok": true, "status": 200, "ms": 132}

After ALERT_AFTER consecutive failures it sends one alert email (and stays
quiet until the service recovers, then sends a one-line recovery mail).

Env: PROBE_LOG   path to jsonl (default ./uptime.jsonl)
     PROBE_URL   default https://yangresume.work/_stcore/health
     ALERT_TO    email to alert (optional; needs SMTP_* below)
     SMTP_USER   gmail address / SMTP_USER, SMTP_PASS app password
"""
import json, os, smtplib, sys, time, urllib.request, urllib.error
from datetime import datetime, timezone
from email.message import EmailMessage
from pathlib import Path

URL = os.getenv("PROBE_URL", "https://yangresume.work/_stcore/health")
LOG = Path(os.getenv("PROBE_LOG", Path(__file__).with_name("uptime.jsonl")))
ALERT_AFTER = int(os.getenv("ALERT_AFTER", "3"))
TIMEOUT = float(os.getenv("PROBE_TIMEOUT", "10"))


def probe():
    t0 = time.monotonic()
    status, ok = 0, False
    try:
        req = urllib.request.Request(URL, headers={"User-Agent": "yangresume-uptime-probe/1.0"})
        with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
            status = r.status
            ok = 200 <= r.status < 300
    except urllib.error.HTTPError as e:
        status = e.code
    except Exception:
        status = 0
    return {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "ok": ok, "status": status, "ms": int((time.monotonic() - t0) * 1000)}


def tail(n):
    try:
        return [json.loads(l) for l in LOG.read_text().splitlines()[-n:] if l.strip()]
    except FileNotFoundError:
        return []


def mail(subject, body):
    to = os.getenv("ALERT_TO")
    user, pw = os.getenv("SMTP_USER"), os.getenv("SMTP_PASS")
    if not (to and user and pw):
        return
    m = EmailMessage()
    m["Subject"], m["From"], m["To"] = subject, user, to
    m.set_content(body)
    with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=30) as s:
        s.login(user, pw)
        s.send_message(m)


def main():
    r = probe()
    prev = tail(ALERT_AFTER)
    with LOG.open("a") as f:
        f.write(json.dumps(r) + "\n")
    prev_streak = 0
    for p in reversed(prev):
        if not p["ok"]:
            prev_streak += 1
        else:
            break
    if not r["ok"] and prev_streak + 1 == ALERT_AFTER:  # trip once, on the Nth failure
        mail(f"[DOWN] {URL} failing {ALERT_AFTER}x", f"Last probe: {r}\nLog: {LOG}")
    elif r["ok"] and prev_streak >= ALERT_AFTER:
        mail(f"[UP] {URL} recovered", f"Last probe: {r}")
    print(json.dumps(r))
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
