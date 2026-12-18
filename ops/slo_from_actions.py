#!/usr/bin/env python3
"""Availability from GitHub Actions uptime runs (the external probe log of record).

Each 5-min scheduled run of .github/workflows/uptime.yml exits 0 when
https://yangresume.work/_stcore/health answered 2xx and 1 otherwise, so the run
history IS the probe history. Scheduled runs GitHub skipped are not counted as
downtime; push/dispatch-triggered runs are ignored.

Usage: GITHUB_TOKEN=... python3 ops/slo_from_actions.py [--days 30] [--repo xyanglu/resume-agent]
"""
import argparse, json, os, urllib.request
from datetime import datetime, timezone, timedelta

REPO = "xyanglu/resume-agent"
WF = "uptime.yml"


def get(url, tok):
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {tok}",
                                                "Accept": "application/vnd.github+json",
                                                "User-Agent": "slo-report"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--repo", default=REPO)
    a = ap.parse_args()
    tok = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if not tok:
        raise SystemExit("set GITHUB_TOKEN")

    cutoff = datetime.now(timezone.utc) - timedelta(days=a.days)
    runs, page = [], 1
    while True:
        d = get(f"https://api.github.com/repos/{a.repo}/actions/workflows/{WF}/runs"
                f"?event=schedule&per_page=100&page={page}", tok)
        batch = d.get("workflow_runs", [])
        runs += [r for r in batch if datetime.fromisoformat(r["created_at"].replace("Z", "+00:00")) >= cutoff]
        if len(batch) < 100 or (batch and datetime.fromisoformat(batch[-1]["created_at"].replace("Z", "+00:00")) < cutoff):
            break
        page += 1

    sched = [r for r in runs if r["status"] == "completed" and r["conclusion"] in ("success", "failure")]
    if not sched:
        print("no scheduled runs in window"); return
    ok = sum(1 for r in sched if r["conclusion"] == "success")
    print(f"window {a.days}d  scheduled runs {len(sched)}  ok {ok}  availability {100.0*ok/len(sched):.2f}%")
    # outages = consecutive failed runs, duration = gap between first and last failure timestamp
    run_fail = []
    for r in sorted(sched, key=lambda x: x["created_at"]):
        if r["conclusion"] == "failure":
            run_fail.append(datetime.fromisoformat(r["created_at"].replace("Z", "+00:00")))
    print(f"failed probes {len(run_fail)}")
    for t in run_fail:
        print("  FAIL", t.strftime("%Y-%m-%d %H:%M UTC"))


if __name__ == "__main__":
    main()
