#!/usr/bin/env python3
"""SLO report for the resume agent from the external probe log.

Usage: slo_report.py [uptime.jsonl] [--days 30] [--target 99.5]
Prints availability, breaching outages, error budget left, latency p50/p95.
"""
import json, sys
from datetime import datetime, timedelta, timezone
from pathlib import Path


def load(path, days):
    cut = datetime.now(timezone.utc) - timedelta(days=days)
    rows = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        r["t"] = datetime.fromisoformat(r["ts"].replace("Z", "+00:00"))
        if r["t"] >= cut:
            rows.append(r)
    return rows


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    path = args[0] if args else str(Path(__file__).with_name("uptime.jsonl"))
    days = 30
    target = 99.5
    for a in sys.argv[1:]:
        if a.startswith("--days="):
            days = int(a.split("=")[1])
        if a.startswith("--target="):
            target = float(a.split("=")[1])

    rows = load(path, days)
    if not rows:
        print("no probes in window"); return 0
    n = len(rows)
    ok = sum(1 for r in rows if r["ok"])
    avail = 100.0 * ok / n
    # outage runs: consecutive failures; duration = gap to next success (or now)
    outages, start = [], None
    for i, r in enumerate(rows):
        if not r["ok"] and start is None:
            start = i
        if r["ok"] and start is not None:
            outages.append((rows[start]["t"], rows[i]["t"], i - start))
            start = None
    if start is not None:
        outages.append((rows[start]["t"], datetime.now(timezone.utc), n - start))

    budget_min = days * 24 * 60 * (1 - target / 100)
    used_min = sum((b - a).total_seconds() / 60 for a, b, _ in outages)
    lat = sorted(r["ms"] for r in rows if r["ok"])
    p50 = lat[len(lat) // 2] if lat else 0
    p95 = lat[int(len(lat) * 0.95) - 1] if lat else 0

    print(f"window {days}d  probes {n}  ok {ok}  availability {avail:.2f}%  (target {target}%)")
    print(f"outages {len(outages)}  downtime {used_min:.0f} min  error budget {budget_min:.0f} min/mo  left {budget_min - used_min:.0f} min")
    print(f"health latency p50 {p50} ms  p95 {p95} ms")
    for a, b, k in outages:
        print(f"  OUT {a:%Y-%m-%d %H:%M}Z -> {b:%Y-%m-%d %H:%M}Z  {k} probes  {(b-a).total_seconds()/60:.0f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
