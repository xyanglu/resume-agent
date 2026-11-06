#!/usr/bin/env python3
"""Load test for the resume-agent answer path.

What this measures: the real per-question work, which is prompt assembly, one LLM
call, and (optionally) the verifier's second pass. That is the same code path
streamlit_app.py runs inside main(), imported rather than reimplemented.

What this does NOT measure: the Streamlit session/websocket layer, which is a
separate ceiling (single process, one session per browser tab). Run this first,
then a browser-level test if you want the full end-to-end number.

Usage:
  .venv/bin/python tools/loadtest.py --requests 20 --concurrency 10
  .venv/bin/python tools/loadtest.py --suite            # 1, 10, 20, 50 concurrency
  .venv/bin/python tools/loadtest.py --verify           # include the second pass
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit_app as app  # noqa: E402  (bare mode import; Streamlit warns, harmless)
from langchain_core.messages import HumanMessage  # noqa: E402

QUESTIONS = [
    "What has Yang built with LLMs?",
    "Does he have production experience?",
    "What is his experience with RAG and vector databases?",
    "How does he handle evaluation and hallucination?",
    "What backend languages does he use?",
    "Has he worked with LangGraph or agents?",
    "What is his work authorization situation?",
    "Describe his most recent project.",
]

_lock = threading.Lock()


def one_question(question: str, context: str, verify: bool, counter: dict) -> dict:
    """Mirrors the answer path in streamlit_app.main()."""
    started = time.time()
    tokens_in = tokens_out = 0
    verdict = "off"
    error = None
    try:
        system_text = app.SYSTEM_GENERIC.format(context=context, risk_notes="None.")
        llm = app.get_llm(temperature=0.5)
        response = llm.invoke([HumanMessage(content=system_text), HumanMessage(content=question)])
        answer = response.content
        usage = getattr(response, "usage_metadata", None) or {}
        tokens_in += usage.get("input_tokens", 0)
        tokens_out += usage.get("output_tokens", 0)
        if verify and getattr(app, "ENABLE_VERIFIER", False):
            from response_verifier import verify_qa_response, build_verification_context
            evidence = build_verification_context(question, answer, context)
            check = verify_qa_response(question, answer, evidence, app.get_llm(temperature=0, max_tokens=4000))
            verdict = check.get("verdict", "error")
            if verdict == "error":
                error = (check.get("issues") or ["unknown verifier failure"])[0][:200]
            if verdict == "revise" and check.get("final_response"):
                answer = check["final_response"]
    except Exception as exc:  # a failure is a data point, not a crash
        error = f"{type(exc).__name__}: {exc}"
        verdict = "gen_error"
    elapsed_ms = int((time.time() - started) * 1000)
    with _lock:
        counter["done"] += 1
        if error:
            counter["errors"] += 1
    return {"ms": elapsed_ms, "verdict": verdict, "error": error,
            "tokens_in": tokens_in, "tokens_out": tokens_out}


def pct(values: list[int], p: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(round((p / 100) * (len(ordered) - 1))))
    return ordered[idx]


def run_level(concurrency: int, requests: int, context: str, verify: bool) -> dict:
    counter = {"done": 0, "errors": 0}
    queue = [QUESTIONS[i % len(QUESTIONS)] for i in range(requests)]
    started = time.time()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(pool.map(lambda q: one_question(q, context, verify, counter), queue))
    wall = time.time() - started
    latencies = [r["ms"] for r in results]
    return {
        "concurrency": concurrency,
        "requests": requests,
        "wall_seconds": round(wall, 2),
        "throughput_rps": round(requests / wall, 2),
        "p50_ms": pct(latencies, 50),
        "p95_ms": pct(latencies, 95),
        "p99_ms": pct(latencies, 99),
        "mean_ms": int(statistics.mean(latencies)) if latencies else 0,
        "max_ms": max(latencies) if latencies else 0,
        "errors": sum(1 for r in results if r["error"]),
        "error_rate": round(sum(1 for r in results if r["error"]) / max(1, len(results)), 3),
        "error_samples": sorted({r["error"] for r in results if r["error"]})[:3],
        "verdicts": {v: sum(1 for r in results if r["verdict"] == v)
                     for v in {r["verdict"] for r in results}},
        "tokens_in": sum(r["tokens_in"] for r in results),
        "tokens_out": sum(r["tokens_out"] for r in results),
        "verify": verify,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", type=int, default=10)
    ap.add_argument("--concurrency", type=int, default=10)
    ap.add_argument("--suite", action="store_true", help="run 1, 10, 20, 50 concurrency")
    ap.add_argument("--verify", action="store_true", help="include the verifier second pass")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    context = app.load_resume_from_json() or ""
    if not context:
        print("no resume text loaded; aborting", file=sys.stderr)
        return 1

    print(f"context chars: {len(context)}  verifier: {args.verify and getattr(app,'ENABLE_VERIFIER',False)}", flush=True)

    levels = [1, 10, 20, 50] if args.suite else [args.concurrency]
    rows = []
    for level in levels:
        n = max(args.requests, level)
        row = run_level(level, n, context, args.verify)
        rows.append(row)
        print(json.dumps(row), flush=True)

    out = args.out or f"tools/loadtest-{datetime.now():%Y%m%d-%H%M}.json"
    with open(out, "w") as fh:
        json.dump({"generated": datetime.now().isoformat(), "levels": rows}, fh, indent=1)
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
