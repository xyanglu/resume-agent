#!/usr/bin/env python3
"""Seed the answer cache with the questions recruiters actually ask.

Runs each question through the same path the app uses: the app's own prompt, the
app's LLM factory, and the real verifier over trimmed evidence. Only a verified
answer is stored, and the cache key carries a fingerprint of the resume, so editing
resume.json invalidates every seeded answer automatically.

Run: .venv/bin/python tools/seed_cache.py [--rewrite]
"""

from __future__ import annotations

import argparse
import os
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import answer_cache  # noqa: E402
import streamlit_app as app  # noqa: E402
from langchain_core.messages import HumanMessage  # noqa: E402
from response_verifier import build_verification_context, verify_qa_response  # noqa: E402

QUESTIONS = [
    "What has Yang built with LLMs?",
    "What is Yang's experience with RAG and vector databases?",
    "How does Yang make sure the AI doesn't make things up?",
    "What backend and data experience does Yang have?",
    "Is Yang authorized to work in the US, and where is he based?",
]


def seed_one(question: str, context: str, fp: str) -> dict:
    system_text = app.SYSTEM_GENERIC.format(context=context, risk_notes="None.")
    draft = app.get_llm(temperature=0.5).invoke(
        [HumanMessage(content=system_text), HumanMessage(content=question)]
    ).content
    evidence = build_verification_context(question, draft, context)
    check = verify_qa_response(question, draft, evidence, app.get_llm(temperature=0, max_tokens=4000))
    verdict = check.get("verdict", "error")
    final = check.get("final_response") or draft
    if verdict in {"pass", "revise"}:
        answer_cache.put(question, final, verdict, fp)
    return {"question": question, "verdict": verdict, "chars": len(final), "preview": final[:110]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rewrite", action="store_true", help="regenerate even if a row exists")
    args = ap.parse_args()

    context = app.load_resume_from_json() or ""
    if not context:
        print("no resume loaded", file=sys.stderr)
        return 1
    fp = answer_cache.fingerprint(context)
    print(f"resume fingerprint {fp}, {len(context)} chars")

    stored = 0
    for q in QUESTIONS:
        if not args.rewrite and answer_cache.get(q, fp):
            print(f"  skip (already seeded): {q}")
            stored += 1
            continue
        result = seed_one(q, context, fp)
        stored += result["verdict"] in {"pass", "revise"}
        print(f"  {result['verdict']:7} {q}\n          {result['preview']}")
    print(f"\nseeded {stored}/{len(QUESTIONS)}; cache {answer_cache.stats()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
