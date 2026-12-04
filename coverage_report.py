"""JD coverage report: map a job description's requirements against the resume.

Streamlit-free on purpose (CI installs only pytest+requests), same pattern as
suggested_questions.py: the app injects get_llm via llm_factory; tests inject a
fake. One candidate only (Yang): the resume text is fixed input, never arbitrary
candidate material.
"""

import hashlib
import json
import os
import re
from pathlib import Path

DEFAULT_CACHE_PATH = Path.home() / "Library" / "Logs" / "resume-agent" / "coverage-reports.json"

COVERAGE_PROMPT = """You map a job description's requirements against a candidate's resume.

List the JD's major requirement groups (5 to 8 items, each requirement 40 to 140 characters). For each, judge whether the resume text directly supports it.

Rules:
- status is "covered" only when a specific resume line directly supports the requirement; copy that line VERBATIM into evidence (max 200 characters).
- No supporting quote means status "gap" with empty evidence. Never invent resume content.
- Do not score fit, salary, or location. Requirements only.

JOB DESCRIPTION ({title} at {company}):
{jd}

RESUME:
{resume}

Return ONLY a JSON array, like:
[{{"requirement": "...", "status": "covered", "evidence": "..."}}]"""


def coverage_cache_key(jd_entry, resume_text):
    raw = "|".join([
        str(jd_entry.get("title", "")),
        str(jd_entry.get("company", "")),
        str(jd_entry.get("description", ""))[:6000],
        (resume_text or "")[:3000],
    ])
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def load_cached_coverage(key, cache_path=None):
    cache_path = Path(cache_path or DEFAULT_CACHE_PATH)
    try:
        data = json.loads(cache_path.read_text())
        rows = data.get(key)
        if isinstance(rows, list) and rows:
            return rows
    except Exception:
        pass
    return None


def save_cached_coverage(key, rows, cache_path=None):
    try:
        cache_path = Path(cache_path or DEFAULT_CACHE_PATH)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            data = json.loads(cache_path.read_text())
        except Exception:
            data = {}
        data[key] = rows
        if len(data) > 100:
            data = dict(list(data.items())[-100:])
        cache_path.write_text(json.dumps(data, indent=1))
    except Exception:
        pass


def parse_coverage(text):
    """Parse the model's JSON array; tolerate code fences and prose around it."""
    if not text:
        return []
    match = re.search(r"\[.*\]", text, re.S)
    if not match:
        return []
    try:
        rows = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    if not isinstance(rows, list):
        return []
    out = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        req = str(row.get("requirement", "")).strip()
        if not (10 <= len(req) <= 200):
            continue
        status = str(row.get("status", "")).strip().lower()
        evidence = str(row.get("evidence", "")).strip()[:200]
        # a covered claim without a quote is not honest coverage: downgrade it
        if status == "covered" and not evidence:
            status = "gap"
        if status not in {"covered", "gap"}:
            continue
        if status == "gap":
            evidence = ""
        out.append({"requirement": req, "status": status, "evidence": evidence})
    # cap at 8 rows, keep first appearance
    seen, deduped = set(), []
    for row in out:
        if row["requirement"].lower() not in seen:
            seen.add(row["requirement"].lower())
            deduped.append(row)
    return deduped[:8]


def llm_coverage(jd_entry, resume_text, llm_factory):
    """Rows from the LLM, or None so the caller hides the report."""
    if os.environ.get("RESUME_AGENT_DISABLE_QUESTION_GEN") == "1":
        return None
    if not (resume_text or "").strip() or not str(jd_entry.get("description", "")).strip():
        return None
    try:
        # deepseek-v4.1-flash emits nothing below its token floor, and the floor
        # SCALES with prompt size: this prompt (JD 4k + resume 4k chars) needs
        # ~8000 max_tokens (verified Dec 4: 4000 returned empty, 8000 returned
        # 8 clean rows in 33s).
        llm = llm_factory(temperature=0.2, max_tokens=8000, request_timeout=120)
        prompt = COVERAGE_PROMPT.format(
            title=jd_entry.get("title", "this role"),
            company=jd_entry.get("company", "your company"),
            jd=str(jd_entry.get("description", ""))[:4000],
            resume=(resume_text or "")[:4000],
        )
        text = llm.invoke(prompt).content or ""
        # The reasoning budget is NOT deterministic: the same call can pass at
        # 8000 tokens on one run and burn out empty on the next. Retry once with
        # a larger budget on empty content instead of silently hiding the report.
        if not text.strip():
            llm2 = llm_factory(temperature=0.2, max_tokens=12000, request_timeout=150)
            text = llm2.invoke(prompt).content or ""
    except Exception:
        return None
    rows = parse_coverage(text)
    return rows if len(rows) >= 3 else None


def get_coverage(jd_entry, resume_text, llm_factory, cache_path=None):
    """Coverage rows (LLM + disk cache), or None when unavailable."""
    key = coverage_cache_key(jd_entry, resume_text)
    cached = load_cached_coverage(key, cache_path)
    if cached:
        return cached
    rows = llm_coverage(jd_entry, resume_text, llm_factory)
    if rows:
        save_cached_coverage(key, rows, cache_path)
        return rows
    return None
