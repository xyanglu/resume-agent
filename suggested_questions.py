"""Suggested-question generation for the resume agent: JD-grounded via the LLM,
pre-generated and disk-cached, with instant preset templates as the fallback.

Streamlit-free on purpose: CI installs only pytest+requests, so anything the fast
eval suite imports must not pull in streamlit. streamlit_app injects its get_llm
factory; tests inject a fake.
"""

import hashlib
import json
import os
import re
from pathlib import Path

DEFAULT_CACHE_PATH = Path.home() / "Library" / "Logs" / "resume-agent" / "suggested-questions.json"

QUESTION_PROMPT = """You write suggested questions for a recruiter visiting Yang Lu's AI resume assistant.

Below are a job description and Yang's resume. Write exactly 5 questions a recruiter at this company would click first, phrased from the RECRUITER's point of view and grounded in what the resume can actually answer. Vary them: production experience, fit for this specific job, a concrete project, evaluation/reliability, and one gap-or-ramp-up question.

Rules:
- Each question is one line, 40 to 140 characters, ends with a question mark.
- No numbering, no bullets, no quotes around the question.
- Never write the word 'role' twice in one question.
- Only ask about things the resume text supports.
- The ramp-up question must be neutral ('Where would he need to ramp up?' style). Never claim a specific skill is missing from the resume, because a wrong gap claim reads as the assistant lying.

JOB DESCRIPTION ({title} at {company}):
{jd}

RESUME:
{resume}

Return only the 5 questions, one per line."""


def generate_suggested_questions(jd_entry):
    """Instant presets from the job's own requirements, phrased for a recruiter.

    title/company come from two sources: real values from an invite link, or the
    generic 'this role' / 'your company' for a pasted JD. Phrase around that so
    the generic path never renders 'this this role role'.
    """
    skills = list(jd_entry.get("skills") or [])
    title = jd_entry.get("title") or "this role"
    company = jd_entry.get("company") or "your company"
    specific = bool(title) and title != "this role"
    role_phrase = f"the {title} role" if specific else "this role"
    company_phrase = f" at {company}" if company and company != "your company" else ""
    qs = []
    if skills:
        qs.append(f"Where has Yang shipped {skills[0]} in production?")
        qs.append(f"How does his background map to {role_phrase}{company_phrase}?")
        if len(skills) > 2:
            qs.append(f"Walk me through his most relevant project using {skills[1]} and {skills[2]}")
    qs.append(f"What makes him a strong fit for {role_phrase}?")
    qs.append("Where would he need to ramp up?")
    return qs[:5]


def question_cache_key(jd_entry):
    raw = "|".join([
        str(jd_entry.get("title", "")),
        str(jd_entry.get("company", "")),
        str(jd_entry.get("description", ""))[:6000],
    ])
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def load_cached_questions(key, cache_path=None):
    cache_path = Path(cache_path or DEFAULT_CACHE_PATH)
    try:
        data = json.loads(Path(cache_path).read_text())
        qs = data.get(key)
        if isinstance(qs, list) and len(qs) >= 3:
            return [str(q) for q in qs][:5]
    except Exception:
        pass
    return None


def save_cached_questions(key, qs, cache_path=None):
    try:
        cache_path = Path(cache_path or DEFAULT_CACHE_PATH)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            data = json.loads(cache_path.read_text())
        except Exception:
            data = {}
        data[key] = list(qs)[:5]
        # keep the file bounded: 200 most recent JDs
        if len(data) > 200:
            data = dict(list(data.items())[-200:])
        cache_path.write_text(json.dumps(data, indent=1))
    except Exception:
        pass


def parse_questions(text):
    out = []
    for line in (text or "").splitlines():
        q = line.strip()
        q = re.sub(r"^[\-\*\d\.\)\s]+", "", q).strip().strip('"')
        if 15 <= len(q) <= 180 and q.endswith("?") and "role role" not in q.lower():
            if q not in out:
                out.append(q)
    return out[:5]


def llm_suggested_questions(jd_entry, resume_text, llm_factory):
    """JD-grounded questions from the LLM, or None so the caller falls back to presets."""
    if os.environ.get("RESUME_AGENT_DISABLE_QUESTION_GEN") == "1":
        return None
    try:
        # deepseek-v4.1-flash spends its budget on reasoning first: below ~3000
        # max_tokens it emits NOTHING (verified Dec 4 2026), so this is not tunable lower.
        llm = llm_factory(temperature=0.5, max_tokens=3000, request_timeout=60)
        prompt = QUESTION_PROMPT.format(
            title=jd_entry.get("title", "this role"),
            company=jd_entry.get("company", "your company"),
            jd=str(jd_entry.get("description", ""))[:4000],
            resume=(resume_text or "")[:3000],
        )
        text = llm.invoke(prompt).content or ""
    except Exception:
        return None
    qs = parse_questions(text)
    return qs if len(qs) >= 3 else None


def get_suggested_questions(jd_entry, resume_text, llm_factory, cache_path=None):
    """JD-grounded questions, pre-generated and cached; presets are the fallback."""
    key = question_cache_key(jd_entry)
    cached = load_cached_questions(key, cache_path)
    if cached:
        return cached
    qs = llm_suggested_questions(jd_entry, resume_text, llm_factory)
    if qs:
        save_cached_questions(key, qs, cache_path)
        return qs
    return None
