"""Coverage report: parsing honesty, cache, disable-env, failure fallback."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import coverage_report as cr


GOOD = [
    {"requirement": "Build and orchestrate AI agents using MCP connectors and RAG", "status": "covered",
     "evidence": "Built a LangGraph multi-step agent and integrated MCP servers for tool use"},
    {"requirement": "Co-own data pipelines out of ERP and e-commerce systems", "status": "gap", "evidence": "maybe"},
    {"requirement": "Implement evaluation frameworks and human-in-the-loop patterns", "status": "covered",
     "evidence": "Built LLM pipelines with five-dimension LLM-as-judge scoring"},
]


def test_parse_happy_path():
    import json
    rows = cr.parse_coverage(json.dumps(GOOD))
    assert len(rows) == 3
    assert rows[0]["status"] == "covered" and rows[0]["evidence"].startswith("Built a LangGraph")


def test_covered_without_quote_downgrades_to_gap():
    import json
    rows = cr.parse_coverage(json.dumps([
        {"requirement": "Manage credentials and access controls", "status": "covered", "evidence": ""},
        {"requirement": "Design internal tools for operations", "status": "gap", "evidence": "should be cleared"},
    ]))
    assert rows[0]["status"] == "gap" and rows[0]["evidence"] == ""
    assert rows[1]["evidence"] == ""


def test_parse_tolerates_fences_and_prose():
    text = 'Sure! Here is the mapping:\n```json\n' + str(GOOD).replace("'", '"') + "\n```\nDone."
    rows = cr.parse_coverage(text)
    assert len(rows) == 3


def test_parse_rejects_short_or_bad_rows():
    rows = cr.parse_coverage('[{"requirement": "tiny", "status": "covered", "evidence": "x"},'
                             '{"requirement": "ok length requirement here", "status": "maybe", "evidence": ""},'
                             '"not a dict"]')
    assert rows == []


def test_llm_generation_disabled_by_test_env():
    jd = {"title": "AI Engineer", "company": "Citi", "description": "Python and agents"}
    assert cr.llm_coverage(jd, "resume text", llm_factory=None) is None


def test_empty_resume_or_jd_returns_none(monkeypatch):
    monkeypatch.delenv("RESUME_AGENT_DISABLE_QUESTION_GEN", raising=False)
    jd = {"title": "AI Engineer", "company": "Citi", "description": "Python and agents"}
    assert cr.llm_coverage(jd, "   ", llm_factory=None) is None
    assert cr.llm_coverage({"title": "AI Engineer", "company": "Citi", "description": ""}, "resume", llm_factory=None) is None


def test_factory_failure_returns_none(monkeypatch):
    monkeypatch.delenv("RESUME_AGENT_DISABLE_QUESTION_GEN", raising=False)
    def broken(**kw):
        raise RuntimeError("provider down")
    jd = {"title": "AI Engineer", "company": "Citi", "description": "Python and agents"}
    assert cr.llm_coverage(jd, "resume text", llm_factory=broken) is None


def test_get_coverage_uses_llm_and_caches(tmp_path, monkeypatch):
    monkeypatch.delenv("RESUME_AGENT_DISABLE_QUESTION_GEN", raising=False)
    cache = tmp_path / "c.json"
    payload = '[{"requirement": "Build agents with MCP tool integration", "status": "covered", "evidence": "integrated MCP servers for tool use"},' \
              '{"requirement": "Run data-quality checks on inbound feeds", "status": "covered", "evidence": "Ran data-quality checks on inbound listing feeds"},' \
              '{"requirement": "Own the ERP data pipeline", "status": "gap", "evidence": ""}]'
    class FakeLLM:
        def invoke(self, prompt):
            class R:
                content = payload
            return R()
    calls = []
    def factory(**kw):
        calls.append(kw)
        return FakeLLM()
    jd = {"title": "AI Engineer", "company": "Citi", "description": "Python and agents"}
    rows = cr.get_coverage(jd, "resume", llm_factory=factory, cache_path=cache)
    assert rows is not None
    assert len(rows) == 3 and rows[2]["status"] == "gap"
    assert cache.exists()
    calls.clear()
    rows2 = cr.get_coverage(jd, "resume", llm_factory=factory, cache_path=cache)
    assert rows2 == rows and not calls
