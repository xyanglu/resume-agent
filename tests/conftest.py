import pytest


@pytest.fixture(autouse=True)
def no_network_question_gen(monkeypatch, tmp_path):
    """Suggested-question generation must never touch the LLM or the real cache
    from the test suite: the smoke tests open JD sessions, so an uncapped path
    would make preflight network-dependent. The real behaviour is exercised live."""
    monkeypatch.setenv("RESUME_AGENT_DISABLE_QUESTION_GEN", "1")
    monkeypatch.setattr(
        "streamlit_app.SUGGEST_CACHE_PATH", tmp_path / "suggested-questions.json"
    )
