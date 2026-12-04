import pytest


@pytest.fixture(autouse=True)
def no_network_question_gen(monkeypatch, tmp_path):
    """Suggested-question generation must never touch the LLM or the real cache
    from the test suite: a live call makes preflight network-dependent. The real
    generation path is exercised manually against a live JD (Dec 4 2026)."""
    monkeypatch.setenv("RESUME_AGENT_DISABLE_QUESTION_GEN", "1")
    monkeypatch.setattr(
        "suggested_questions.DEFAULT_CACHE_PATH", tmp_path / "suggested-questions.json"
    )
