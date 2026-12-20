"""Provider failover wrapper for the resume agent's chat model.

Streamlit-free so the CI eval suite can test it without importing the app.
streamlit_app.get_llm() builds the ordered (name, llm) candidates and wraps
them here when more than one key is configured.
"""


class FailoverChat:
    """Ordered LLM candidates; a provider that errors falls through to the next.

    stream(): if a provider raises before yielding any chunk (429, 401, timeout),
    the next candidate takes over. If it fails mid-answer the error propagates,
    since the reader has already seen partial text.
    invoke(): tries each candidate in order until one returns.
    """

    def __init__(self, candidates):
        self._candidates = list(candidates)
        self._primary = self._candidates[0][1]

    def __getattr__(self, item):
        return getattr(self._primary, item)

    def stream(self, messages):
        last = None
        for name, llm in self._candidates:
            produced = False
            try:
                for chunk in llm.stream(messages):
                    produced = True
                    yield chunk
                return
            except Exception as e:
                last = e
                if produced:
                    raise
                print(f"[llm failover] {name} stream failed, trying next: {type(e).__name__}: {e}", flush=True)
        if last is not None:
            raise last
        raise RuntimeError("No LLM provider answered")

    def invoke(self, messages, **kwargs):
        last = None
        for name, llm in self._candidates:
            try:
                return llm.invoke(messages, **kwargs)
            except Exception as e:
                last = e
                print(f"[llm failover] {name} invoke failed, trying next: {type(e).__name__}: {e}", flush=True)
        if last is not None:
            raise last
        raise RuntimeError("No LLM provider answered")
