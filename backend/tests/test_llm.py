from types import SimpleNamespace

from app.llm import LLMService


def test_llm_service_rate_limit_retry(tmp_settings, monkeypatch):
    tmp_settings.gemini_api_key = "fake-test-key"
    tmp_settings.gemini_max_retries = 3
    tmp_settings.gemini_retry_delay_seconds = 1.0

    # Avoid real sleep in unit test
    sleeps: list[float] = []
    monkeypatch.setattr("app.llm.time.sleep", lambda s: sleeps.append(s))

    attempts = {"count": 0}

    class FakeChatModel:
        def invoke(self, _messages):
            attempts["count"] += 1
            if attempts["count"] < 3:
                raise RuntimeError("429 ResourceExhausted: rate limit exceeded")
            return SimpleNamespace(content="Gemini answered cleanly.")

    llm = LLMService(tmp_settings)
    monkeypatch.setattr(llm, "get_chat_model", lambda **_kwargs: FakeChatModel())

    answer = llm.chat_completion([{"role": "user", "content": "Hello"}])
    assert answer == "Gemini answered cleanly."
    assert attempts["count"] == 3
    assert sleeps == [1.0, 2.0]
