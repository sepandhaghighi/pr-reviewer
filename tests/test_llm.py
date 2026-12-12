
import json
import pytest
import reviewer.llm as llm
from reviewer.config import AIConfig
from reviewer.utils import ReviewerError


@pytest.fixture
def ai_config():
    return AIConfig(
        provider="gemini",
        model="test-model",
        temperature=0.2,
        max_tokens=100,
        api_key_env="TEST_AI_KEY",
    )


def test_missing_api_key(ai_config, monkeypatch):
    monkeypatch.delenv("TEST_AI_KEY", raising=False)

    with pytest.raises(ReviewerError, match="TEST_AI_KEY"):
        llm.call_llm(ai_config, "system", "user")


def test_gemini_success(ai_config, monkeypatch):
    monkeypatch.setenv("TEST_AI_KEY", "secret")
    captured = {}

    def mock_http(url, **kwargs):
        captured["url"] = url
        captured.update(kwargs)
        return 200, json.dumps({
            "candidates": [{
                "content": {
                    "parts": [{"text": " Review result "}]
                }
            }]
        })

    monkeypatch.setattr(llm, "http_request", mock_http)

    result = llm.call_llm(ai_config, "system", "user")

    assert result == "Review result"
    assert "models/test-model:generateContent" in captured["url"]
    assert "key=secret" in captured["url"]

    payload = json.loads(captured["body"])
    assert payload["systemInstruction"]["parts"][0]["text"] == "system"
    assert payload["contents"][0]["parts"][0]["text"] == "user"
    assert payload["generationConfig"]["temperature"] == 0.2
    assert payload["generationConfig"]["maxOutputTokens"] == 100


def test_gemini_model_path_not_duplicated(ai_config, monkeypatch):
    monkeypatch.setenv("TEST_AI_KEY", "secret")
    ai_config = AIConfig(model="models/custom-model")

    captured = {}

    def mock_http(url, **kwargs):
        captured["url"] = url
        return 200, json.dumps({
            "candidates": [{
                "content": {"parts": [{"text": "OK"}]}
            }]
        })

    monkeypatch.setattr(llm, "http_request", mock_http)

    llm.call_llm(ai_config, "system", "user")

    assert "/models/custom-model:generateContent" in captured["url"]
    assert "/models/models/" not in captured["url"]


def test_gemini_custom_base_url(ai_config, monkeypatch):
    monkeypatch.setenv("TEST_AI_KEY", "secret")
    ai_config = AIConfig(base_url="https://custom.example/v1")

    captured = {}

    def mock_http(url, **kwargs):
        captured["url"] = url
        return 200, json.dumps({
            "candidates": [{
                "content": {"parts": [{"text": "OK"}]}
            }]
        })

    monkeypatch.setattr(llm, "http_request", mock_http)

    llm.call_llm(ai_config, "system", "user")

    assert captured["url"].startswith("https://custom.example/v1/")


def test_gemini_api_key_is_url_encoded(ai_config, monkeypatch):
    monkeypatch.setenv("TEST_AI_KEY", "secret key&value")

    captured = {}

    def mock_http(url, **kwargs):
        captured["url"] = url
        return 200, json.dumps({
            "candidates": [{
                "content": {"parts": [{"text": "OK"}]}
            }]
        })

    monkeypatch.setattr(llm, "http_request", mock_http)

    llm.call_llm(ai_config, "system", "user")

    assert "secret%20key%26value" in captured["url"]


def test_gemini_no_candidates(ai_config, monkeypatch):
    monkeypatch.setenv("TEST_AI_KEY", "secret")

    monkeypatch.setattr(
        llm,
        "http_request",
        lambda *a, **k: (200, '{"candidates": []}'),
    )

    with pytest.raises(ReviewerError, match="no candidates"):
        llm.call_llm(ai_config, "system", "user")


def test_gemini_empty_text(ai_config, monkeypatch):
    monkeypatch.setenv("TEST_AI_KEY", "secret")

    monkeypatch.setattr(
        llm,
        "http_request",
        lambda *a, **k: (
            200,
            '{"candidates": [{"content": {"parts": [{"text": " "}]}}]}',
        ),
    )

    with pytest.raises(ReviewerError, match="empty text"):
        llm.call_llm(ai_config, "system", "user")


def test_gemini_ignores_non_dict_parts(ai_config, monkeypatch):
    monkeypatch.setenv("TEST_AI_KEY", "secret")

    monkeypatch.setattr(
        llm,
        "http_request",
        lambda *a, **k: (
            200,
            '{"candidates": [{"content": {"parts": [null, {"text": "OK"}]}}]}',
        ),
    )

    assert llm.call_llm(ai_config, "system", "user") == "OK"


def test_anthropic_success(monkeypatch):
    monkeypatch.setenv("TEST_AI_KEY", "secret")
    ai = AIConfig(provider="anthropic", api_key_env="TEST_AI_KEY")
    captured = {}

    def mock_http(url, **kwargs):
        captured["url"] = url
        captured.update(kwargs)
        return 200, json.dumps({
            "content": [
                {"type": "text", "text": "Review "},
                {"type": "image", "text": "ignored"},
                {"type": "text", "text": "result"},
            ]
        })

    monkeypatch.setattr(llm, "http_request", mock_http)

    result = llm.call_llm(ai, "system", "user")

    assert result == "Review result"
    assert captured["url"] == "https://api.anthropic.com/v1/messages"
    assert captured["headers"]["x-api-key"] == "secret"
    assert captured["headers"]["anthropic-version"] == "2023-06-01"

    payload = json.loads(captured["body"])
    assert payload["model"] == ai.model
    assert payload["system"] == "system"
    assert payload["messages"][0]["content"] == "user"


def test_anthropic_custom_base_url(monkeypatch):
    monkeypatch.setenv("TEST_AI_KEY", "secret")
    ai = AIConfig(
        provider="anthropic",
        base_url="https://custom.example",
        api_key_env="TEST_AI_KEY",
    )

    captured = {}

    def mock_http(url, **kwargs):
        captured["url"] = url
        return 200, '{"content": [{"type": "text", "text": "OK"}]}'

    monkeypatch.setattr(llm, "http_request", mock_http)

    llm.call_llm(ai, "system", "user")

    assert captured["url"] == "https://custom.example/v1/messages"


def test_anthropic_empty_content(monkeypatch):
    monkeypatch.setenv("TEST_AI_KEY", "secret")
    ai = AIConfig(provider="anthropic", api_key_env="TEST_AI_KEY")

    monkeypatch.setattr(
        llm,
        "http_request",
        lambda *a, **k: (200, '{"content": []}'),
    )

    with pytest.raises(ReviewerError, match="Anthropic returned empty text"):
        llm.call_llm(ai, "system", "user")


@pytest.mark.parametrize("provider", ["openai", "openrouter"])
def test_openai_compatible_success(monkeypatch, provider):
    monkeypatch.setenv("TEST_AI_KEY", "secret")
    ai = AIConfig(provider=provider, api_key_env="TEST_AI_KEY")
    captured = {}

    def mock_http(url, **kwargs):
        captured["url"] = url
        captured.update(kwargs)
        return 200, json.dumps({
            "choices": [{
                "message": {"content": " Review result "}
            }]
        })

    monkeypatch.setattr(llm, "http_request", mock_http)

    result = llm.call_llm(ai, "system", "user")

    assert result == "Review result"
    assert captured["url"].endswith("/chat/completions")
    assert captured["headers"]["Authorization"] == "Bearer secret"

    payload = json.loads(captured["body"])
    assert payload["messages"] == [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "user"},
    ]


def test_openai_default_url(monkeypatch):
    monkeypatch.setenv("TEST_AI_KEY", "secret")
    ai = AIConfig(provider="openai", api_key_env="TEST_AI_KEY")
    captured = {}

    def mock_http(url, **kwargs):
        captured["url"] = url
        return 200, '{"choices": [{"message": {"content": "OK"}}]}'

    monkeypatch.setattr(llm, "http_request", mock_http)

    llm.call_llm(ai, "system", "user")

    assert captured["url"] == "https://api.openai.com/v1/chat/completions"


def test_openrouter_default_url(monkeypatch):
    monkeypatch.setenv("TEST_AI_KEY", "secret")
    ai = AIConfig(provider="openrouter", api_key_env="TEST_AI_KEY")
    captured = {}

    def mock_http(url, **kwargs):
        captured["url"] = url
        return 200, '{"choices": [{"message": {"content": "OK"}}]}'

    monkeypatch.setattr(llm, "http_request", mock_http)

    llm.call_llm(ai, "system", "user")

    assert captured["url"] == "https://openrouter.ai/api/v1/chat/completions"


def test_openrouter_headers(monkeypatch):
    monkeypatch.setenv("TEST_AI_KEY", "secret")
    monkeypatch.setenv("GITHUB_SERVER_URL", "https://github.example")
    monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")

    ai = AIConfig(provider="openrouter", api_key_env="TEST_AI_KEY")
    captured = {}

    def mock_http(url, **kwargs):
        captured.update(kwargs)
        return 200, '{"choices": [{"message": {"content": "OK"}}]}'

    monkeypatch.setattr(llm, "http_request", mock_http)

    llm.call_llm(ai, "system", "user")

    assert captured["headers"]["HTTP-Referer"] == "https://github.example"
    assert captured["headers"]["X-Title"] == "owner/repo"


def test_openrouter_default_headers(monkeypatch):
    monkeypatch.setenv("TEST_AI_KEY", "secret")
    monkeypatch.delenv("GITHUB_SERVER_URL", raising=False)
    monkeypatch.delenv("GITHUB_REPOSITORY", raising=False)

    ai = AIConfig(provider="openrouter", api_key_env="TEST_AI_KEY")
    captured = {}

    def mock_http(url, **kwargs):
        captured.update(kwargs)
        return 200, '{"choices": [{"message": {"content": "OK"}}]}'

    monkeypatch.setattr(llm, "http_request", mock_http)

    llm.call_llm(ai, "system", "user")

    assert captured["headers"]["HTTP-Referer"] == "https://github.com"
    assert captured["headers"]["X-Title"] == "pr-reviewer"


def test_openai_no_choices(monkeypatch):
    monkeypatch.setenv("TEST_AI_KEY", "secret")
    ai = AIConfig(provider="openai", api_key_env="TEST_AI_KEY")

    monkeypatch.setattr(
        llm,
        "http_request",
        lambda *a, **k: (200, '{"choices": []}'),
    )

    with pytest.raises(ReviewerError, match="openai returned no choices"):
        llm.call_llm(ai, "system", "user")


def test_openai_empty_content(monkeypatch):
    monkeypatch.setenv("TEST_AI_KEY", "secret")
    ai = AIConfig(provider="openai", api_key_env="TEST_AI_KEY")

    monkeypatch.setattr(
        llm,
        "http_request",
        lambda *a, **k: (
            200,
            '{"choices": [{"message": {"content": " "}}]}',
        ),
    )

    with pytest.raises(ReviewerError, match="openai returned empty text"):
        llm.call_llm(ai, "system", "user")


def test_openrouter_empty_content(monkeypatch):
    monkeypatch.setenv("TEST_AI_KEY", "secret")
    ai = AIConfig(provider="openrouter", api_key_env="TEST_AI_KEY")

    monkeypatch.setattr(
        llm,
        "http_request",
        lambda *a, **k: (
            200,
            '{"choices": [{"message": {"content": ""}}]}',
        ),
    )

    with pytest.raises(ReviewerError, match="openrouter returned empty text"):
        llm.call_llm(ai, "system", "user")
