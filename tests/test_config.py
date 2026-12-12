
import pytest
from reviewer.config import (
    AIConfig,
    PromptConfig,
    ReviewerConfig,
    load_config,
)
from reviewer.utils import ReviewerError


def test_default_config_values(config_file):
    config = load_config(config_file())

    assert config.reviewer.mention == "@pr-reviewer review"
    assert config.reviewer.allowed_users == []
    assert config.reviewer.post_pr_comment is True
    assert config.reviewer.review_event == "COMMENT"
    assert config.reviewer.max_diff_chars == 60000
    assert config.ai.provider == "gemini"
    assert config.ai.model == "gemini-2.5-flash"
    assert config.ai.temperature == 0.1
    assert config.ai.max_tokens == 2048
    assert config.prompt.system == PromptConfig.system


def test_missing_config_file():
    with pytest.raises(ReviewerError, match="Config file not found"):
        load_config("nonexistent.toml")


def test_custom_reviewer_config(config_file):
    config = load_config(config_file("""
[reviewer]
mention = " @review "
allowed_users = ["@Alice", "BOB", "", "  "]
post_pr_comment = false
review_event = "approve"
max_diff_chars = 1000
ignore_patterns = ["*.lock", "dist/*"]
"""))

    assert config.reviewer.mention == "@review"
    assert config.reviewer.allowed_users == ["alice", "bob"]
    assert config.reviewer.post_pr_comment is False
    assert config.reviewer.review_event == "APPROVE"
    assert config.reviewer.max_diff_chars == 1000
    assert config.reviewer.ignore_patterns == ["*.lock", "dist/*"]


@pytest.mark.parametrize(
    "event",
    ["COMMENT", "REQUEST_CHANGES", "APPROVE"],
)
def test_valid_review_events(config_file, event):
    config = load_config(
        config_file(f'[reviewer]\nreview_event = "{event}"')
    )
    assert config.reviewer.review_event == event


def test_invalid_review_event(config_file):
    with pytest.raises(ReviewerError, match="Invalid review_event"):
        load_config(config_file(
            '[reviewer]\nreview_event = "INVALID"'
        ))


@pytest.mark.parametrize(
    "provider",
    ["gemini", "openai", "anthropic", "openrouter"],
)
def test_supported_providers(config_file, provider):
    config = load_config(
        config_file(f'[ai]\nprovider = "{provider}"')
    )
    assert config.ai.provider == provider


def test_provider_is_case_insensitive(config_file):
    config = load_config(config_file('[ai]\nprovider = "OPENAI"'))
    assert config.ai.provider == "openai"


def test_unsupported_provider(config_file):
    with pytest.raises(ReviewerError, match="Unsupported provider"):
        load_config(config_file('[ai]\nprovider = "unknown"'))


@pytest.mark.parametrize("value", [0, -1])
def test_invalid_max_diff_chars(config_file, value):
    with pytest.raises(ReviewerError, match="max_diff_chars"):
        load_config(
            config_file(f"[reviewer]\nmax_diff_chars = {value}")
        )


def test_custom_ai_config(config_file):
    config = load_config(config_file("""
[ai]
provider = "OPENAI"
model = " gpt-test "
temperature = 0.5
max_tokens = 500
api_key_env = " CUSTOM_KEY "
base_url = " https://example.com/// "
"""))

    assert config.ai.provider == "openai"
    assert config.ai.model == "gpt-test"
    assert config.ai.temperature == 0.5
    assert config.ai.max_tokens == 500
    assert config.ai.api_key_env == "CUSTOM_KEY"
    assert config.ai.base_url == " https://example.com///".strip().rstrip("/")


def test_custom_prompt(config_file):
    config = load_config(config_file("""
[prompt]
system = "  Custom instructions  "
"""))
    assert config.prompt.system == "Custom instructions"


def test_empty_prompt_uses_default(config_file):
    config = load_config(config_file('[prompt]\nsystem = "  "'))
    assert config.prompt.system == PromptConfig.system


def test_empty_config_sections(config_file):
    config = load_config(config_file("""
[reviewer]
[ai]
[prompt]
"""))
    assert isinstance(config.reviewer, ReviewerConfig)
    assert isinstance(config.ai, AIConfig)


def test_invalid_toml(config_file):
    with pytest.raises(Exception):
        load_config(config_file("[reviewer"))
