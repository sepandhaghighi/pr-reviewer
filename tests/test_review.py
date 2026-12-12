
import json
from types import SimpleNamespace
import pytest
import reviewer.review as review
from reviewer.config import (
    AIConfig,
    AppConfig,
    PromptConfig,
    ReviewerConfig,
)
from reviewer.utils import ReviewerError


def test_filter_diff_empty():
    assert review.filter_diff("", [], 100) == ("", False)
    assert review.filter_diff("   ", [], 100) == ("", False)


def test_filter_diff_keeps_all_files(sample_diff):
    result, truncated = review.filter_diff(sample_diff, [], 10000)

    assert result == sample_diff
    assert truncated is False


def test_filter_diff_ignores_file(sample_diff):
    result, truncated = review.filter_diff(
        sample_diff,
        ["main.py"],
        10000,
    )

    assert result == ""
    assert truncated is False


def test_filter_diff_ignores_path_pattern():
    diff = (
        "diff --git a/dist/file.js b/dist/file.js\n"
        "+ignored\n"
        "diff --git a/src/main.py b/src/main.py\n"
        "+kept\n"
    )

    result, _ = review.filter_diff(diff, ["dist/*"], 10000)

    assert "dist/file.js" not in result
    assert "src/main.py" in result


def test_filter_diff_ignores_basename():
    diff = (
        "diff --git a/src/package.lock b/src/package.lock\n"
        "+ignored\n"
    )

    result, _ = review.filter_diff(diff, ["package.lock"], 10000)

    assert result == ""


def test_filter_diff_multiple_patterns():
    diff = (
        "diff --git a/a.lock b/a.lock\n"
        "+ignored\n"
        "diff --git a/b.py b/b.py\n"
        "+kept\n"
    )

    result, _ = review.filter_diff(
        diff,
        ["*.lock", "*.json"],
        10000,
    )

    assert "a.lock" not in result
    assert "b.py" in result


def test_filter_diff_truncates():
    diff = "diff --git a/a.py b/a.py\n" + ("x" * 100)

    result, truncated = review.filter_diff(diff, [], 30)

    assert truncated is True
    assert len(result) > 30
    assert result.startswith("diff --git")
    assert "[Diff truncated due to max_diff_chars limit]" in result


def test_filter_diff_exact_limit():
    diff = "diff --git a/a.py b/a.py\n+hello\n"

    result, truncated = review.filter_diff(diff, [], len(diff))

    assert result == diff
    assert truncated is False


def test_filter_diff_unrecognized_header():
    diff = "Some arbitrary diff content\n+hello\n"

    result, _ = review.filter_diff(diff, ["*.txt"], 1000)

    assert result == diff


def test_build_prompt(sample_pr, sample_diff):
    result = review.build_prompt(
        sample_pr,
        sample_diff,
        "",
        False,
    )

    assert "# Pull Request: Add feature" in result
    assert "**Author:** @developer" in result
    assert "feature-branch" in result
    assert "main" in result
    assert "Diff Truncated:** No" in result
    assert "Feature description" in result
    assert sample_diff in result
    assert "Extra Instructions From Comment" not in result


def test_build_prompt_with_extra_note(sample_pr, sample_diff):
    result = review.build_prompt(
        sample_pr,
        sample_diff,
        "Please check security",
        False,
    )

    assert "Extra Instructions From Comment" in result
    assert "Please check security" in result


def test_build_prompt_truncated(sample_pr, sample_diff):
    result = review.build_prompt(
        sample_pr,
        sample_diff,
        "",
        True,
    )

    assert "Diff Truncated:** Yes" in result


def test_build_prompt_missing_fields():
    result = review.build_prompt(
        {},
        "diff",
        "",
        False,
    )

    assert "# Pull Request:" in result
    assert "@unknown" in result
    assert "(No description provided)" in result


def test_build_prompt_empty_description(sample_diff):
    result = review.build_prompt(
        {
            "title": "Test",
            "body": "   ",
            "user": {},
            "head": {},
            "base": {},
        },
        sample_diff,
        "",
        False,
    )

    assert "(No description provided)" in result


def test_build_prompt_missing_nested_fields():
    result = review.build_prompt(
        {
            "title": "Test",
            "user": None,
            "head": None,
            "base": None,
        },
        "",
        "",
        False,
    )

    assert "@unknown" in result


def create_config(
    allowed_users=None,
    post_pr_comment=True,
    ignore_patterns=None,
    max_diff_chars=60000,
    review_event="COMMENT",
):
    return AppConfig(
        reviewer=ReviewerConfig(
            allowed_users=allowed_users or ["alice"],
            post_pr_comment=post_pr_comment,
            ignore_patterns=ignore_patterns or [],
            max_diff_chars=max_diff_chars,
            review_event=review_event,
        ),
        ai=AIConfig(),
        prompt=PromptConfig(),
    )


def create_event(
    body="@pr-reviewer review",
    author="alice",
    pull_request=True,
    comment_id=123,
    pr_number=10,
):
    issue = {"number": pr_number}

    if pull_request:
        issue["pull_request"] = {"url": "https://example.com"}

    return {
        "issue": issue,
        "comment": {
            "id": comment_id,
            "body": body,
            "user": {"login": author},
        },
    }


def setup_review(monkeypatch, event_file, event=None, config=None):
    if event is None:
        event = create_event()

    path = event_file(event)

    monkeypatch.setenv("GITHUB_EVENT_PATH", path)
    monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
    monkeypatch.setenv("BOT_GITHUB_TOKEN", "token")
    monkeypatch.setenv("PR_REVIEWER_CONFIG", "config.toml")

    monkeypatch.setattr(
        review,
        "load_config",
        lambda path: config or create_config(),
    )

    return path


def test_run_missing_event_path(monkeypatch):
    monkeypatch.delenv("GITHUB_EVENT_PATH", raising=False)

    with pytest.raises(ReviewerError, match="GITHUB_EVENT_PATH"):
        review.run()


def test_run_nonexistent_event_file(monkeypatch):
    monkeypatch.setenv("GITHUB_EVENT_PATH", "/nonexistent/event.json")

    with pytest.raises(ReviewerError, match="GITHUB_EVENT_PATH"):
        review.run()


def test_run_invalid_event_json(monkeypatch, event_file):
    path = event_file({})
    with open(path, "w", encoding="utf-8") as file:
        file.write("{invalid json")

    monkeypatch.setenv("GITHUB_EVENT_PATH", path)

    with pytest.raises(json.JSONDecodeError):
        review.run()


def test_run_non_pull_request_comment(monkeypatch, event_file, capsys):
    setup_review(
        monkeypatch,
        event_file,
        create_event(pull_request=False),
    )

    assert review.run() == 0
    assert "Not a pull request comment" in capsys.readouterr().out


def test_run_missing_issue(monkeypatch, event_file, capsys):
    setup_review(monkeypatch, event_file, {"comment": {}})

    assert review.run() == 0
    assert "Not a pull request comment" in capsys.readouterr().out


def test_run_unauthorized_user(monkeypatch, event_file, capsys):
    setup_review(
        monkeypatch,
        event_file,
        create_event(author="bob"),
    )

    assert review.run() == 0
    assert "not permitted" in capsys.readouterr().out


def test_run_authorization_is_case_insensitive(
    monkeypatch,
    event_file,
    sample_pr,
    sample_diff,
):
    setup_review(
        monkeypatch,
        event_file,
        create_event(author="ALICE"),
    )

    calls = []

    class FakeGitHub:
        def react_comment(self, *args):
            pass

        def get_pr(self, number):
            return sample_pr

        def get_pr_diff(self, number):
            return sample_diff

        def post_comment(self, *args):
            calls.append(args)

    monkeypatch.setattr(
        review,
        "GitHubClient",
        lambda **kwargs: FakeGitHub(),
    )
    monkeypatch.setattr(review, "call_llm", lambda *args: "OK")

    assert review.run() == 0
    assert len(calls) == 1


def test_run_missing_trigger(monkeypatch, event_file, capsys):
    setup_review(
        monkeypatch,
        event_file,
        create_event(body="Please review this"),
    )

    assert review.run() == 0
    assert "Trigger" in capsys.readouterr().out


def test_run_missing_head_sha(monkeypatch, event_file):
    setup_review(monkeypatch, event_file)

    class FakeGitHub:
        def react_comment(self, *args):
            pass

        def get_pr(self, number):
            return {"head": {"sha": ""}}

    monkeypatch.setattr(
        review,
        "GitHubClient",
        lambda **kwargs: FakeGitHub(),
    )

    with pytest.raises(ReviewerError, match="Unable to read head SHA"):
        review.run()


def test_run_empty_diff_posts_comment(monkeypatch, event_file):
    setup_review(monkeypatch, event_file)

    calls = []

    class FakeGitHub:
        def react_comment(self, *args):
            calls.append(("react", args))

        def get_pr(self, number):
            return {"head": {"sha": "abcdef123456"}}

        def get_pr_diff(self, number):
            return ""

        def post_comment(self, *args):
            calls.append(("comment", args))

        def post_review(self, *args):
            calls.append(("review", args))

    monkeypatch.setattr(
        review,
        "GitHubClient",
        lambda **kwargs: FakeGitHub(),
    )

    assert review.run() == 0

    assert calls[0] == ("react", (123, "eyes"))
    assert calls[1][0] == "comment"
    assert "No non-ignored diff changes" in calls[1][1][1]
    assert not any(call[0] == "review" for call in calls)


def test_run_empty_diff_posts_review(monkeypatch, event_file):
    setup_review(
        monkeypatch,
        event_file,
        config=create_config(post_pr_comment=False),
    )

    calls = []

    class FakeGitHub:
        def react_comment(self, *args):
            pass

        def get_pr(self, number):
            return {"head": {"sha": "abcdef123456"}}

        def get_pr_diff(self, number):
            return ""

        def post_comment(self, *args):
            calls.append(("comment", args))

        def post_review(self, *args):
            calls.append(("review", args))

    monkeypatch.setattr(
        review,
        "GitHubClient",
        lambda **kwargs: FakeGitHub(),
    )

    assert review.run() == 0

    assert calls[0][0] == "review"
    assert calls[0][1][1] == "abcdef123456"
    assert calls[0][1][3] == "COMMENT"


def test_run_success_posts_comment(
    monkeypatch,
    event_file,
    sample_pr,
    sample_diff,
    capsys,
):
    setup_review(
        monkeypatch,
        event_file,
        create_event(body="@pr-reviewer review Check security"),
    )

    calls = []

    class FakeGitHub:
        def react_comment(self, *args):
            calls.append(("react", args))

        def get_pr(self, number):
            return sample_pr

        def get_pr_diff(self, number):
            return sample_diff

        def post_comment(self, *args):
            calls.append(("comment", args))

        def post_review(self, *args):
            calls.append(("review", args))

    monkeypatch.setattr(
        review,
        "GitHubClient",
        lambda **kwargs: FakeGitHub(),
    )

    monkeypatch.setattr(
        review,
        "call_llm",
        lambda *args: "Found a potential bug.",
    )

    assert review.run() == 0

    assert calls[0] == ("react", (123, "eyes"))
    assert calls[1][0] == "comment"

    body = calls[1][1][1]
    assert "Found a potential bug." in body
    assert "Requested by @alice" in body
    assert "abcdef1" in body
    assert "read-only code mode" in body

    assert "Reviewed PR #10" in capsys.readouterr().out


def test_run_success_posts_review(
    monkeypatch,
    event_file,
    sample_pr,
    sample_diff,
):
    setup_review(
        monkeypatch,
        event_file,
        config=create_config(
            post_pr_comment=False,
            review_event="REQUEST_CHANGES",
        ),
    )

    calls = []

    class FakeGitHub:
        def react_comment(self, *args):
            pass

        def get_pr(self, number):
            return sample_pr

        def get_pr_diff(self, number):
            return sample_diff

        def post_comment(self, *args):
            calls.append(("comment", args))

        def post_review(self, *args):
            calls.append(("review", args))

    monkeypatch.setattr(
        review,
        "GitHubClient",
        lambda **kwargs: FakeGitHub(),
    )

    monkeypatch.setattr(
        review,
        "call_llm",
        lambda *args: "Needs changes.",
    )

    assert review.run() == 0

    assert calls[0][0] == "review"
    assert calls[0][1][0] == 10
    assert calls[0][1][1] == "abcdef123456789"
    assert "Needs changes." in calls[0][1][2]
    assert calls[0][1][3] == "REQUEST_CHANGES"


def test_run_without_comment_id(
    monkeypatch,
    event_file,
    sample_pr,
    sample_diff,
):
    setup_review(
        monkeypatch,
        event_file,
        create_event(comment_id=0),
    )

    calls = []

    class FakeGitHub:
        def react_comment(self, *args):
            calls.append("react")

        def get_pr(self, number):
            return sample_pr

        def get_pr_diff(self, number):
            return sample_diff

        def post_comment(self, *args):
            calls.append("comment")

    monkeypatch.setattr(
        review,
        "GitHubClient",
        lambda **kwargs: FakeGitHub(),
    )

    monkeypatch.setattr(
        review,
        "call_llm",
        lambda *args: "Review result",
    )

    assert review.run() == 0
    assert "react" not in calls
    assert "comment" in calls


def test_run_uses_github_token_fallback(
    monkeypatch,
    event_file,
    sample_pr,
    sample_diff,
):
    setup_review(monkeypatch, event_file)

    monkeypatch.delenv("BOT_GITHUB_TOKEN")

    captured = {}

    class FakeGitHub:
        def __init__(self, token, repo):
            captured["token"] = token

        def react_comment(self, *args):
            pass

        def get_pr(self, number):
            return sample_pr

        def get_pr_diff(self, number):
            return sample_diff

        def post_comment(self, *args):
            pass

    monkeypatch.setenv("GITHUB_TOKEN", "fallback-token")

    monkeypatch.setattr(review, "GitHubClient", FakeGitHub)
    monkeypatch.setattr(review, "call_llm", lambda *args: "OK")

    assert review.run() == 0
    assert captured["token"] == "fallback-token"


def test_run_uses_empty_token_when_both_missing(
    monkeypatch,
    event_file,
):
    setup_review(monkeypatch, event_file)
    monkeypatch.delenv("BOT_GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)

    class FakeGitHub:
        def __init__(self, token, repo):
            assert token == ""
            raise ReviewerError("Missing GitHub token")

    monkeypatch.setattr(review, "GitHubClient", FakeGitHub)

    with pytest.raises(ReviewerError, match="Missing GitHub token"):
        review.run()


def test_run_filters_ignored_files(
    monkeypatch,
    event_file,
    sample_pr,
):
    diff = (
        "diff --git a/package.lock b/package.lock\n"
        "+ignored\n"
    )

    setup_review(
        monkeypatch,
        event_file,
        config=create_config(ignore_patterns=["*.lock"]),
    )

    calls = []

    class FakeGitHub:
        def react_comment(self, *args):
            pass

        def get_pr(self, number):
            return sample_pr

        def get_pr_diff(self, number):
            return diff

        def post_comment(self, *args):
            calls.append(args)

    monkeypatch.setattr(
        review,
        "GitHubClient",
        lambda **kwargs: FakeGitHub(),
    )

    assert review.run() == 0
    assert "No non-ignored diff changes" in calls[0][1]


def test_run_passes_extra_note_to_prompt(
    monkeypatch,
    event_file,
    sample_pr,
    sample_diff,
):
    setup_review(
        monkeypatch,
        event_file,
        create_event(body="@pr-reviewer review Check SQL injection"),
    )

    captured = {}

    class FakeGitHub:
        def react_comment(self, *args):
            pass

        def get_pr(self, number):
            return sample_pr

        def get_pr_diff(self, number):
            return sample_diff

        def post_comment(self, *args):
            pass

    def fake_build_prompt(pr, diff, note, truncated):
        captured["note"] = note
        return "prompt"

    monkeypatch.setattr(
        review,
        "GitHubClient",
        lambda **kwargs: FakeGitHub(),
    )
    monkeypatch.setattr(review, "build_prompt", fake_build_prompt)
    monkeypatch.setattr(review, "call_llm", lambda *args: "OK")

    assert review.run() == 0
    assert captured["note"] == "Check SQL injection"


def test_run_passes_config_to_llm(
    monkeypatch,
    event_file,
    sample_pr,
    sample_diff,
):
    config = create_config()
    setup_review(monkeypatch, event_file, config=config)

    captured = {}

    class FakeGitHub:
        def react_comment(self, *args):
            pass

        def get_pr(self, number):
            return sample_pr

        def get_pr_diff(self, number):
            return sample_diff

        def post_comment(self, *args):
            pass

    def fake_llm(ai, system, prompt):
        captured["ai"] = ai
        captured["system"] = system
        captured["prompt"] = prompt
        return "OK"

    monkeypatch.setattr(
        review,
        "GitHubClient",
        lambda **kwargs: FakeGitHub(),
    )
    monkeypatch.setattr(review, "call_llm", fake_llm)

    assert review.run() == 0

    assert captured["ai"] is config.ai
    assert captured["system"] == config.prompt.system


def test_run_llm_error_propagates(
    monkeypatch,
    event_file,
    sample_pr,
    sample_diff,
):
    setup_review(monkeypatch, event_file)

    class FakeGitHub:
        def react_comment(self, *args):
            pass

        def get_pr(self, number):
            return sample_pr

        def get_pr_diff(self, number):
            return sample_diff

    monkeypatch.setattr(
        review,
        "GitHubClient",
        lambda **kwargs: FakeGitHub(),
    )

    def fail_llm(*args):
        raise ReviewerError("AI provider failed")

    monkeypatch.setattr(review, "call_llm", fail_llm)

    with pytest.raises(ReviewerError, match="AI provider failed"):
        review.run()
