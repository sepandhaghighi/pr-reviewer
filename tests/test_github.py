
import json
import pytest
import reviewer.github as github
from reviewer.github import GitHubClient
from reviewer.utils import ReviewerError


def test_client_initialization():
    client = GitHubClient("token", "owner/repository")

    assert client.token == "token"
    assert client.owner == "owner"
    assert client.repo == "repository"
    assert client.api_base == "https://api.github.com/repos/owner/repository"


def test_missing_token():
    with pytest.raises(ReviewerError, match="Missing GitHub token"):
        GitHubClient("", "owner/repository")


@pytest.mark.parametrize("repo", ["invalid", "", "owner"])
def test_invalid_repository(repo):
    with pytest.raises(ReviewerError, match="Invalid repository"):
        GitHubClient("token", repo)


def test_repository_with_multiple_slashes():
    client = GitHubClient("token", "owner/repo/name")

    assert client.owner == "owner"
    assert client.repo == "repo/name"


def test_headers():
    client = GitHubClient("token", "owner/repo")
    headers = client._headers()

    assert headers["Authorization"] == "Bearer token"
    assert headers["Accept"] == "application/vnd.github+json"
    assert headers["X-GitHub-Api-Version"] == "2022-11-28"
    assert headers["User-Agent"] == "pr-reviewer/0.1"


def test_custom_accept_header():
    client = GitHubClient("token", "owner/repo")

    headers = client._headers("application/vnd.github.v3.diff")

    assert headers["Accept"] == "application/vnd.github.v3.diff"


def test_get_pr(monkeypatch):
    captured = {}

    def mock_http(url, **kwargs):
        captured["url"] = url
        captured.update(kwargs)
        return 200, '{"number": 10}'

    monkeypatch.setattr(github, "http_request", mock_http)

    client = GitHubClient("token", "owner/repo")
    result = client.get_pr(10)

    assert result == {"number": 10}
    assert captured["url"].endswith("/pulls/10")
    assert captured["headers"]["Authorization"] == "Bearer token"


def test_get_pr_diff(monkeypatch):
    captured = {}

    def mock_http(url, **kwargs):
        captured.update(kwargs)
        return 200, "diff content"

    monkeypatch.setattr(github, "http_request", mock_http)

    client = GitHubClient("token", "owner/repo")
    result = client.get_pr_diff(10)

    assert result == "diff content"
    assert captured["headers"]["Accept"] == "application/vnd.github.v3.diff"


def test_react_comment(monkeypatch):
    captured = {}

    def mock_http(url, **kwargs):
        captured["url"] = url
        captured.update(kwargs)
        return 200, "{}"

    monkeypatch.setattr(github, "http_request", mock_http)

    client = GitHubClient("token", "owner/repo")
    client.react_comment(123)

    assert captured["url"].endswith("/issues/comments/123/reactions")
    assert captured["method"] == "POST"
    assert json.loads(captured["body"]) == {"content": "eyes"}


def test_react_comment_custom_reaction(monkeypatch):
    captured = {}

    def mock_http(url, **kwargs):
        captured.update(kwargs)
        return 200, "{}"

    monkeypatch.setattr(github, "http_request", mock_http)

    client = GitHubClient("token", "owner/repo")
    client.react_comment(123, "rocket")

    assert json.loads(captured["body"]) == {"content": "rocket"}


def test_react_comment_swallows_reviewer_error(monkeypatch):
    def mock_http(*args, **kwargs):
        raise ReviewerError("API error")

    monkeypatch.setattr(github, "http_request", mock_http)

    client = GitHubClient("token", "owner/repo")

    client.react_comment(123)


def test_react_comment_does_not_swallow_other_errors(monkeypatch):
    def mock_http(*args, **kwargs):
        raise ValueError("Unexpected")

    monkeypatch.setattr(github, "http_request", mock_http)

    client = GitHubClient("token", "owner/repo")

    with pytest.raises(ValueError):
        client.react_comment(123)


def test_post_review(monkeypatch):
    captured = {}

    def mock_http(url, **kwargs):
        captured["url"] = url
        captured.update(kwargs)
        return 200, "{}"

    monkeypatch.setattr(github, "http_request", mock_http)

    client = GitHubClient("token", "owner/repo")
    client.post_review(10, "sha123", "Review body", "APPROVE")

    assert captured["url"].endswith("/pulls/10/reviews")
    assert captured["method"] == "POST"
    assert json.loads(captured["body"]) == {
        "commit_id": "sha123",
        "body": "Review body",
        "event": "APPROVE",
    }


def test_post_comment(monkeypatch):
    captured = {}

    def mock_http(url, **kwargs):
        captured["url"] = url
        captured.update(kwargs)
        return 200, "{}"

    monkeypatch.setattr(github, "http_request", mock_http)

    client = GitHubClient("token", "owner/repo")
    client.post_comment(10, "Hello")

    assert captured["url"].endswith("/issues/10/comments")
    assert captured["method"] == "POST"
    assert json.loads(captured["body"]) == {"body": "Hello"}
