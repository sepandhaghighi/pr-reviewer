
import pytest
import requests
from reviewer.utils import ReviewerError, http_request


def test_http_request_success(monkeypatch):
    def mock_request(**kwargs):
        class Response:
            status_code = 200
            content = b'{"ok": true}'

            def raise_for_status(self):
                pass

        return Response()

    monkeypatch.setattr(requests, "request", mock_request)

    status, body = http_request("https://example.com")

    assert status == 200
    assert body == '{"ok": true}'


def test_http_request_default_arguments(monkeypatch):
    captured = {}

    def mock_request(**kwargs):
        captured.update(kwargs)

        class Response:
            status_code = 200
            content = b"OK"

            def raise_for_status(self):
                pass

        return Response()

    monkeypatch.setattr(requests, "request", mock_request)

    http_request("https://example.com")

    assert captured["method"] == "GET"
    assert captured["headers"] == {}
    assert captured["timeout"] == 60
    assert captured["data"] is None


def test_http_request_string_body(monkeypatch):
    captured = {}

    def mock_request(**kwargs):
        captured.update(kwargs)

        class Response:
            status_code = 200
            content = b"OK"

            def raise_for_status(self):
                pass

        return Response()

    monkeypatch.setattr(requests, "request", mock_request)

    http_request("https://example.com", body="hello")

    assert captured["data"] == b"hello"


def test_http_request_bytes_body(monkeypatch):
    captured = {}

    def mock_request(**kwargs):
        captured.update(kwargs)

        class Response:
            status_code = 200
            content = b"OK"

            def raise_for_status(self):
                pass

        return Response()

    monkeypatch.setattr(requests, "request", mock_request)

    http_request("https://example.com", body=b"hello")

    assert captured["data"] == b"hello"


def test_http_request_custom_arguments(monkeypatch):
    captured = {}

    def mock_request(**kwargs):
        captured.update(kwargs)

        class Response:
            status_code = 201
            content = b"Created"

            def raise_for_status(self):
                pass

        return Response()

    monkeypatch.setattr(requests, "request", mock_request)

    status, body = http_request(
        "https://example.com",
        method="POST",
        headers={"Authorization": "Bearer token"},
        body="payload",
        timeout=10,
    )

    assert status == 201
    assert body == "Created"
    assert captured["method"] == "POST"
    assert captured["headers"]["Authorization"] == "Bearer token"
    assert captured["timeout"] == 10


def test_http_request_decodes_invalid_utf8(monkeypatch):
    def mock_request(**kwargs):
        class Response:
            status_code = 200
            content = b"\xff"

            def raise_for_status(self):
                pass

        return Response()

    monkeypatch.setattr(requests, "request", mock_request)

    _, body = http_request("https://example.com")

    assert body == "\ufffd"


def test_http_request_http_error(monkeypatch):
    response = requests.Response()
    response.status_code = 403
    response._content = b"Forbidden"

    def mock_request(**kwargs):
        raise requests.HTTPError("Forbidden", response=response)

    monkeypatch.setattr(requests, "request", mock_request)

    with pytest.raises(ReviewerError, match="HTTP 403"):
        http_request("https://example.com")


def test_http_request_http_error_without_response(monkeypatch):
    def mock_request(**kwargs):
        raise requests.HTTPError("Failed")

    monkeypatch.setattr(requests, "request", mock_request)

    with pytest.raises(ReviewerError, match="HTTP unknown"):
        http_request("https://example.com")


def test_http_request_network_error(monkeypatch):
    def mock_request(**kwargs):
        raise requests.ConnectionError("Connection failed")

    monkeypatch.setattr(requests, "request", mock_request)

    with pytest.raises(ReviewerError, match="Network error"):
        http_request("https://example.com")


def test_http_request_timeout_error(monkeypatch):
    def mock_request(**kwargs):
        raise requests.Timeout("Timed out")

    monkeypatch.setattr(requests, "request", mock_request)

    with pytest.raises(ReviewerError, match="Network error"):
        http_request("https://example.com")
