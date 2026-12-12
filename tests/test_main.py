
import runpy
import sys
from pathlib import Path
import pytest
from reviewer.utils import ReviewerError
import reviewer.review as review


MAIN_PATH = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "main.py"
)


def test_main_success(monkeypatch):
    monkeypatch.setattr(review, "run", lambda: 0)

    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(MAIN_PATH), run_name="__main__")

    assert exc.value.code == 0


def test_main_nonzero_exit(monkeypatch):
    monkeypatch.setattr(review, "run", lambda: 5)

    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(MAIN_PATH), run_name="__main__")

    assert exc.value.code == 5


def test_main_reviewer_error(monkeypatch, capsys):
    def fail():
        raise ReviewerError("Something went wrong")

    monkeypatch.setattr(review, "run", fail)

    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(MAIN_PATH), run_name="__main__")

    assert exc.value.code == 1
    assert "ERROR: Something went wrong" in capsys.readouterr().err


def test_main_does_not_catch_unexpected_errors(monkeypatch):
    def fail():
        raise ValueError("Unexpected error")

    monkeypatch.setattr(review, "run", fail)

    with pytest.raises(ValueError, match="Unexpected error"):
        runpy.run_path(str(MAIN_PATH), run_name="__main__")
