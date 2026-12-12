
import json
import sys
import pytest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"

sys.path.insert(0, str(SCRIPTS))

from reviewer.config import (
    AIConfig,
    AppConfig,
    PromptConfig,
    ReviewerConfig,
)


@pytest.fixture
def default_config():
    return AppConfig(
        reviewer=ReviewerConfig(),
        ai=AIConfig(),
        prompt=PromptConfig(),
    )


@pytest.fixture
def config_file(tmp_path):
    def create(content=""):
        path = tmp_path / "config.toml"
        path.write_text(content, encoding="utf-8")
        return str(path)
    return create


@pytest.fixture
def event_file(tmp_path):
    def create(event):
        path = tmp_path / "event.json"
        path.write_text(json.dumps(event), encoding="utf-8")
        return str(path)
    return create


@pytest.fixture
def sample_pr():
    return {
        "title": "Add feature",
        "body": "Feature description",
        "user": {"login": "developer"},
        "head": {
            "ref": "feature-branch",
            "sha": "abcdef123456789",
        },
        "base": {"ref": "main"},
    }


@pytest.fixture
def sample_diff():
    return (
        "diff --git a/src/main.py b/src/main.py\n"
        "index 1234567..abcdefg 100644\n"
        "--- a/src/main.py\n"
        "+++ b/src/main.py\n"
        "@@ -1 +1 @@\n"
        "-old\n"
        "+new\n"
    )
