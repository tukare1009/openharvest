"""Nothing that looks like a key or a contact detail is tracked in git.

This is a last line of defence: it runs on tracked files, so it catches a
mistake before a merge, not before a push. Keys belong in ``.env`` only.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
TOKEN = re.compile(
    r"\b[0-9a-fA-F]{32,}\b"  # hex keys and hashes
    r"|\b[A-Za-z0-9_\-]{20,}\.[A-Za-z0-9_\-]{20,}\b"  # dotted tokens
    r"|\b(?:sk|pk|ghp|gho|ghs|github_pat|xox[abp])[-_][A-Za-z0-9_\-]{16,}"  # prefixed keys
    r"|\bAKIA[0-9A-Z]{16}\b"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----"
)
EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
ALLOWED_EMAIL_HOSTS = ("example.com", "example.org")
SKIP_SUFFIXES = (".lock", ".png", ".jpg", ".woff2")


def tracked_files() -> list[Path]:
    try:
        out = subprocess.run(
            ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    return [ROOT / line for line in out.splitlines() if not line.endswith(SKIP_SUFFIXES)]


def test_no_secrets_or_contact_details_are_tracked():
    found = []
    for path in tracked_files():
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for n, line in enumerate(text.splitlines(), 1):
            if TOKEN.search(line):
                found.append(f"{path.relative_to(ROOT)}:{n}: looks like a key")
            for m in EMAIL.finditer(line):
                if not m.group().endswith(ALLOWED_EMAIL_HOSTS):
                    found.append(f"{path.relative_to(ROOT)}:{n}: email address")
    assert not found, "\n".join(found)


def test_env_and_data_are_ignored():
    ignore = (ROOT / ".gitignore").read_text(encoding="utf-8").split()
    assert ".env" in ignore and any(line.rstrip("/") == "data" for line in ignore)
