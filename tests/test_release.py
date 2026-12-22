"""The release workflow makes the GitHub Release from the CHANGELOG section of the tagged
version (.github/release-notes.awk): that section must exist before the tag is pushed."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def notes(version: str) -> str:
    return subprocess.run(["awk", "-v", f"v={version}", "-f", str(ROOT / ".github" / "release-notes.awk"),
                           str(ROOT / "CHANGELOG.md")], capture_output=True, text=True, check=True).stdout


@pytest.mark.skipif(shutil.which("awk") is None, reason="awk not installed")
def test_the_current_version_has_release_notes():
    version = re.search(r'^version = "([^"]+)"', (ROOT / "pyproject.toml").read_text(), re.M).group(1)
    text = notes(version)
    assert text.strip(), f"CHANGELOG.md has no '## {version}' section: the GitHub Release would fail"
    assert "\n## " not in text  # stops at the next version


@pytest.mark.skipif(shutil.which("awk") is None, reason="awk not installed")
def test_an_unknown_version_has_none():
    assert notes("99.0.0") == ""


@pytest.mark.skipif(not shutil.which("awk") or not shutil.which("git"), reason="needs awk and git")
def test_weekly_draft_starts_at_full_tag_and_preserves_upgrade_notes(tmp_path):
    import sys

    def git(*args):
        subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.org", *args],
                       cwd=tmp_path, check=True)

    git("init", "-q")
    git("commit", "--allow-empty", "-m", "Already released")
    git("tag", "v1.2.0")
    git("commit", "--allow-empty", "-m", "Merge pull request #42 from owner/topic",
        "-m", "Fix usage counts\n\nDetails")
    git("tag", "v1.2")
    git("commit", "--allow-empty", "-m", "Update guide (#43)")
    (tmp_path / ".github").mkdir()
    shutil.copy(ROOT / ".github/release-notes.awk", tmp_path / ".github")
    (tmp_path / "CHANGELOG.md").write_text("## Unreleased\nUpgrade first\n## 1.2.0\nOld notes\n")
    draft = subprocess.check_output([sys.executable, str(ROOT / "tools/weekly.py")], cwd=tmp_path, text=True)
    assert draft == ("## Unreleased\n\nUpgrade first\n\n## Changes since v1.2.0 (review before publishing)\n\n"
                     "- Fix usage counts (#42)\n- Update guide (#43)\n")
