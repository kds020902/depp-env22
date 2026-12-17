"""The README version table promises that each version's commit checks out, and its tag loop names every version."""

import re
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
README = (REPO / "README.md").read_text(encoding="utf-8")


def table_versions():
    rows = re.findall(r"^\| \**(TV-\d+)\** \| [^|]+ \| `([^`]+)` \|", README, flags=re.M)
    assert len(rows) >= 14, rows
    return dict(rows)


def no_full_history() -> bool:
    """True in a downloaded folder (no .git of its own) and in a shallow clone."""
    if not (REPO / ".git").exists():
        return True
    done = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--is-shallow-repository"], capture_output=True, text=True)
    return done.stdout.strip() == "true"


@pytest.mark.skipif(no_full_history(), reason="needs the full git history (absent from a downloaded folder or a shallow clone)")
def test_every_version_commit_resolves():
    unresolved = [
        f"{version} {ref}" for version, ref in table_versions().items()
        if subprocess.run(["git", "-C", str(REPO), "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"],
                          capture_output=True).returncode != 0
    ]
    assert unresolved == []


def test_tag_loop_names_every_version():
    tagged = dict(re.findall(r'"(TV-\d+) ([0-9a-f]{7})"', README))
    assert tagged == table_versions()
