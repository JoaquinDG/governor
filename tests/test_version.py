"""The version is stated in three places; they have to agree.

Written after they didn't. v0.3.0 was tagged and released with a changelog
entry describing it, while `pyproject.toml` and `__version__` both still
said 0.2.0, so anyone installing from that tag got a package that reported
the wrong version of itself.

Nothing caught it because nothing was looking. A release is exactly the
moment when documentation and reality drift, so the agreement between them
is asserted here rather than trusted to a checklist.

`pyproject.toml` is parsed with a regex rather than `tomllib`, which only
exists from Python 3.11 and would break the 3.10 leg of CI. The repo has no
runtime dependencies and this test is not the place to acquire one.
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

import governor

ROOT = Path(__file__).resolve().parents[1]


def pyproject_version() -> str:
    text = (ROOT / "pyproject.toml").read_text()
    m = re.search(r'^version\s*=\s*"([^"]+)"', text, re.MULTILINE)
    assert m, "pyproject.toml has no version field"
    return m.group(1)


def changelog_versions() -> list[str]:
    """Released versions from the README changelog, newest first.

    `**Unreleased**` is deliberately excluded: it is the staging area, and
    its presence is what tells us there are changes not yet cut.
    """
    text = (ROOT / "README.md").read_text()
    tail = text[text.index("## Changelog") :]
    return re.findall(r"^\*\*(\d+\.\d+\.\d+)\*\*", tail, re.MULTILINE)


class TestVersionAgreement(unittest.TestCase):
    def test_package_and_pyproject_agree(self):
        self.assertEqual(
            governor.__version__,
            pyproject_version(),
            "__version__ and pyproject.toml disagree; one of them was forgotten",
        )

    def test_the_changelog_documents_the_current_version(self):
        versions = changelog_versions()
        self.assertTrue(versions, "the changelog lists no released versions")
        self.assertEqual(
            versions[0],
            governor.__version__,
            f"__version__ is {governor.__version__} but the newest changelog "
            f"entry is {versions[0]}",
        )

    def test_changelog_versions_are_unique_and_descending(self):
        versions = changelog_versions()
        self.assertEqual(len(versions), len(set(versions)), "duplicate changelog entries")
        keys = [tuple(int(p) for p in v.split(".")) for v in versions]
        self.assertEqual(keys, sorted(keys, reverse=True), "changelog is out of order")


if __name__ == "__main__":
    unittest.main()
