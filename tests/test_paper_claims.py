"""Guards on the claims a published paper made about this repository.

A DOI record cannot be edited. Once a paper cites `evals/runaway_eval.py`
and quotes a scorecard from it, a rename here quietly breaks a reference in
an immutable document, and a drifting count turns a published number into a
wrong one. Neither failure announces itself.

So the paths and the numbers are asserted rather than trusted to care. When
one of these fails, the fix is a decision, not a chore: either restore what
the paper cited, or update the README and say plainly that the repository
has moved past the paper.
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path
from unittest import TestLoader

ROOT = Path(__file__).resolve().parents[1]

# Cited by 10.5281/zenodo.21966600, Appendix B. Additive changes are fine.
# Renames and deletions are not, and a stub must be left behind if one has
# to move.
FROZEN_PATHS = (
    "experiments/FINDINGS.md",
    "evals/runaway_eval.py",
    "examples/live_agent.py",
)


def readme() -> str:
    return (ROOT / "README.md").read_text()


class TestFrozenPaths(unittest.TestCase):
    def test_every_cited_path_still_exists(self):
        for rel in FROZEN_PATHS:
            with self.subTest(path=rel):
                self.assertTrue(
                    (ROOT / rel).exists(),
                    f"{rel} is cited by an immutable DOI record and is missing. "
                    "Restore it, or leave a stub pointing at its new location.",
                )

    def test_the_readme_names_the_frozen_paths(self):
        # The convention is only useful if the next person can find it.
        text = readme()
        for rel in FROZEN_PATHS:
            with self.subTest(path=rel):
                self.assertIn(rel, text)


class TestCitedNumbers(unittest.TestCase):
    def test_the_unit_test_count_matches_the_stated_figure(self):
        """Counts itself, deliberately.

        Adding a test therefore forces a decision about the README line,
        which is the only reliable moment to notice that a published figure
        has been left behind.
        """
        stated = int(re.search(r"runs \*\*(\d+) unit tests\*\*", readme()).group(1))
        actual = TestLoader().discover(str(ROOT / "tests")).countTestCases()
        self.assertEqual(
            actual,
            stated,
            f"the README (and the paper) say {stated} unit tests; discovery finds "
            f"{actual}. Update the README and note the drift from the paper.",
        )

    def test_the_scenario_count_matches_the_published_figure(self):
        stated = int(re.search(r"\*\*(\d+) of \d+ scenarios\*\*", readme()).group(1))
        import sys

        sys.path.insert(0, str(ROOT / "evals"))
        sys.path.insert(0, str(ROOT / "src"))
        import runaway_eval

        actual = len(runaway_eval.CATCHES) + len(runaway_eval.GUARDS)
        self.assertEqual(
            actual,
            stated,
            f"the README (and the paper) say {stated} scenarios; the eval defines {actual}",
        )

    def test_the_citation_metadata_agrees_across_files(self):
        cff = (ROOT / "CITATION.cff").read_text()
        text = readme()
        for doi in ("10.5281/zenodo.21966600", "10.5281/zenodo.21966599"):
            with self.subTest(doi=doi):
                self.assertIn(doi, cff)
                self.assertIn(doi, text)
        self.assertIn("Diaz Gutierrez de Quijano", cff)
        self.assertIn("Diaz Gutierrez de Quijano", text)

    def test_the_cff_version_tracks_the_package(self):
        import governor

        m = re.search(r'^version:\s*"([^"]+)"', (ROOT / "CITATION.cff").read_text(), re.MULTILINE)
        self.assertIsNotNone(m, "CITATION.cff has no version field")
        self.assertEqual(m.group(1), governor.__version__)


if __name__ == "__main__":
    unittest.main()
