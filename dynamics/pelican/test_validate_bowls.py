"""Check validation split boundaries without loading a model."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pelican.validate_bowls import eligible


class SplitTest(unittest.TestCase):
    def test_excludes_training_siblings_across_sources_and_short_segments(self):
        def row(t, n):
            return {"source_directory": f"/data/{t}_bowl", "length": n}

        catalog = {("a", 1): row("20261123123001", 80), ("b", 1): row("20261123123001", 70),
                   ("b", 2): row("20261123123002", 48), ("b", 3): row("20261123123002", 49),
                   ("c", 1): row("20261123123002", 71)}
        kept = list(eligible(catalog, {("a", 1)}, 4))
        self.assertEqual([k for k, _, _ in kept], [("b", 3), ("c", 1)])
        self.assertEqual(len({r for _, r, _ in kept}), 1)
        self.assertEqual(len(list(eligible(catalog, {("a", 1)}, 2))), 3)

    def test_reject_missing_training_recordings(self):
        with self.assertRaises(KeyError):
            list(eligible({}, {("a", 1)}, 4))


if __name__ == "__main__":
    unittest.main()
