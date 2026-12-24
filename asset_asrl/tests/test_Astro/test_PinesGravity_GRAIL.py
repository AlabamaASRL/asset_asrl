"""Smoke tests for the repository-hosted GRAIL GL0660B coefficient file."""

from pathlib import Path
import unittest

import numpy as np

try:
    import asset_asrl.Astro as astro
except ImportError:  # pragma: no cover
    astro = None


def find_grail_file(start_path=None):
    """Locate the repository GRAIL coefficient file by searching ancestors."""
    start = (
        Path(start_path).resolve()
        if start_path is not None
        else Path(__file__).resolve()
    )
    if start.is_file():
        start = start.parent

    for candidate in (start, *start.parents):
        grail_file = (
            candidate
            / "native"
            / "data"
            / "jggrx_0660b_sha.tab"
        )
        if grail_file.is_file():
            return grail_file
    return None


GRAIL_FILE = find_grail_file()


class TestRepositoryGrailCoefficients(unittest.TestCase):
    def test_repository_file_metadata_and_records(self):
        self.assertIsNotNone(GRAIL_FILE, "GRAIL coefficient file not found")
        self.assertTrue(GRAIL_FILE.is_file(), GRAIL_FILE)

        text = GRAIL_FILE.read_text(encoding="ascii")
        header = text.splitlines()[0].split(",")
        self.assertAlmostEqual(float(header[0]), 1738.0)
        self.assertAlmostEqual(float(header[1]), 4902.8003055554)
        self.assertEqual(int(header[3]), 660)
        self.assertEqual(int(header[4]), 660)
        self.assertEqual(int(header[5]), 1)  # fully normalized

        records = [
            line.split(",")
            for line in text.splitlines()[1:]
            if line.strip() and line.lstrip()[0].isdigit()
        ]
        self.assertGreater(len(records), 218000)
        self.assertEqual(records[0][0].strip(), "1")
        self.assertEqual(records[0][1].strip(), "0")
        self.assertEqual(records[-1][0].strip(), "660")
        self.assertEqual(records[-1][1].strip(), "660")

    @unittest.skipIf(
        astro is None or GRAIL_FILE is None,
        "ASSET native Astro module or GRAIL coefficient file is unavailable",
    )
    def test_pines_reads_repository_file(self):
        field = astro.PinesGravity(
            str(GRAIL_FILE),
            8,
            4902.8003055554,
            1738.0,
            "fully_normalized",
        )

        acceleration = np.asarray(field.compute([1837.4, 100.0, -80.0]))
        self.assertEqual(acceleration.shape, (3,))
        self.assertTrue(np.all(np.isfinite(acceleration)))


if __name__ == "__main__":
    unittest.main()
