"""Regression tests for ordered gravity-coefficient truncation."""

import tempfile
import unittest
from pathlib import Path

try:
    import asset_asrl.Astro as astro
except ImportError:  # pragma: no cover
    astro = None


EGM_STYLE_COEFFICIENTS = """\
0 0 1.0 0.0
1 0 0.0 0.0
1 1 0.0 0.0
2 0 1.0e-3 0.0
2 1 0.0 0.0
2 2 0.0 0.0
this malformed record must not be scanned for degree 1
"""

GRAIL_STYLE_COEFFICIENTS = """\
6378.1363,398600.4418,0.0,2,2,1,0.0,0.0
0 0 1.0 0.0 0.0 0.0
1 0 0.0 0.0 0.0 0.0
1 1 0.0 0.0 0.0 0.0
2 0 1.0e-3 0.0 0.0 0.0
2 1 0.0 0.0 0.0 0.0
2 2 0.0 0.0 0.0 0.0
this malformed record must not be scanned for degree 1
"""


def write_coefficients(tmpdir, name, contents):
    path = Path(tmpdir) / name
    path.write_text(contents, encoding="ascii")
    return path


@unittest.skipIf(
    astro is None or not hasattr(astro, "PinesGravity"),
    "ASSET PinesGravity extension is not available",
)
class TestGravityCoefficientReader(unittest.TestCase):
    def test_ordered_records_stop_after_requested_degree(self):
        # The malformed line follows degree 2. A degree-1 request should
        # terminate when degree 2 begins instead of parsing that tail.
        with tempfile.TemporaryDirectory(prefix="asset_coefficients_") as tmp:
            coefficient_file = write_coefficients(
                tmp, "ordered.nor", EGM_STYLE_COEFFICIENTS
            )

            model = astro.PinesGravity(
                str(coefficient_file),
                1,
                398600.4418,
                6378.1363,
                "fully_normalized",
            )

            acceleration = model.compute([7000.0, 0.0, 0.0])
            self.assertEqual(len(acceleration), 3)
            self.assertTrue(all(value == value for value in acceleration))

    def test_shadr_records_stop_after_requested_degree(self):
        with tempfile.TemporaryDirectory(prefix="asset_shadr_") as tmp:
            coefficient_file = write_coefficients(
                tmp, "ordered.shadr", GRAIL_STYLE_COEFFICIENTS
            )

            model = astro.PinesGravity(
                str(coefficient_file),
                1,
                398600.4418,
                6378.1363,
                "fully_normalized",
            )

            self.assertEqual(model.degree, 1)
            self.assertTrue(all(value == value for value in
                                model.compute([7000.0, 0.0, 0.0])))

    def test_invalid_record_before_cutoff_is_rejected(self):
        contents = """\
0 0 1.0 0.0
1 0 not-a-number 0.0
2 0 1.0e-3 0.0
"""
        with tempfile.TemporaryDirectory(prefix="asset_bad_coefficients_") as tmp:
            coefficient_file = write_coefficients(
                tmp, "invalid.nor", contents
            )
            with self.assertRaises(Exception):
                astro.PinesGravity(
                    str(coefficient_file),
                    1,
                    398600.4418,
                    6378.1363,
                    "fully_normalized",
                )

    def test_grail_request_above_declared_degree_is_rejected(self):
        with tempfile.TemporaryDirectory(prefix="asset_shadr_limit_") as tmp:
            coefficient_file = write_coefficients(
                tmp,
                "limited.shadr",
                GRAIL_STYLE_COEFFICIENTS,
            )
            with self.assertRaises(Exception):
                astro.PinesGravity(
                    str(coefficient_file),
                    3,
                    398600.4418,
                    6378.1363,
                    "fully_normalized",
                )

    def test_degree_one_model_matches_point_mass(self):
        with tempfile.TemporaryDirectory(prefix="asset_point_mass_") as tmp:
            coefficient_file = write_coefficients(
                tmp,
                "point_mass.nor",
                EGM_STYLE_COEFFICIENTS.split(
                    "this malformed record"
                )[0],
            )
            model = astro.PinesGravity(
                str(coefficient_file),
                1,
                398600.4418,
                6378.1363,
                "fully_normalized",
            )
            position = [7000.0, -1200.0, 500.0]
            radius = sum(value * value for value in position) ** 0.5
            expected = [
                -398600.4418 * value / radius**3 for value in position
            ]
            acceleration = model.compute(position)
            for actual, reference in zip(acceleration, expected):
                self.assertAlmostEqual(actual, reference, places=12)


if __name__ == "__main__":
    unittest.main()
