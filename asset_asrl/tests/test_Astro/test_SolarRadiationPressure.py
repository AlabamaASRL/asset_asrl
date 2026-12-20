"""Validation tests for the native cannonball SRP vector function.

The independent reference model used here is

    a = P_1AU * Cr * (A/m) * AU**2 * r / |r|**3

References:

* Montenbruck and Gill, *Satellite Orbits: Models, Methods, and
  Applications*, Springer, 2000, Section 3.4 (solar radiation pressure).
* Orekit ``SolarRadiationPressure`` API:
  https://www.orekit.org/site-orekit-latest/apidocs/org/orekit/forces/radiation/SolarRadiationPressure.html
* ASSET SRP implementation:
  ``src/Astro/SolarRadiationPressure.cpp``.
"""

import unittest

import numpy as np

try:
    import asset
    import asset_asrl.Astro.Constants as c
    SRP_AVAILABLE = hasattr(asset.Astro, "SolarRadiationPressure")
except ImportError:
    asset = None
    c = None
    SRP_AVAILABLE = False


@unittest.skipUnless(SRP_AVAILABLE, "native asset module is not available")
class TestSolarRadiationPressure(unittest.TestCase):
    @staticmethod
    def expected_acceleration(position, area_mass, coefficient,
                              pressure_1au=4.56e-6,
                              astronomical_unit=c.AU):
        # This is deliberately independent of the native implementation.
        # Keeping the reference equation in the test prevents a shared
        # implementation mistake from making the test pass.
        position = np.asarray(position, dtype=float)
        radius = np.linalg.norm(position)
        scale = (pressure_1au * coefficient * area_mass *
                 astronomical_unit**2)
        return scale * position / radius**3

    def test_one_au_acceleration(self):
        # At one AU, the AU^2 / r^3 factor reduces to 1 / AU^1.
        model = asset.Astro.SolarRadiationPressure(0.02, coefficient=1.3)
        acceleration = model.acceleration([c.AU, 0.0, 0.0])
        self.assertAlmostEqual(acceleration[0], 4.56e-6 * 0.02 * 1.3)
        self.assertAlmostEqual(acceleration[1], 0.0)
        self.assertAlmostEqual(acceleration[2], 0.0)

    def test_inverse_square_scaling(self):
        # Doubling the Sun-spacecraft distance must reduce SRP by four.
        model = asset.Astro.SolarRadiationPressure(0.02)
        one_au = model.acceleration([c.AU, 0.0, 0.0])[0]
        two_au = model.acceleration([2.0 * c.AU, 0.0, 0.0])[0]
        self.assertAlmostEqual(two_au, one_au / 4.0)

    def test_arbitrary_position_matches_analytical_model(self):
        # Exercise all Cartesian components and a non-axis-aligned direction.
        model = asset.Astro.SolarRadiationPressure(
            0.037, coefficient=1.27
        )
        position = np.array([1.2, -0.7, 0.4]) * c.AU
        expected = self.expected_acceleration(position, 0.037, 1.27)
        np.testing.assert_allclose(
            np.asarray(model.acceleration(position)), expected,
            rtol=2.0e-14, atol=1.0e-20
        )

    def test_custom_pressure_and_astronomical_unit(self):
        # Verify that the configurable physical constants affect the result
        # through the documented scale factor.
        area_mass = 0.025
        coefficient = 1.1
        pressure = 5.0e-6
        astronomical_unit = 1.5e11
        model = asset.Astro.SolarRadiationPressure(
            area_mass,
            coefficient=coefficient,
            pressure_1au=pressure,
            astronomical_unit=astronomical_unit,
        )
        position = np.array([astronomical_unit, 0.0, 0.0])
        expected = self.expected_acceleration(
            position, area_mass, coefficient, pressure, astronomical_unit
        )
        np.testing.assert_allclose(
            np.asarray(model.acceleration(position)), expected,
            rtol=2.0e-14, atol=1.0e-20
        )

    def test_jacobian_matches_analytical_model(self):
        # Differentiating K*r/r^3 gives:
        # d(a)/d(r) = K * (I/r^3 - 3*r*r^T/r^5).
        area_mass = 0.031
        coefficient = 1.2
        model = asset.Astro.SolarRadiationPressure(
            area_mass, coefficient=coefficient
        )
        position = np.array([1.1, -0.8, 0.6]) * c.AU
        radius = np.linalg.norm(position)
        scale = 4.56e-6 * coefficient * area_mass * c.AU**2
        expected_jacobian = scale * (
            np.eye(3) / radius**3 -
            3.0 * np.outer(position, position) / radius**5
        )
        value, jacobian = model.compute_jacobian(position)
        np.testing.assert_allclose(
            np.asarray(value), self.expected_acceleration(
                position, area_mass, coefficient
            ), rtol=2.0e-13, atol=1.0e-20
        )
        np.testing.assert_allclose(
            np.asarray(jacobian), expected_jacobian,
            rtol=2.0e-11, atol=1.0e-28
        )

    def test_expression_derivative(self):
        # Check the VectorFunction composition path used by ASSET ODEs.
        model = asset.Astro.SolarRadiationPressure(0.02)
        position = asset.VectorFunctions.Arguments(3)
        value = model(position).compute(np.array([c.AU, 0.0, 0.0]))
        self.assertAlmostEqual(value[0], 4.56e-6 * 0.02)

    def test_rejects_zero_radius(self):
        # The model is singular at the Sun center and must fail explicitly.
        model = asset.Astro.SolarRadiationPressure(0.02)
        with self.assertRaises(ValueError):
            model.acceleration([0.0, 0.0, 0.0])

    def test_rejects_invalid_parameters(self):
        # Constructor validation protects the precomputed SRP scale factor.
        invalid_parameters = [
            {"area_mass": -1.0},
            {"area_mass": 0.02, "coefficient": -0.1},
            {"area_mass": 0.02, "pressure_1au": 0.0},
            {"area_mass": 0.02, "astronomical_unit": 0.0},
        ]
        for parameters in invalid_parameters:
            with self.subTest(parameters=parameters):
                with self.assertRaises(ValueError):
                    asset.Astro.SolarRadiationPressure(**parameters)


if __name__ == "__main__":
    unittest.main()
