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
    def test_one_au_acceleration(self):
        model = asset.Astro.SolarRadiationPressure(0.02, coefficient=1.3)
        acceleration = model.acceleration([c.AU, 0.0, 0.0])
        self.assertAlmostEqual(acceleration[0], 4.56e-6 * 0.02 * 1.3)
        self.assertAlmostEqual(acceleration[1], 0.0)
        self.assertAlmostEqual(acceleration[2], 0.0)

    def test_inverse_square_scaling(self):
        model = asset.Astro.SolarRadiationPressure(0.02)
        one_au = model.acceleration([c.AU, 0.0, 0.0])[0]
        two_au = model.acceleration([2.0 * c.AU, 0.0, 0.0])[0]
        self.assertAlmostEqual(two_au, one_au / 4.0)

    def test_expression_derivative(self):
        model = asset.Astro.SolarRadiationPressure(0.02)
        position = asset.VectorFunctions.Arguments(3)
        value = model(position).compute(np.array([c.AU, 0.0, 0.0]))
        self.assertAlmostEqual(value[0], 4.56e-6 * 0.02)


if __name__ == "__main__":
    unittest.main()
