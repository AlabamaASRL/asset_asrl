"""Smoke-test the native CSPICE functions from an installed ASSET wheel."""

import tempfile
from pathlib import Path

import numpy as np

import asset_asrl.Astro as astro


TEST_PCK = """KPL/PCK

\\begindata
BODY301_POLE_RA  = ( 269.9949   0.0031   0.0 )
BODY301_POLE_DEC = (  66.5392   0.0130   0.0 )
BODY301_PM       = (  38.3213  13.17635815  -1.4e-12 )
\\begintext
"""


def main():
    with tempfile.TemporaryDirectory(prefix="asset_spice_wheel_") as temp_dir:
        pck = Path(temp_dir) / "moon_test.tpc"
        pck.write_text(TEST_PCK, encoding="ascii")
        astro.SpiceLoadKernels([str(pck)])

        rotation = astro.SpicePxform("J2000", "IAU_MOON")
        matrix = np.asarray(rotation.compute(np.array([0.0]))).reshape(3, 3)
        if not np.all(np.isfinite(matrix)):
            raise RuntimeError("Native CSPICE returned a non-finite frame transform")
        np.testing.assert_allclose(matrix @ matrix.T, np.eye(3), atol=1e-13)


if __name__ == "__main__":
    main()
