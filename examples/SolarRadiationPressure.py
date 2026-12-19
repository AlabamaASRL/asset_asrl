"""Native solar-radiation-pressure propagation example.

This example integrates a heliocentric spacecraft orbit with and without
the native ASSET cannonball SRP vector function, then plots the resulting
trajectory and SRP-driven separation.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import asset_asrl as ast
import asset_asrl.Astro.Constants as c


vf = ast.VectorFunctions
oc = ast.OptimalControl

AU = c.AU
MU_SUN = c.MuSun
AREA_MASS = 0.02          # m^2/kg
REFLECTIVITY = 1.3
PRESSURE_1AU = 4.56e-6    # N/m^2


class HeliocentricSRPODE(oc.ode_6.ode):
    """Sun-centered Cartesian dynamics with optional native SRP."""

    def __init__(self, include_srp):
        args = oc.ODEArguments(6)
        position = args.head3()
        velocity = args.segment3(3)
        gravity = -MU_SUN * position.normalized_power3()

        if include_srp:
            srp_model = ast.Astro.SolarRadiationPressure(
                AREA_MASS,
                coefficient=REFLECTIVITY,
                pressure_1au=PRESSURE_1AU,
            )
            acceleration = gravity + srp_model(position)
        else:
            acceleration = gravity

        super().__init__(vf.stack(velocity, acceleration), 6)


def propagate(include_srp, duration, samples):
    ode = HeliocentricSRPODE(include_srp)
    integrator = ode.integrator("DOPRI54", 3600.0)
    integrator.setAbsTol(1.0e-6)
    integrator.setRelTol(1.0e-11)

    circular_speed = np.sqrt(MU_SUN / AU)
    initial_state = np.array([
        AU, 0.0, 0.0,
        0.0, circular_speed, 0.0,
        0.0,
    ])
    return np.asarray(
        integrator.integrate_dense(initial_state, duration, samples)
    )


def make_plot(point_mass, with_srp, output_path):
    time_days = with_srp[:, 6] / c.day
    position_delta_m = with_srp[:, :3] - point_mass[:, :3]
    velocity_delta_mps = with_srp[:, 3:6] - point_mass[:, 3:6]
    position_error_km = np.linalg.norm(position_delta_m, axis=1) / 1000.0
    velocity_error_mps = np.linalg.norm(velocity_delta_mps, axis=1)
    radius_m = np.linalg.norm(with_srp[:, :3], axis=1)
    srp_acceleration = PRESSURE_1AU * AREA_MASS * REFLECTIVITY * (
        AU / radius_m
    ) ** 2

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5),
                             constrained_layout=True)
    force_ax, state_ax = axes

    force_ax.plot(time_days, srp_acceleration, color="#9E1B32",
                  linewidth=2.2, label="SRP acceleration magnitude")
    force_ax.set(
        xlabel="Time [days]",
        ylabel="Acceleration magnitude [m/s^2]",
        title="Solar radiation pressure acceleration",
    )
    force_ax.grid(True, alpha=0.25)
    force_ax.legend(loc="upper right")
    force_ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))

    state_ax.plot(time_days, position_error_km, color="#9E1B32",
                  linewidth=2.2, label="Position separation [km]")
    state_ax.fill_between(time_days, position_error_km, color="#F5E6E9",
                          alpha=0.85)
    state_ax.set_yscale("log")
    state_ax.set(
        xlabel="Time [days]",
        ylabel="Position separation [km]",
        title="Accumulated SRP-only state effect",
    )
    state_ax.grid(True, which="both", alpha=0.25)
    velocity_ax = state_ax.twinx()
    velocity_ax.plot(time_days, velocity_error_mps, color="#828A8F",
                     linewidth=1.8, label="Velocity separation [m/s]")
    velocity_ax.set_yscale("log")
    velocity_ax.set_ylabel("Velocity separation [m/s]", color="#828A8F")
    velocity_ax.tick_params(axis="y", labelcolor="#828A8F")

    fig.suptitle("Native ASSET Solar Radiation Pressure Example",
                 color="#9E1B32", fontsize=16)
    fig.savefig(output_path, dpi=180)
    plt.show()


if __name__ == "__main__":
    duration = 180.0 * c.day
    samples = 1001
    point_mass = propagate(False, duration, samples)
    with_srp = propagate(True, duration, samples)

    one_au_srp = ast.Astro.SolarRadiationPressure(
        AREA_MASS, coefficient=REFLECTIVITY,
        pressure_1au=PRESSURE_1AU,
    ).acceleration([AU, 0.0, 0.0])
    print("SRP acceleration at 1 AU [m/s^2]:", np.asarray(one_au_srp))

    output = Path(__file__).resolve().parent / "Plots" / "SolarRadiationPressure.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    make_plot(point_mass, with_srp, output)
    print(f"Plot written to {output}")
