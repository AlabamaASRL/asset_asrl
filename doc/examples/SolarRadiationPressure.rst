Solar Radiation Pressure
========================

This example demonstrates the native ASSET cannonball solar radiation
pressure (SRP) vector function. It propagates a heliocentric spacecraft
trajectory with and without SRP and plots the SRP acceleration and the
resulting state separation.

The example demonstrates four primary capabilities:

#. Constructing :code:`astro.SolarRadiationPressure`.
#. Evaluating the SRP acceleration directly at a Cartesian position.
#. Composing SRP with Sun point-mass gravity in an ASSET ODE.
#. Generating dense output with :code:`integrate_dense`.

SRP Model
---------

The native model uses the cannonball inverse-square law

.. math::

   \mathbf{a}_{\mathrm{SRP}}
   =
   P_{\mathrm{1AU}} C_r \frac{A}{m}
   \left(\frac{\mathrm{AU}}{r}\right)^2
   \hat{\mathbf{r}},

where :math:`P_{\mathrm{1AU}}` is the solar radiation pressure at one
astronomical unit, :math:`C_r` is the reflectivity coefficient, :math:`A/m`
is the spacecraft area-to-mass ratio, and :math:`\hat{\mathbf{r}}` points
from the Sun toward the spacecraft.

The example uses

.. math::

   \begin{aligned}
   A/m &= 0.02 \;\mathrm{m^2/kg}, \\
   C_r &= 1.3, \\
   P_{\mathrm{1AU}} &= 4.56 \times 10^{-6} \;\mathrm{N/m^2}.
   \end{aligned}

At one AU, the resulting acceleration magnitude is

.. math::

   \left\|\mathbf{a}_{\mathrm{SRP}}\right\|
   = 1.1856 \times 10^{-7} \;\mathrm{m/s^2}.

The native vector function accepts positions in meters and returns
accelerations in meters per second squared.

Constructing the Vector Function
---------------------------------

The SRP model is constructed through the Astro module:

.. code-block:: python

    srp = ast.Astro.SolarRadiationPressure(
        area_mass=0.02,
        coefficient=1.3,
        pressure_1au=4.56e-6,
    )

It can be evaluated directly:

.. code-block:: python

    acceleration = srp.acceleration([c.AU, 0.0, 0.0])

It can also be composed with an ASSET vector-function expression. In the
example, the SRP acceleration is added to Sun point-mass gravity:

.. code-block:: python

    gravity = -c.MuSun * position.normalized_power3()
    acceleration = gravity + srp(position)
    ode = oc.ode_6.ode(vf.stack(velocity, acceleration))

Propagation
-----------

The state is the six-dimensional Cartesian state

.. math::

   \mathbf{x}
   =
   \begin{bmatrix}
   \mathbf{r} \\
   \mathbf{v}
   \end{bmatrix},

with equations of motion

.. math::

   \begin{aligned}
   \dot{\mathbf{r}} &= \mathbf{v}, \\
   \dot{\mathbf{v}} &=
   -\frac{\mu_{\odot}}{r^3}\mathbf{r}
   + \mathbf{a}_{\mathrm{SRP}}(\mathbf{r}).
   \end{aligned}

The example uses ASSET's native DOPRI54 integrator and requests 1001 dense
output states over 180 days:

.. code-block:: python

    integrator = ode.integrator("DOPRI54", 3600.0)
    integrator.setAbsTol(1.0e-6)
    integrator.setRelTol(1.0e-11)
    trajectory = integrator.integrate_dense(
        initial_state, 180.0 * c.day, 1001
    )

Two propagations are performed. The first includes only Sun point-mass
gravity. The second adds native SRP. Their position and velocity differences
show the accumulated SRP effect.

Plot
----

The generated plot contains:

* SRP acceleration magnitude versus time.
* SRP-induced position separation in kilometers.
* SRP-induced velocity separation in meters per second.

.. figure:: ../../examples/Plots/SolarRadiationPressure.png
   :width: 100%
   :align: center
   :alt: SRP acceleration and accumulated state separation plots

Running the Example
-------------------

From the repository root, run:

.. code-block:: console

    python examples/SolarRadiationPressure.py

The image is written to
:file:`examples/Plots/SolarRadiationPressure.png`.

Full Code
---------

.. literalinclude:: ../../examples/SolarRadiationPressure.py
   :language: python
   :linenos:
   :caption: SolarRadiationPressure.py
