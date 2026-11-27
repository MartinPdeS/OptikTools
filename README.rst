OptikTools
==========

.. image:: https://raw.githubusercontent.com/MartinPdeS/OptikTools/HEAD/docs/images/logo.png
   :alt: OptikTools logo
   :width: 100%

.. list-table::
   :width: 100%
   :widths: 35 65
   :header-rows: 1

   * - Badge
     - Status
   * - Coverage
     - |mps-coverage|

Gaussian beam propagation and polarization through optical components.

Propagate an elliptical Gaussian beam through optical elements and track its radius
and polarization. Define the starting beam using wavelength, numerical aperture along
each axis, optical power, and polarization.

Installation
------------

Requires Python ``>=3.10``.


For an editable source installation:

.. code-block:: console

   $ git clone https://github.com/MartinPdeS/OptikTools.git
   $ cd OptikTools
   $ python -m pip install -e .

Propagate a Gaussian beam
-------------------------

.. code-block:: python

   """
   Basic Gaussian Beam
   ===================

   This example shows how to construct an initial Gaussian beam,
   inspect its properties, and plot the beam radius evolution.
   """

   from TypedUnit import ureg

   from OptikTools.beam import EllipticalGaussianBeam
   from OptikTools.polarization import PolarizationState

   # Define horizontal linear polarization
   polarization = PolarizationState.from_linear_polarization(0.0 * ureg.degree)

   # Create a circular Gaussian beam (NAx = NAy = 0.1)
   beam = EllipticalGaussianBeam.from_numerical_apertures(
       vacuum_wavelength=532 * ureg.nanometer,
       numerical_aperture_x=0.1,
       numerical_aperture_y=0.1,
       polarization_state=polarization,
       optical_power=1.0 * ureg.milliwatt,
   )

   print(beam)

   # Plot the beam radius vs axial distance
   beam.plot_beam_radius_vs_axial_distance(1.0 * ureg.millimeter)

Contact
-------

For questions, contact `Martin Poinsinet de Sivry-Houle <mailto:martin.poinsinet.de.sivry@gmail.com?subject=OptikTools>`__.

License
-------

See the `OptikTools license <https://github.com/MartinPdeS/OptikTools/blob/HEAD/LICENSE>`__ for terms of use.


.. |mps-coverage| image:: https://raw.githubusercontent.com/MartinPdeS/OptikTools/python-coverage-comment-action-data/badge.svg
   :alt: Test coverage
   :target: https://htmlpreview.github.io/?https://github.com/MartinPdeS/OptikTools/blob/python-coverage-comment-action-data/htmlcov/index.html
