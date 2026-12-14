OptikTools
==========

.. image:: https://raw.githubusercontent.com/MartinPdeS/OptikTools/HEAD/docs/images/logo-light.svg#gh-light-mode-only
   :alt: OptikTools logo
   :width: 100%

.. image:: https://raw.githubusercontent.com/MartinPdeS/OptikTools/HEAD/docs/images/logo-dark.svg#gh-dark-mode-only
   :alt: OptikTools logo
   :width: 100%

Gaussian beam propagation and polarization through optical components.

Propagate an elliptical Gaussian beam through optical elements and track its radius
and polarization. Define the starting beam using wavelength, numerical aperture along
each axis, optical power, and polarization.

Installation
------------

Requires Python ``>=3.10``.


For an editable source installation:

.. code-block:: bash

   git clone https://github.com/MartinPdeS/OptikTools.git
   cd OptikTools
   python -m pip install -e .

Propagate a Gaussian beam
-------------------------

This example shows how to construct an initial Gaussian beam,
inspect its properties, and plot the beam radius evolution.

.. code-block:: python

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

   # %%

   # Plot the beam radius vs axial distance
   beam.plot_beam_radius_vs_axial_distance(1.0 * ureg.millimeter)

`View the example source <https://github.com/MartinPdeS/OptikTools/blob/HEAD/docs/examples/basic_gaussian_beam.py>`__.

Project checks
--------------

|mps-coverage|

Contact
-------

For questions, contact `Martin Poinsinet de Sivry-Houle <mailto:martin.poinsinet.de.sivry@gmail.com?subject=OptikTools>`__.

License
-------

Read the `OptikTools license <https://github.com/MartinPdeS/OptikTools/blob/HEAD/LICENSE>`__.


.. |mps-coverage| image:: https://img.shields.io/badge/dynamic/xml?url=https%3A%2F%2Fraw.githubusercontent.com%2FMartinPdeS%2FOptikTools%2Fpython-coverage-comment-action-data%2Fbadge.svg&query=%28%2F%2F%2A%5Blocal-name%28%29%3D%27text%27%5D%29%5Blast%28%29%5D%2Ftext%28%29&style=flat&labelColor=282D35&logoColor=white&label=Coverage&logo=codecov&color=505E70
   :height: 22px
   :alt: Test coverage
   :target: https://htmlpreview.github.io/?https://github.com/MartinPdeS/OptikTools/blob/python-coverage-comment-action-data/htmlcov/index.html
