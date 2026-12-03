.. _source_code:

API reference
=============

Gaussian beams
--------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   OptikTools.beam.EllipticalGaussianBeam

Polarization
------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   OptikTools.polarization.create_rotation_matrix_for_jones
   OptikTools.polarization.create_jones_vector_for_linear_polarization
   OptikTools.polarization.create_jones_vector_for_ellipse
   OptikTools.polarization.compute_stokes_parameters_from_jones
   OptikTools.polarization.compute_ellipse_parameters_from_jones
   OptikTools.polarization.PolarizationState

Optical components
------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   OptikTools.components.BeamExpander
   OptikTools.components.CylindricalTelescope
   OptikTools.components.ThinFocusingLens
   OptikTools.components.IdealLinearPolarizer
   OptikTools.components.GeneralWavePlate
   OptikTools.components.HalfWavePlate
   OptikTools.components.QuarterWavePlate
   OptikTools.components.IdealFaradayPolarizationRotator
   OptikTools.components.IdealPolarizingBeamSplitterCube
   OptikTools.components.OpticalComponentSequence
