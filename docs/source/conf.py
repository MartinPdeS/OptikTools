"""Sphinx configuration for the optical component and polarization reference."""

from martinpdes_docs import configure

globals().update(configure(
    project="OptikTools", package="OptikTools", repository="MartinPdeS/OptikTools",
    version="auto", logo="_static/thumbnail.png", favicon="_static/thumbnail.png",
))
