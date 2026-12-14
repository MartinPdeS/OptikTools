"""Sphinx configuration for the optical component and polarization reference."""

from martinpdes_docs import configure

globals().update(configure(
    project="OptikTools", package="OptikTools", repository="MartinPdeS/OptikTools",
    version="auto", logo="../images/logo-light.svg", favicon="_static/thumbnail.png",
    html_theme_options={"logo": {"image_dark": "../images/logo-dark.svg"}},
))
