"""
Computational Ethology – Source Package
=======================================

This package provides a modular pipeline for analysing animal social
interactions using network science and unsupervised machine learning.

Modules
-------
utils               General-purpose helpers (logging, paths, timing).
data_loader         Load and validate interaction datasets.
preprocessing       Clean and prepare raw data for analysis.
graph_builder       Construct social networks from interaction tables.
feature_engineering Extract behavioural and structural features.
clustering          Discover social roles via unsupervised learning.
temporal_analysis   Track how roles and networks change over time.
visualization       Publication-quality figures and network plots.
"""

__version__ = "0.1.0"

# ---------------------------------------------------------------------------
# Lazy imports – each sub-module is available as  `from src import utils`  etc.
# We import the *modules* rather than pulling every symbol into the package
# namespace, which keeps autocomplete clean and avoids circular-import issues.
# ---------------------------------------------------------------------------
from src import (  # noqa: F401
    utils,
    data_loader,
    preprocessing,
    graph_builder,
    feature_engineering,
    clustering,
    temporal_analysis,
    visualization,
)

__all__ = [
    "utils",
    "data_loader",
    "preprocessing",
    "graph_builder",
    "feature_engineering",
    "clustering",
    "temporal_analysis",
    "visualization",
]
