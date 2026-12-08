"""SDA score: Spatial Distribution Agreement between model values and observations.

Quick start::

    from sda_score import sda_score
    result = sda_score(obs, model, lat, lon)      # model: (n_locations, n_variants)
    result.best_index, result.best_score
"""
from .core import (
    DEFAULT_ALPHA,
    DEFAULT_NEIGHBOURS,
    DEFAULT_SCALE_SAMPLES,
    DEFAULT_WEIGHTS,
    QUANTILE_LEVELS,
    NeighbourPairs,
    SDAResult,
    component_distances,
    cwed_distance,
    energy_distance,
    estimate_scales,
    mae_distance,
    neighbour_pairs,
    sda_score,
    struct_distance,
    w1_distance,
)

__version__ = "0.1.0"

__all__ = [
    "DEFAULT_ALPHA", "DEFAULT_NEIGHBOURS", "DEFAULT_SCALE_SAMPLES", "DEFAULT_WEIGHTS",
    "QUANTILE_LEVELS", "NeighbourPairs", "SDAResult", "component_distances", "cwed_distance",
    "energy_distance", "estimate_scales", "mae_distance", "neighbour_pairs", "sda_score",
    "struct_distance", "w1_distance", "__version__",
]
