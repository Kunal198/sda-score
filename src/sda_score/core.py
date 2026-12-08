"""Spatial Distribution Agreement (SDA) score.

The SDA score compares the values of one or many model variants with observations at a set of
locations, and rewards agreement in three properties at once:

* the value distribution (CWED: a combination of the Wasserstein-1 and energy distances),
* the spatial pattern (differences between neighbouring locations), and
* the error at matched locations (mean absolute error, MAE).

Each distance ``D_x`` is converted to a skill ``S_x = exp(-D_x / s_x)`` between 0 and 1, and the
skills are combined as a weighted geometric mean::

    S_SDA = S_CWED ** w_CWED * S_struct ** w_struct * S_MAE ** w_MAE

The defaults reproduce the settings of Ghosh et al. (ACP Technical Note): weights (0.5, 0.3, 0.2),
alpha = 0.5, 19 quantile levels for W1, five nearest neighbours in latitude-longitude degrees, and
scales from a random sample of up to 300 model variants, with the median W1 distance used as the
CWED scale.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Dict, Mapping, NamedTuple, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.spatial import cKDTree

__all__ = [
    "DEFAULT_WEIGHTS", "DEFAULT_ALPHA", "QUANTILE_LEVELS", "DEFAULT_NEIGHBOURS",
    "DEFAULT_SCALE_SAMPLES", "NeighbourPairs", "SDAResult",
    "w1_distance", "energy_distance", "cwed_distance", "neighbour_pairs", "struct_distance",
    "mae_distance", "component_distances", "estimate_scales", "sda_score",
]

DEFAULT_WEIGHTS: Tuple[float, float, float] = (0.5, 0.3, 0.2)   # (w_CWED, w_struct, w_MAE)
DEFAULT_ALPHA = 0.5                                              # CWED = alpha*W1 + (1-alpha)*ED
QUANTILE_LEVELS = np.linspace(0.05, 0.95, 19)                     # probability levels for W1
DEFAULT_NEIGHBOURS = 5                                           # neighbours per location
DEFAULT_SCALE_SAMPLES = 300                                      # variants used for the scales
PAIR_EPS = 1e-6                                                  # pair weight 1 / (d + eps)
SCALE_FLOOR = 1e-6                                               # smallest allowed scale
COMPONENTS = ("cwed", "struct", "mae")

ArrayLike = Union[Sequence[float], np.ndarray]


# --------------------------------------------------------------------------- input checks
def _obs_array(obs: ArrayLike) -> np.ndarray:
    o = np.asarray(obs, dtype=float).ravel()
    if o.size < 2:
        raise ValueError("At least two observation locations are needed.")
    if not np.all(np.isfinite(o)):
        raise ValueError("Observations must be finite: remove locations with missing values first.")
    return o


def _model_array(model: ArrayLike, n_locations: int) -> np.ndarray:
    m = np.asarray(model, dtype=float)
    if m.ndim == 1:
        m = m[:, None]
    if m.ndim != 2 or m.shape[0] != n_locations:
        hint = ""
        if m.ndim == 2 and m.shape[1] == n_locations:
            hint = " It looks transposed: pass model with shape (n_locations, n_variants)."
        raise ValueError(f"model must have shape (n_locations,) or (n_locations, n_variants) with "
                         f"n_locations = {n_locations}; got {m.shape}.{hint}")
    return m


def _coordinates(lat: ArrayLike, lon: ArrayLike, n_locations: int) -> Tuple[np.ndarray, np.ndarray]:
    la = np.asarray(lat, dtype=float).ravel()
    lo = np.asarray(lon, dtype=float).ravel()
    if la.size != n_locations or lo.size != n_locations:
        raise ValueError("lat and lon must have one value per observation location.")
    if not (np.all(np.isfinite(la)) and np.all(np.isfinite(lo))):
        raise ValueError("lat and lon must be finite.")
    return la, lo


def _check_weights(weights: Sequence[float]) -> Tuple[float, float, float]:
    w = np.asarray(weights, dtype=float)
    if w.shape != (3,) or np.any(w < 0) or not np.isclose(w.sum(), 1.0):
        raise ValueError("weights must be three non-negative numbers (w_CWED, w_struct, w_MAE) "
                         "that sum to 1.")
    return float(w[0]), float(w[1]), float(w[2])


# --------------------------------------------------------------------------- distances
def w1_distance(obs: ArrayLike, model: ArrayLike, levels: ArrayLike = QUANTILE_LEVELS) -> np.ndarray:
    """Wasserstein-1 distance from quantiles (Eq. 1): mean |Q_model(p) - Q_obs(p)| over ``levels``."""
    o = _obs_array(obs)
    m = _model_array(model, o.size)
    levels = np.asarray(levels, dtype=float)
    q_obs = np.quantile(o, levels)
    q_mod = np.quantile(m, levels, axis=0)
    return np.mean(np.abs(q_mod - q_obs[:, None]), axis=0)


def _mean_abs_difference_sorted(sorted_values: np.ndarray) -> np.ndarray:
    """Mean |x_i - x_j| over all pairs (including i = j) for columns sorted along axis 0."""
    n = sorted_values.shape[0]
    c = (2.0 * np.arange(1, n + 1) - n - 1.0)[:, None]
    return (2.0 / n ** 2) * np.sum(c * sorted_values, axis=0)


def energy_distance(obs: ArrayLike, model: ArrayLike) -> np.ndarray:
    """Energy distance (Eq. 2), square-root form, using all pairs of values (exact, O(N log N))."""
    o = np.sort(_obs_array(obs))
    m = _model_array(model, o.size)
    n = o.size
    e_oo = _mean_abs_difference_sorted(o[:, None])[0]
    e_mm = _mean_abs_difference_sorted(np.sort(m, axis=0))
    prefix = np.concatenate([[0.0], np.cumsum(o)])
    left = np.searchsorted(o, m, side="right")              # observations <= each model value
    sums = m * left - prefix[left] + (prefix[-1] - prefix[left]) - m * (n - left)
    e_om = sums.mean(axis=0) / n
    return np.sqrt(np.maximum(2.0 * e_om - e_oo - e_mm, 0.0))


def cwed_distance(obs: ArrayLike, model: ArrayLike, alpha: float = DEFAULT_ALPHA) -> np.ndarray:
    """Combined Wasserstein-energy distance (Eq. 3): alpha * W1 + (1 - alpha) * ED."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between 0 and 1.")
    return alpha * w1_distance(obs, model) + (1.0 - alpha) * energy_distance(obs, model)


class NeighbourPairs(NamedTuple):
    """Directed location pairs (i, j) and their weights 1 / (d_ij + eps)."""
    i: np.ndarray
    j: np.ndarray
    weight: np.ndarray


def neighbour_pairs(lat: ArrayLike, lon: ArrayLike, k: int = DEFAULT_NEIGHBOURS,
                    eps: float = PAIR_EPS) -> NeighbourPairs:
    """Link each location to its ``k`` nearest neighbours (or to all others if there are fewer).

    Distances are Euclidean in the coordinates given (latitude and longitude in degrees in the
    paper). Each location contributes the directed pairs (i, j) to its neighbours, so two locations
    that are each other's neighbours appear as both (i, j) and (j, i).
    """
    la = np.asarray(lat, dtype=float).ravel()
    lo = np.asarray(lon, dtype=float).ravel()
    n = la.size
    if n < 2:
        raise ValueError("At least two locations are needed for the spatial-pattern component.")
    if k < 1:
        raise ValueError("k must be at least 1.")
    kk = min(int(k), n - 1)
    points = np.column_stack([la, lo])
    dist, idx = cKDTree(points).query(points, k=kk + 1)
    i = np.repeat(np.arange(n), kk)
    j = idx[:, 1:].ravel()
    d = dist[:, 1:].ravel()
    keep = i != j                      # a duplicated coordinate can return the location itself
    return NeighbourPairs(i[keep], j[keep], 1.0 / (d[keep] + eps))


def struct_distance(obs: ArrayLike, model: ArrayLike, pairs: NeighbourPairs) -> np.ndarray:
    """Spatial-pattern distance (Eq. 4): weighted mean |(m_i - m_j) - (o_i - o_j)| over the pairs."""
    o = _obs_array(obs)
    m = _model_array(model, o.size)
    d_obs = o[pairs.i] - o[pairs.j]
    d_mod = m[pairs.i, :] - m[pairs.j, :]
    w = pairs.weight
    return np.sum(w[:, None] * np.abs(d_mod - d_obs[:, None]), axis=0) / np.sum(w)


def mae_distance(obs: ArrayLike, model: ArrayLike) -> np.ndarray:
    """Matched-location distance (Eq. 5): mean absolute error over the locations."""
    o = _obs_array(obs)
    m = _model_array(model, o.size)
    return np.mean(np.abs(m - o[:, None]), axis=0)


def component_distances(obs: ArrayLike, model: ArrayLike, lat: ArrayLike, lon: ArrayLike,
                        alpha: float = DEFAULT_ALPHA, k_neighbours: int = DEFAULT_NEIGHBOURS,
                        chunk_size: int = 20000) -> Dict[str, np.ndarray]:
    """All component distances for every variant.

    Returns a dict of arrays of length n_variants with keys ``w1``, ``ed``, ``cwed``, ``struct``
    and ``mae``. Variants with any non-finite value get NaN distances.
    """
    o = _obs_array(obs)
    m = _model_array(model, o.size)
    la, lo = _coordinates(lat, lon, o.size)
    pairs = neighbour_pairs(la, lo, k=k_neighbours)
    n_var = m.shape[1]
    out = {name: np.full(n_var, np.nan) for name in ("w1", "ed", "cwed", "struct", "mae")}
    valid = np.all(np.isfinite(m), axis=0)
    columns = np.flatnonzero(valid)
    for start in range(0, columns.size, max(int(chunk_size), 1)):
        cols = columns[start:start + chunk_size]
        block = m[:, cols]
        w1 = w1_distance(o, block)
        ed = energy_distance(o, block)
        out["w1"][cols] = w1
        out["ed"][cols] = ed
        out["cwed"][cols] = alpha * w1 + (1.0 - alpha) * ed
        out["struct"][cols] = struct_distance(o, block, pairs)
        out["mae"][cols] = mae_distance(o, block)
    return out


# --------------------------------------------------------------------------- scales and score
def _scales_from_distances(d: Mapping[str, np.ndarray], cwed_scale: str) -> Dict[str, float]:
    if cwed_scale not in ("w1", "cwed"):
        raise ValueError("cwed_scale must be 'w1' (as in the paper) or 'cwed'.")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)        # all-NaN slices give NaN
        raw = {"cwed": np.nanmedian(d["w1"] if cwed_scale == "w1" else d["cwed"]),
               "struct": np.nanmedian(d["struct"]),
               "mae": np.nanmedian(d["mae"])}
    if not all(np.isfinite(v) for v in raw.values()):
        raise ValueError("No valid variants to estimate the scales from.")
    return {k: max(float(v), SCALE_FLOOR) for k, v in raw.items()}


def estimate_scales(obs: ArrayLike, model: ArrayLike, lat: ArrayLike, lon: ArrayLike,
                    n_samples: int = DEFAULT_SCALE_SAMPLES, seed: Optional[int] = 0,
                    alpha: float = DEFAULT_ALPHA, k_neighbours: int = DEFAULT_NEIGHBOURS,
                    cwed_scale: str = "w1") -> Dict[str, float]:
    """Scales s_x for the skills S_x = exp(-D_x / s_x) (Sect. 2.4 of the paper).

    A fixed random sample of ``min(n_samples, n_variants)`` variants is drawn with ``seed``, and each
    scale is the median distance over the sample. With ``cwed_scale="w1"`` (the paper's choice) the
    CWED scale is the median Wasserstein-1 distance; with ``"cwed"`` it is the median CWED. Scales
    are floored at 1e-6, so a distance that is zero for the whole sample gives a skill of 1.
    """
    o = _obs_array(obs)
    m = _model_array(model, o.size)
    rng = np.random.default_rng(seed)
    n = int(min(n_samples, m.shape[1]))
    idx = rng.choice(m.shape[1], size=n, replace=False)
    d = component_distances(o, m[:, idx], lat, lon, alpha=alpha, k_neighbours=k_neighbours)
    return _scales_from_distances(d, cwed_scale)


def _scale_dict(scales: Union[Mapping[str, float], Sequence[float]]) -> Dict[str, float]:
    if isinstance(scales, Mapping):
        missing = set(COMPONENTS) - set(scales)
        if missing:
            raise ValueError(f"scales is missing {sorted(missing)}; give 'cwed', 'struct' and 'mae'.")
        values = [scales[c] for c in COMPONENTS]
    else:
        values = list(scales)
        if len(values) != 3:
            raise ValueError("scales must be (s_CWED, s_struct, s_MAE) or a dict with those keys.")
    if any((not np.isfinite(v)) or v <= 0 for v in values):
        raise ValueError("scales must be positive and finite.")
    return dict(zip(COMPONENTS, (float(v) for v in values)))


@dataclass
class SDAResult:
    """Result of :func:`sda_score` for n_variants model variants.

    Attributes
    ----------
    score : SDA score of each variant (0 to 1, higher is better; NaN for invalid variants).
    skills : skills S_cwed, S_struct and S_mae of each variant (keys 'cwed', 'struct', 'mae').
    distances : distances of each variant (keys 'w1', 'ed', 'cwed', 'struct', 'mae').
    scales : scales s_x used to turn distances into skills.
    weights : (w_CWED, w_struct, w_MAE).
    best_index : index of the variant with the highest score (first one if tied), or None.
    valid : True for variants whose values are all finite.
    """
    score: np.ndarray
    skills: Dict[str, np.ndarray]
    distances: Dict[str, np.ndarray]
    scales: Dict[str, float]
    weights: Tuple[float, float, float]
    alpha: float
    k_neighbours: int
    best_index: Optional[int]
    valid: np.ndarray

    @property
    def n_variants(self) -> int:
        return int(self.score.size)

    @property
    def best_score(self) -> float:
        return float("nan") if self.best_index is None else float(self.score[self.best_index])

    def ranking(self, top: Optional[int] = None) -> np.ndarray:
        """Indices of the valid variants from highest to lowest score (ties keep index order)."""
        idx = np.flatnonzero(self.valid)
        order = idx[np.argsort(-self.score[idx], kind="stable")]
        return order if top is None else order[:top]

    def variant(self, index: int) -> Dict[str, float]:
        """Score, skills and distances of one variant as a flat dict."""
        row = {"index": int(index), "sda_score": float(self.score[index])}
        row.update({f"S_{k}": float(v[index]) for k, v in self.skills.items()})
        row.update({f"D_{k}": float(v[index]) for k, v in self.distances.items()})
        return row

    def to_dataframe(self, top: Optional[int] = None):
        """Table of the best-ranked variants (requires pandas)."""
        import pandas as pd
        return pd.DataFrame([self.variant(i) for i in self.ranking(top)]).set_index("index")

    def __repr__(self) -> str:
        best = "none" if self.best_index is None else f"{self.best_index} (score {self.best_score:.3f})"
        return (f"SDAResult(n_variants={self.n_variants}, best={best}, weights={self.weights}, "
                f"scales={{{', '.join(f'{k}: {v:.4g}' for k, v in self.scales.items())}}})")


def sda_score(obs: ArrayLike, model: ArrayLike, lat: ArrayLike, lon: ArrayLike,
              weights: Sequence[float] = DEFAULT_WEIGHTS, alpha: float = DEFAULT_ALPHA,
              k_neighbours: int = DEFAULT_NEIGHBOURS,
              scales: Optional[Union[Mapping[str, float], Sequence[float]]] = None,
              n_scale_samples: int = DEFAULT_SCALE_SAMPLES, seed: Optional[int] = 0,
              cwed_scale: str = "w1", chunk_size: int = 20000) -> SDAResult:
    """SDA score of one or many model variants against observations at the same locations.

    Parameters
    ----------
    obs : (n_locations,) observed values (finite).
    model : (n_locations,) or (n_locations, n_variants) modelled values at the same locations.
    lat, lon : (n_locations,) coordinates used to find neighbours (degrees in the paper).
    weights : (w_CWED, w_struct, w_MAE), non-negative and summing to 1. Default (0.5, 0.3, 0.2).
    alpha : weight of W1 within CWED (the energy distance gets 1 - alpha). Default 0.5.
    k_neighbours : neighbours per location for the spatial-pattern component. Default 5.
    scales : optional scales (s_CWED, s_struct, s_MAE) or a dict with keys 'cwed', 'struct' and
        'mae'. If omitted they are estimated from the variants with :func:`estimate_scales`. Give
        them explicitly when scoring only a few variants, so that scores are comparable.
    n_scale_samples, seed, cwed_scale : passed to :func:`estimate_scales`.
    chunk_size : variants processed at a time (memory control for very large ensembles).
    """
    w = _check_weights(weights)
    o = _obs_array(obs)
    m = _model_array(model, o.size)
    la, lo = _coordinates(lat, lon, o.size)
    if o.size < 4:
        warnings.warn("Fewer than four locations: the value distribution and spatial pattern are "
                      "poorly defined (the paper requires at least four).", stacklevel=2)
    if scales is None:
        if m.shape[1] < 30:
            warnings.warn(f"Scales are estimated from only {m.shape[1]} variant(s). Pass scales= "
                          "from a larger sample (e.g. the whole ensemble) to make scores comparable.",
                          stacklevel=2)
        s = estimate_scales(o, m, la, lo, n_samples=n_scale_samples, seed=seed, alpha=alpha,
                            k_neighbours=k_neighbours, cwed_scale=cwed_scale)
    else:
        s = _scale_dict(scales)

    d = component_distances(o, m, la, lo, alpha=alpha, k_neighbours=k_neighbours,
                            chunk_size=chunk_size)
    normalised = {c: d[c] / s[c] for c in COMPONENTS}
    cost = w[0] * normalised["cwed"] + w[1] * normalised["struct"] + w[2] * normalised["mae"]
    score = np.exp(-cost)
    skills = {c: np.exp(-normalised[c]) for c in COMPONENTS}
    valid = np.isfinite(cost)
    best = int(np.flatnonzero(valid)[np.argmin(cost[valid])]) if valid.any() else None
    return SDAResult(score=score, skills=skills, distances=d, scales=s, weights=w, alpha=alpha,
                     k_neighbours=int(k_neighbours), best_index=best, valid=valid)
