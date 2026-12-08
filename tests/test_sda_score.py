import warnings

import numpy as np
import pytest

from sda_score import (
    component_distances, energy_distance, estimate_scales, mae_distance, neighbour_pairs,
    sda_score, struct_distance, w1_distance,
)


def random_case(n=40, k=500, seed=1):
    rng = np.random.default_rng(seed)
    lat = rng.uniform(35, 60, n)
    lon = rng.uniform(-10, 30, n)
    obs = 0.05 + 0.002 * (60 - lat) + rng.gamma(2.0, 0.02, n)
    model = obs[:, None] * rng.uniform(0.6, 1.4, k) + rng.normal(0, 0.03, (n, k))
    return obs, np.abs(model), lat, lon


def test_energy_distance_matches_all_pairs_formula():
    obs, model, _, _ = random_case(n=25, k=40)
    fast = energy_distance(obs, model)
    for c in range(model.shape[1]):
        m = model[:, c]
        xy = np.mean(np.abs(m[:, None] - obs[None, :]))
        xx = np.mean(np.abs(m[:, None] - m[None, :]))
        yy = np.mean(np.abs(obs[:, None] - obs[None, :]))
        assert fast[c] == pytest.approx(np.sqrt(max(2 * xy - xx - yy, 0.0)), abs=1e-12)


def test_w1_uses_19_quantiles():
    obs, model, _, _ = random_case(n=30, k=10)
    q = np.linspace(0.05, 0.95, 19)
    expected = [np.mean(np.abs(np.quantile(model[:, c], q) - np.quantile(obs, q))) for c in range(10)]
    assert np.allclose(w1_distance(obs, model), expected)


def test_perfect_model_scores_one():
    obs, _, lat, lon = random_case()
    result = sda_score(obs, obs, lat, lon, scales=(0.01, 0.01, 0.01))
    assert result.score[0] == pytest.approx(1.0)
    for value in result.distances.values():
        assert value[0] == pytest.approx(0.0, abs=1e-12)


def test_permutation_keeps_distribution_but_not_location():
    obs, _, lat, lon = random_case(n=50)
    permuted = obs[np.random.default_rng(3).permutation(obs.size)]
    d = component_distances(obs, permuted, lat, lon)
    assert d["w1"][0] == pytest.approx(0.0, abs=1e-12)
    assert d["ed"][0] == pytest.approx(0.0, abs=1e-7)
    assert d["struct"][0] > 0 and d["mae"][0] > 0


def test_uniform_offset_does_not_change_spatial_pattern():
    obs, _, lat, lon = random_case()
    pairs = neighbour_pairs(lat, lon)
    assert struct_distance(obs, obs + 0.1, pairs)[0] == pytest.approx(0.0, abs=1e-12)
    assert mae_distance(obs, obs + 0.1)[0] == pytest.approx(0.1)


def test_few_locations_use_all_other_locations_as_neighbours():
    lat = np.array([40.0, 41.0, 45.0, 50.0])
    lon = np.array([0.0, 2.0, 5.0, 10.0])
    pairs = neighbour_pairs(lat, lon, k=5)
    assert len(pairs.i) == 4 * 3
    assert np.all(pairs.i != pairs.j)


def test_invalid_variants_are_never_selected():
    obs, model, lat, lon = random_case(k=200)
    model[0, 7] = np.nan
    result = sda_score(obs, model, lat, lon)
    assert np.isnan(result.score[7]) and not result.valid[7]
    assert result.best_index != 7
    assert result.best_index == int(np.nanargmax(result.score))


def test_full_weight_on_cwed_ranks_like_cwed():
    obs, model, lat, lon = random_case(k=300)
    result = sda_score(obs, model, lat, lon, weights=(1.0, 0.0, 0.0))
    assert result.best_index == int(np.argmin(result.distances["cwed"]))


def test_bad_inputs_raise():
    obs, model, lat, lon = random_case(k=5)
    with pytest.raises(ValueError):
        sda_score(obs, model, lat, lon, weights=(0.5, 0.5, 0.5))
    with pytest.raises(ValueError):
        sda_score(obs, model.T, lat, lon)
    bad = obs.copy()
    bad[0] = np.nan
    with pytest.raises(ValueError):
        sda_score(bad, model, lat, lon)


def test_reproduces_paper_permutation_example():
    """Sect. 3.2 of the paper: same 72 values reassigned among the locations -> SDA score 0.59."""
    rng = np.random.default_rng(595)
    n = 72
    lon = rng.uniform(-11.0, 31.0, n)
    lat = rng.uniform(35.0, 59.0, n)
    trend = 0.5 * (lon + 11.0) / 42.0 + 0.5 * (59.0 - lat) / 24.0
    obs = np.clip(0.06 + 0.17 * trend + rng.normal(0.0, 0.008, n), 0.05, 0.25)
    permuted = obs[np.random.default_rng(281).permutation(n)]
    rng = np.random.default_rng(2026)
    candidates = np.column_stack([obs[rng.permutation(n)] for _ in range(300)])

    scales = estimate_scales(obs, candidates, lat, lon)
    result = sda_score(obs, permuted, lat, lon, scales=scales)
    assert result.distances["cwed"][0] == pytest.approx(0.0, abs=1e-7)
    assert round(result.distances["mae"][0], 3) == 0.038
    assert round(result.distances["struct"][0], 3) == 0.048
    assert round(result.skills["mae"][0], 2) == 0.39
    assert round(result.skills["struct"][0], 2) == 0.32
    assert round(result.score[0], 2) == 0.59


def test_warns_when_scales_come_from_few_variants():
    obs, model, lat, lon = random_case(k=3)
    with pytest.warns(UserWarning):
        sda_score(obs, model, lat, lon)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sda_score(obs, model, lat, lon, scales=(0.02, 0.02, 0.02))
