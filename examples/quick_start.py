"""Quick start: score 2,000 synthetic model variants with the SDA score.

Run from the repository folder:  python examples/quick_start.py
"""
import sys
from pathlib import Path

import numpy as np

try:
    from sda_score import sda_score
except ImportError:                      # running from a clone without `pip install`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from sda_score import sda_score

rng = np.random.default_rng(0)
n_locations, n_variants = 40, 2000

# Observations at 40 locations: higher values towards the south
lat = rng.uniform(36, 60, n_locations)
lon = rng.uniform(-10, 30, n_locations)
obs = 0.05 + 0.003 * (60 - lat) + rng.gamma(2.0, 0.015, n_locations)

# Model variants with different overall level, spatial contrast and noise
level = rng.uniform(0.6, 1.4, n_variants)
contrast = rng.uniform(0.0, 2.0, n_variants)
anomaly = (obs - obs.mean())[:, None]
model = level * (obs.mean() + contrast * anomaly) + rng.normal(0, 0.01, (n_locations, n_variants))

result = sda_score(obs, model, lat, lon)          # default weights (0.5, 0.3, 0.2)
print(result)

best = result.best_index
print(f"\nBest variant: {best} (SDA score {result.best_score:.3f})")
print(f"  value-distribution skill S_CWED   = {result.skills['cwed'][best]:.3f}")
print(f"  spatial-pattern skill    S_struct = {result.skills['struct'][best]:.3f}")
print(f"  matched-location skill   S_MAE    = {result.skills['mae'][best]:.3f}")
print("\nTen best variants:", result.ranking(top=10))
