# SDA score: Spatial Distribution Agreement
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24980493.svg)](https://doi.org/10.5281/zenodo.24980493)

The **SDA score** evaluates model values against observations made at a set of locations, such as
ground-based measurement networks, satellite retrievals or ship tracks. It rewards three properties at once:

| Component | Question it answers | Distance used |
|---|---|---|
| **Value distribution** | Does the model produce the observed mix of low, medium and high values, wherever they occur? | CWED: Wasserstein-1 + energy distance |
| **Spatial pattern** | Are high and low values in the right places relative to one another? | Differences between neighbouring locations |
| **Matched locations** | Is the value at each location close to the observed one, including any overall bias? | Mean absolute error |

It is designed for **ranking and selecting among many model variants**, for example the members of a
perturbed parameter ensemble, when all three properties matter. This package implements the method
of Ghosh et al. (*Technical note: Spatial Distribution Agreement (SDA) score for evaluating both the
distribution and location of environmental model values*, Atmospheric Chemistry and Physics,
submitted). The default settings are those used in the paper.

### Why not just use MSE or a distribution distance?

Common metrics each look at one property, and can be fooled on the others:

* **Equal mean squared error, different distributions.** A model that is too high by the same amount
  everywhere and a model that is nearly flat can have exactly the same MSE.
* **Same distribution, wrong places.** Shuffling the observed values among the locations leaves the
  histogram unchanged. Every distribution-only metric (Wasserstein, energy distance, histogram
  overlap, KL divergence) then calls the shuffled field a perfect match. The SDA score does not:
  in the paper's example it gives the shuffled field 0.59 out of 1. The demo notebook reproduces this.

![Selecting the best of 20,000 synthetic model variants with the SDA score, MSE and CWED](docs/demo_selection.png)

*Choosing one of 20,000 synthetic model variants (see the [demo notebook](examples/SDA_score_demo.ipynb)).
The SDA-score choice keeps all three component skills reasonably high (f). The MSE choice has the
worst value distribution, and the CWED choice the largest error at matched locations.*

## Installation

```bash
pip install git+https://github.com/Kunal198/sda-score.git
```

or, to run the demo and tests:

```bash
git clone https://github.com/Kunal198/sda-score.git
cd sda-score
pip install -e ".[demo,test]"
```

The package needs Python 3.8 or later, NumPy and SciPy. The demo also uses matplotlib, pandas and Jupyter.

## Quick start

```python
import numpy as np
from sda_score import sda_score

# obs:   observed values,                shape (n_locations,)
# model: modelled values, same locations, shape (n_locations, n_variants)
# lat, lon: coordinates of the locations, shape (n_locations,)
result = sda_score(obs, model, lat, lon)

result.best_index            # variant with the highest SDA score
result.best_score            # its score (0 to 1, higher is better)
result.score                 # SDA score of every variant
result.skills["cwed"]        # value-distribution skill of every variant
result.skills["struct"]      # spatial-pattern skill
result.skills["mae"]         # matched-location skill
result.ranking(top=10)       # indices of the ten best variants
result.to_dataframe(top=10)  # the same as a table (needs pandas)
```

Try `python examples/quick_start.py`, or open
[`examples/SDA_score_demo.ipynb`](examples/SDA_score_demo.ipynb) for a full walk-through.

## How the score is calculated

For observations $o_i$ at locations $i = 1, \ldots, N$ and model variant $k$ with values $m_{i,k}$:

**1. Value distribution.** The Wasserstein-1 distance from 19 quantiles, $P = \lbrace 0.05, 0.10, \ldots, 0.95 \rbrace$,
and the energy distance over all pairs of values are combined into CWED:

$$D_{\mathrm{W1}} = \frac{1}{19}\sum_{p\in P}\left|Q_{m}(p) - Q_{o}(p)\right|, \qquad
D_{\mathrm{ED}} = \Big[\tfrac{1}{N^2}\big(2\textstyle\sum_{i,j}|m_i - o_j| - \sum_{i,j}|m_i - m_j| - \sum_{i,j}|o_i - o_j|\big)\Big]^{1/2}$$

$$D_{\mathrm{CWED}} = \alpha\, D_{\mathrm{W1}} + (1-\alpha)\, D_{\mathrm{ED}}, \qquad \alpha = 0.5$$

**2. Spatial pattern.** Each location is linked to its five nearest neighbours (or to all other
locations if there are fewer than six). Over these directed pairs $E$, with weights $\omega_{ij} = 1/(d_{ij} + 10^{-6})$:

$$D_{\mathrm{struct}} = \frac{\sum_{(i,j)\in E}\omega_{ij}\,\big|(m_i - m_j) - (o_i - o_j)\big|}{\sum_{(i,j)\in E}\omega_{ij}}$$

**3. Matched locations.**

$$D_{\mathrm{MAE}} = \frac{1}{N}\sum_{i}|m_i - o_i|$$

**4. Skills and score.** Each distance becomes a skill between 0 and 1. The scale $s_x$ is the median
distance over a fixed random sample of up to 300 variants (the median $D_{\mathrm{W1}}$ is used for
CWED, as in the paper). The skills are then combined as a weighted geometric mean:

$$S_x = \exp(-D_x/s_x), \qquad S_{\mathrm{SDA}} = S_{\mathrm{CWED}}^{\,w_{\mathrm{CWED}}}\; S_{\mathrm{struct}}^{\,w_{\mathrm{struct}}}\; S_{\mathrm{MAE}}^{\,w_{\mathrm{MAE}}}$$

The default weights are $(w_{\mathrm{CWED}}, w_{\mathrm{struct}}, w_{\mathrm{MAE}}) = (0.5, 0.3, 0.2)$.
The best variant is the one with the highest $S_{\mathrm{SDA}}$.

## Options

`sda_score(obs, model, lat, lon, **options)`

| Option | Default | Meaning |
|---|---|---|
| `weights` | `(0.5, 0.3, 0.2)` | $(w_{\mathrm{CWED}}, w_{\mathrm{struct}}, w_{\mathrm{MAE}})$, non-negative and summing to 1. `(1, 0, 0)` ranks variants exactly like CWED. |
| `alpha` | `0.5` | Weight of Wasserstein-1 within CWED. `1` gives W1 only, `0` gives the energy distance only. |
| `k_neighbours` | `5` | Neighbours per location for the spatial-pattern component. |
| `scales` | estimated | `(s_CWED, s_struct, s_MAE)` or a dict with keys `cwed`, `struct` and `mae`. Give these when scoring only a few models (see below). |
| `n_scale_samples` | `300` | Number of variants sampled to estimate the scales. |
| `seed` | `0` | Random seed for that sample, so results are reproducible. |
| `cwed_scale` | `"w1"` | `"w1"` uses the median W1 as the CWED scale (paper); `"cwed"` uses the median CWED. |
| `chunk_size` | `20000` | Number of variants processed at a time, to control memory use. |

The individual distances are also available: `w1_distance`, `energy_distance`, `cwed_distance`,
`struct_distance` (with `neighbour_pairs`), `mae_distance`, `component_distances` and `estimate_scales`.

## Good to know

* **The scales come from the variants you score.** The skills are therefore relative to that set of
  variants. To compare a few models, or to compare across different runs, estimate the scales once
  from a large set and pass them in:
  ```python
  from sda_score import estimate_scales
  scales = estimate_scales(obs, ensemble, lat, lon)
  result = sda_score(obs, my_models, lat, lon, scales=scales)
  ```
* **Weights express priorities.** The weights state what matters in your application. Choose them
  before looking at the results, and check how sensitive your selection is to them (demo, section 4).
  Only the ratios $w_x/s_x$ affect the ranking.
* **Neighbours are found in the coordinates you give.** The paper uses latitude and longitude in
  degrees, which exaggerates east–west distances at high latitudes. You can pass projected
  coordinates (for example kilometres) as `lat` and `lon` instead.
* **Missing values.** Observations must be finite, so remove locations without observations first.
  A variant with a missing value at any location gets a score of NaN and is never selected.
* **At least four locations are recommended.** With fewer, the value distribution and spatial
  pattern are poorly defined.
* **It is not a probabilistic score.** The SDA score compares one set of values per variant with the
  observations. To evaluate forecast probability distributions, use a proper scoring rule such as
  the CRPS.
* **Speed.** In our tests, about 3 s for 200,000 variants at 63 locations (roughly 15 s for 900,000).

## Demo notebook

[`examples/SDA_score_demo.ipynb`](examples/SDA_score_demo.ipynb) covers:

1. a quick start,
2. the paper's example of the same values at the wrong locations (SDA score 0.59),
3. choosing the best of 20,000 model variants, compared with MSE and CWED,
4. the effect of changing the weights,
5. using your own data from a CSV file.

## Tests

```bash
pytest
```

The tests check the distances against direct formulas and reproduce the paper's permutation example.

## Citation

If you use the SDA score, please cite the paper (details will be updated on publication):

> Ghosh, K., Regayre, L. A., Prévost, L., Owen, J., Johnson, J. S., and Carslaw, K. S.: Technical
> note: Spatial Distribution Agreement (SDA) score for evaluating both the distribution and location
> of environmental model values, Atmos. Chem. Phys., submitted, 2026.

GitHub's "Cite this repository" button uses [`CITATION.cff`](CITATION.cff).

## Licence

MIT, see [`LICENSE`](LICENSE).

## Contact

Kunal Ghosh, University of Leeds (k.ghosh@leeds.ac.uk)
