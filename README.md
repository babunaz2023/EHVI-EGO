# EHVI-EGO for Multi-Objective Bayesian Optimisation (DTLZ2)

A compact, reproducible implementation of **EHVI-EGO**: Efficient Global
Optimisation driven by the **Expected Hypervolume Improvement** (EHVI)
acquisition function. Gaussian-process surrogates are built with
[BoTorch](https://botorch.org/) / [GPyTorch](https://gpytorch.ai/), and the
benchmark problems and hypervolume indicator come from
[pymoo](https://pymoo.org/).

The default setup solves the **DTLZ2** benchmark with **5 decision variables**
and **2 objectives**.

![Example run](docs/example_run.png)

*Example run: 12 Sobol initial points + 60 EHVI-EGO iterations.
Left: hypervolume ratio against the true Pareto front. Right: evaluated points
and the obtained non-dominated set compared with the true front of DTLZ2.*

---

## Algorithm

At every iteration:

1. **Fit surrogates.** One independent GP per objective (`SingleTaskGP`,
   Matérn-5/2 kernel with ARD length-scales and a Gamma(3, 6) length-scale
   prior, standardised outputs), combined in a `ModelListGP`. Hyper-parameters
   are re-fitted on all data by maximising the marginal log-likelihood.
2. **Partition the objective space.** The non-dominated set of the observed
   points is used to build a box decomposition (`FastNondominatedPartitioning`)
   relative to the reference point.
3. **Maximise the acquisition.** `qLogExpectedHypervolumeImprovement`
   (a numerically stable log-form of EHVI, estimated with 128 quasi-Monte-Carlo
   samples) is maximised over the unit cube with multi-start L-BFGS-B
   (`optimize_acqf`, 10 restarts, 256 raw samples).
4. **Evaluate and update.** The selected point is evaluated on the true
   problem, appended to the data set and the hypervolume is recomputed.

### Minimisation vs. maximisation

BoTorch **maximises** while the pymoo test problems are **minimisation**
problems. The surrogates are therefore trained on **−F** and the acquisition
function uses the negated reference point **−r**. All files written to disk
(objective values, hypervolume) are in the original minimisation space, so
results can be compared directly with other optimisers.

### Performance indicator

The hypervolume (HV) of the non-dominated set is computed with pymoo using the
reference point **r = (1.1, 1.1)**. Results are reported as the
**HV ratio** = HV / HV(true PF). For 2-objective DTLZ2 the true Pareto front is
the quarter circle f₁² + f₂² = 1, so

```
HV(true PF) = r1 · r2 − π/4 = 1.21 − 0.7854 ≈ 0.4246
```

An HV ratio of 1.0 means the true front has been fully recovered.

---

## Installation

Python 3.9 or newer is required.

```bash
git clone https://github.com/<your-username>/EHVI-EGO-DTLZ2.git
cd EHVI-EGO-DTLZ2
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

```bash
# Full experiment: 11 independent runs x 300 iterations
python ehvi_ego_dtlz2.py

# Quick check (1 run, 5 iterations, fewer restarts / samples)
SMOKE_TEST=1 python ehvi_ego_dtlz2.py

# Custom number of runs / iterations
MAX_RUN=3 N_BATCH=100 python ehvi_ego_dtlz2.py

# Plot one run
python plot_results.py results/Zone_0 docs/example_run.png
```

### Configuration (environment variables)

| Variable        | Default        | Meaning                                           |
|-----------------|----------------|---------------------------------------------------|
| `MAX_RUN`       | `11`           | Number of independent runs (seeds 0 … MAX_RUN−1)  |
| `N_BATCH`       | `300`          | EHVI-EGO iterations (evaluations) per run         |
| `EHVI_INIT_DIR` | `initial_data` | Folder with initial designs (see below)           |
| `EHVI_OUTPUT`   | `results`      | Output folder                                     |
| `SMOKE_TEST`    | unset          | If set: 1 run, 5 iterations, light settings       |

Problem settings (`N_VAR`, `N_OBJ`, reference point) are constants at the top
of `ehvi_ego_dtlz2.py`.

### Initial data

For run `i`, the script looks for

```
initial_data/zone_{i}_X.csv   # n x 5 decision variables in [0, 1]
initial_data/zone_{i}_F.csv   # n x 2 objective values
```

(comma-separated, no header). This lets every compared algorithm start from the
same initial design. If the files are missing, a scrambled Sobol design of
2·(d+1) = 12 points (seed `i`) is generated and evaluated instead.

### Output

For each run `i`, the folder `results/Zone_{i}/` contains:

| File                      | Content                                              |
|---------------------------|------------------------------------------------------|
| `cumulative_X.csv`        | All evaluated decision vectors (initial + new)       |
| `cumulative_F.csv`        | Their objective values                               |
| `HyperVolume.csv`         | `Iteration, HV_Ratio` (iteration 0 = initial design) |
| `iteration_{k}_X/F.csv`   | Point selected at iteration *k*                      |

---

## Repository structure

```
.
├── ehvi_ego_dtlz2.py   # EHVI-EGO optimiser
├── plot_results.py     # Convergence and Pareto-front plot for one run
├── requirements.txt
├── docs/
│   └── example_run.png
├── LICENSE
└── README.md
```

## Adapting to other problems

Replace the problem and the reference point near the top of the script, e.g.

```python
from pymoo.problems.many import DTLZ2
problem = DTLZ2(n_var=5, n_obj=2)
REF_POINT_MIN = torch.tensor([1.1, 1.1], **tkwargs)
HV_PF = ...   # hypervolume of the true Pareto front for this reference point
```

Exact hypervolume computation and EHVI become expensive as the number of
objectives grows. EHVI is most practical for roughly 2–4 objectives.

## References

- M. Emmerich, K. Giannakoglou, B. Naujoks, "Single- and multiobjective
  evolutionary optimization assisted by Gaussian random field metamodels",
  *IEEE Trans. Evolutionary Computation*, 10(4), 2006.
- S. Daulton, M. Balandat, E. Bakshy, "Differentiable Expected Hypervolume
  Improvement for Parallel Multi-Objective Bayesian Optimization",
  *NeurIPS*, 2020.
- S. Ament, S. Daulton, D. Eriksson, M. Balandat, E. Bakshy, "Unexpected
  Improvements to Expected Improvement for Bayesian Optimization",
  *NeurIPS*, 2023.
- K. Deb, L. Thiele, M. Laumanns, E. Zitzler, "Scalable Test Problems for
  Evolutionary Multiobjective Optimization", in *Evolutionary Multiobjective
  Optimization*, Springer, 2005.

## License

Released under the MIT License. See [LICENSE](LICENSE).
