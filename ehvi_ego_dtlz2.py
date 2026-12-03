"""
EHVI-EGO: Efficient Global Optimisation with (log) Expected Hypervolume
Improvement, applied to the DTLZ2 benchmark (n_var=5, n_obj=2).

Usage:
    python ehvi_ego_dtlz2.py
    SMOKE_TEST=1 python ehvi_ego_dtlz2.py          # quick check
    MAX_RUN=3 N_BATCH=100 python ehvi_ego_dtlz2.py

Important: BoTorch MAXIMISES, pymoo test problems are MINIMISED.
The GP models are therefore trained on -F and the acquisition uses -ref_point.
Everything that is saved to disk (F files, hypervolume) stays in the original
minimisation space, so results are directly comparable with MOBPSO.
"""
import os
import math
import time
import warnings

import numpy as np
import pandas as pd
import torch
import gpytorch
from botorch import fit_gpytorch_mll
from botorch.acquisition.multi_objective.logei import qLogExpectedHypervolumeImprovement
from botorch.models.gp_regression import SingleTaskGP
from botorch.models.model_list_gp_regression import ModelListGP
from botorch.models.transforms import Standardize
from botorch.optim.optimize import optimize_acqf
from botorch.sampling.normal import SobolQMCNormalSampler
from botorch.utils.multi_objective.box_decompositions import FastNondominatedPartitioning
from botorch.utils.sampling import draw_sobol_samples
from botorch.utils.transforms import unnormalize, normalize
from gpytorch.mlls.sum_marginal_log_likelihood import SumMarginalLogLikelihood
from pymoo.indicators.hv import HV
from pymoo.problems.many import DTLZ2
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

warnings.filterwarnings("ignore", category=gpytorch.utils.warnings.NumericalWarning)

tkwargs = {
    "dtype": torch.double,
    "device": torch.device("cuda" if torch.cuda.is_available() else "cpu"),
}
torch.set_default_dtype(torch.double)

SMOKE_TEST = os.environ.get("SMOKE_TEST")
BATCH_SIZE = 1
NUM_RESTARTS = 10 if not SMOKE_TEST else 2
RAW_SAMPLES = 256 if not SMOKE_TEST else 32
MC_SAMPLES = 128 if not SMOKE_TEST else 32

# ---------------------------------------------------------------- problem ----
N_VAR, N_OBJ = 5, 2
problem = DTLZ2(n_var=N_VAR, n_obj=N_OBJ)

# Reference point in the ORIGINAL (minimisation) space. DTLZ2 PF lies in [0,1]^2.
REF_POINT_MIN = torch.tensor([1.1] * N_OBJ, **tkwargs)
# BoTorch works on -F, so the reference point is negated as well.
REF_POINT_MAX = -REF_POINT_MIN

problem_bounds = torch.tensor(
    np.array([problem.xl, problem.xu], dtype=float), **tkwargs
)
standard_bounds = torch.zeros(2, N_VAR, **tkwargs)
standard_bounds[1] = 1

# True PF of 2-obj DTLZ2 is the quarter circle f1^2 + f2^2 = 1, so
# HV(PF) = r1 * r2 - pi/4  (for r >= 1 in both objectives).
HV_PF = float(REF_POINT_MIN.prod()) - math.pi / 4  # = 0.42460 for r = 1.1

max_run = int(os.environ.get("MAX_RUN", 11 if not SMOKE_TEST else 1))
N_BATCH = int(os.environ.get("N_BATCH", 300 if not SMOKE_TEST else 5))
N_INIT_FALLBACK = 2 * (N_VAR + 1)  # used only if MOBPSO initial data is missing

# Folder with initial designs zone_{i}_X.csv / zone_{i}_F.csv (optional)
INIT_DATA_DIR = os.environ.get("EHVI_INIT_DIR", "initial_data")
# Where results are written
OUTPUT_DIR = os.environ.get("EHVI_OUTPUT", "results")


# ---------------------------------------------------------------- helpers ----
def get_csv_data(filename):
    df = pd.read_csv(filename, header=None)
    return torch.tensor(df.values, **tkwargs)


def write_csv_file(tensor_data, filename):
    pd.DataFrame(tensor_data.cpu().numpy()).to_csv(filename, header=False, index=False)


def evaluate(x):
    """Evaluate the (minimisation) problem; returns F in the original space."""
    return torch.tensor(problem.evaluate(x.cpu().numpy()), **tkwargs)


def save_iteration_solution(new_x, new_obj, iteration, output_path):
    write_csv_file(new_x, os.path.join(output_path, f"iteration_{iteration}_X.csv"))
    write_csv_file(new_obj, os.path.join(output_path, f"iteration_{iteration}_F.csv"))


def calculate_hv(F, ref_point):
    """Hypervolume of the non-dominated set of F (minimisation)."""
    F_np = F.cpu().numpy()
    front = F_np[NonDominatedSorting().do(F_np, only_non_dominated_front=True)]
    return HV(ref_point=ref_point.cpu().numpy())(front)


def generate_initial_data(index):
    """Load MOBPSO initial data; fall back to a Sobol design if it is missing."""
    x_file = os.path.join(INIT_DATA_DIR, f"zone_{index}_X.csv")
    f_file = os.path.join(INIT_DATA_DIR, f"zone_{index}_F.csv")
    if os.path.exists(x_file) and os.path.exists(f_file):
        train_x = get_csv_data(x_file)
        train_obj = get_csv_data(f_file)
        assert train_x.shape[1] == N_VAR, f"{x_file}: expected {N_VAR} columns"
        assert train_obj.shape[1] == N_OBJ, f"{f_file}: expected {N_OBJ} columns"
    else:
        print(f"  [info] {x_file} not found -> using {N_INIT_FALLBACK} Sobol points")
        train_x = draw_sobol_samples(
            bounds=problem_bounds, n=N_INIT_FALLBACK, q=1, seed=index
        ).squeeze(1)
        train_obj = evaluate(train_x)
    return train_x, train_obj


def initialize_model(train_x, train_obj):
    """One GP per objective, trained on the NEGATED objectives (maximisation)."""
    train_x_norm = normalize(train_x, problem_bounds)
    train_y = -train_obj
    models = []
    for i in range(N_OBJ):
        models.append(
            SingleTaskGP(
                train_x_norm,
                train_y[..., i : i + 1],
                covar_module=gpytorch.kernels.ScaleKernel(
                    gpytorch.kernels.MaternKernel(
                        nu=2.5,
                        ard_num_dims=N_VAR,
                        lengthscale_prior=gpytorch.priors.GammaPrior(3.0, 6.0),
                    )
                ),
                outcome_transform=Standardize(m=1),
            ).to(tkwargs["device"])
        )
    model = ModelListGP(*models)
    mll = SumMarginalLogLikelihood(model.likelihood, model)
    return mll, model


def optimize_qehvi_and_get_observation(model, train_obj, sampler):
    # Partition the dominated region using the OBSERVED Pareto front (max space).
    partitioning = FastNondominatedPartitioning(ref_point=REF_POINT_MAX, Y=-train_obj)
    acq_func = qLogExpectedHypervolumeImprovement(
        model=model,
        ref_point=REF_POINT_MAX,
        partitioning=partitioning,
        sampler=sampler,
    )
    candidates, _ = optimize_acqf(
        acq_function=acq_func,
        bounds=standard_bounds,
        q=BATCH_SIZE,
        num_restarts=NUM_RESTARTS,
        raw_samples=RAW_SAMPLES,
        options={"batch_limit": 5, "maxiter": 200},
        sequential=True,
    )
    new_x = unnormalize(candidates.detach(), bounds=problem_bounds)
    new_obj = evaluate(new_x)
    return new_x, new_obj


# -------------------------------------------------------------- main loop ----
if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"DTLZ2 n_var={N_VAR} n_obj={N_OBJ} | ref={REF_POINT_MIN.tolist()} | "
          f"HV(PF)={HV_PF:.6f}")

    for index in range(max_run):
        print(f"\n{'=' * 60}\nStarting Run {index + 1}/{max_run}\n{'=' * 60}")
        torch.manual_seed(index)
        np.random.seed(index)
        start_time = time.time()

        train_x, train_obj = generate_initial_data(index)
        initial_size = train_x.shape[0]
        hv0 = calculate_hv(train_obj, REF_POINT_MIN) / HV_PF
        print(f"Initial data: {initial_size} points | HV ratio {hv0:.6f}")

        output_path = os.path.join(OUTPUT_DIR, f"Zone_{index}")
        os.makedirs(output_path, exist_ok=True)
        cumulative_x_path = os.path.join(output_path, "cumulative_X.csv")
        cumulative_f_path = os.path.join(output_path, "cumulative_F.csv")
        hv_file = os.path.join(output_path, "HyperVolume.csv")
        write_csv_file(train_x, cumulative_x_path)
        write_csv_file(train_obj, cumulative_f_path)

        sampler = SobolQMCNormalSampler(sample_shape=torch.Size([MC_SAMPLES]), seed=index)
        hv_data = [[0, hv0]]
        model = None

        for iteration in range(1, N_BATCH + 1):
            iter_start = time.time()

            # Refit on all data collected so far
            new_mll, new_model = initialize_model(train_x, train_obj)
            try:
                with gpytorch.settings.max_cholesky_size(2000), \
                        gpytorch.settings.cholesky_jitter(1e-4):
                    fit_gpytorch_mll(new_mll)
                model = new_model
            except Exception as e:
                print(f"  WARNING: GP fit failed at iteration {iteration}: {e}")
                if model is None:  # nothing to fall back on: use unfitted model
                    model = new_model

            new_x, new_obj = optimize_qehvi_and_get_observation(model, train_obj, sampler)
            save_iteration_solution(new_x, new_obj, iteration, output_path)

            train_x = torch.cat([train_x, new_x])
            train_obj = torch.cat([train_obj, new_obj])

            hv_ratio = float(calculate_hv(train_obj, REF_POINT_MIN) / HV_PF)
            hv_data.append([iteration, hv_ratio])

            if iteration % 10 == 0 or iteration == N_BATCH:
                write_csv_file(train_x, cumulative_x_path)
                write_csv_file(train_obj, cumulative_f_path)
                pd.DataFrame(hv_data, columns=["Iteration", "HV_Ratio"]).to_csv(hv_file, index=False)

            if iteration % 10 == 0 or iteration == 1 or SMOKE_TEST:
                elapsed = time.time() - start_time
                remaining = elapsed / iteration * (N_BATCH - iteration)
                print(f"  Iter {iteration:3d}/{N_BATCH} | Data: {train_x.shape[0]} | "
                      f"new F: {np.round(new_obj.cpu().numpy().ravel(), 4)} | "
                      f"HV: {hv_ratio:.6f} | {time.time() - iter_start:.1f}s | "
                      f"Remaining: {remaining / 60:.1f}min")

        write_csv_file(train_x, cumulative_x_path)
        write_csv_file(train_obj, cumulative_f_path)
        pd.DataFrame(hv_data, columns=["Iteration", "HV_Ratio"]).to_csv(hv_file, index=False)

        print(f"\nFinal data size: {train_x.shape[0]} (expected {initial_size + N_BATCH})")
        print(f"Run {index + 1} completed in {(time.time() - start_time) / 60:.2f} min")

    print("\n" + "=" * 60 + "\nAll runs completed!\n" + "=" * 60)
