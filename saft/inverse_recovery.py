"""Parent-free element-stratified Generalized Gaussian blind dose estimation and bracketed coordinate bisection.

Implements the exact numerical algorithms analyzed in the manuscript:
1. Binary64 zero-data-gradient coupled Adam / AMSGrad forward recurrences (`coupled_zero_grad_trajectories`)
   and decoupled AdamW multiplicative retention (`decoupled_zero_grad_retention`).
2. Strictly increasing normal-float branch extraction (`invertible_branch`) above `max(2^-126, y_k, max_{i<k} |y_i|)`.
3. Element-stratified Generalized Gaussian blind step estimation (`fit_stratified_gennorm_dose`) on an 8,193-point
   log grid across 281 integer step candidates using 4 calibration quantiles and 7 held-out test quantiles.
4. Coordinate-wise 24-round bracketed bisection (`recover_coordinates_bracketed`)
   on a 65,537-node log grid, preserving exact binary32 bit patterns on censored/subnormal entries.
"""
from __future__ import annotations

from typing import Dict, Iterable, Mapping, Sequence, Tuple
import numpy as np
from scipy.stats import gennorm, norm, t as student_t_dist

QUANTILE_GRID = np.array([0.05, 0.10, 0.15, 0.25, 0.35, 0.50, 0.65, 0.75, 0.85, 0.90, 0.95], dtype=np.float64)
CALIBRATION_INDICES = np.array([3, 5, 7, 9], dtype=int)
TEST_INDICES = np.array([0, 1, 2, 4, 6, 8, 10], dtype=int)
SHAPE_GRID = np.array([0.4, 0.5, 0.65, 0.8, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0], dtype=np.float64)
LOG_GG_TEMPLATES = np.log(gennorm.ppf((1.0 + QUANTILE_GRID[None, :]) / 2.0, SHAPE_GRID[:, None]))

DOSE_CANDIDATES = np.unique(
    np.r_[np.arange(0, 1001, 10, dtype=int), np.rint(np.geomspace(1010, 50000, 180)).astype(int)]
)
FIT_GRID_POINTS = 8193
INVERSE_GRID_POINTS = 65537
ABS_TOL = 1e-10
REL_TOL = 1e-5
FP32_NORMAL_FLOOR = float(np.finfo(np.float32).tiny)  # 2^-126


def coupled_zero_grad_trajectories(
    magnitudes: np.ndarray,
    steps: Iterable[int],
    *,
    lr: float = 1e-4,
    decay: float = 5e-7,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    amsgrad: bool = True,
):
    """Advance nonnegative initial magnitudes through coupled L2 adaptive steps with zero data gradient.

    Note: `amsgrad=True` matches MACE's default coupled Adam schedule (`Adam(..., amsgrad=True)`),
    whereas standard coupled Adam schedules (CHGNet and SevenNet-0) pass `amsgrad=False`.
    """
    step_set = {int(s) for s in steps}
    if not step_set or min(step_set) < 0 or lr <= 0.0 or decay <= 0.0:
        raise ValueError("Positive lr/decay and nonnegative candidate steps are required.")
    w = np.array(magnitudes, dtype=np.float64, copy=True)
    m = np.zeros_like(w)
    v = np.zeros_like(w)
    vmax = np.zeros_like(w)
    if 0 in step_set:
        yield 0, w.copy()
    max_step = max(step_set)
    for t in range(1, max_step + 1):
        g = decay * w
        m = beta1 * m + (1.0 - beta1) * g
        v = beta2 * v + (1.0 - beta2) * (g * g)
        denom_v = v
        if amsgrad:
            np.maximum(vmax, v, out=vmax)
            denom_v = vmax
        m_hat = m / (1.0 - beta1**t)
        v_hat = denom_v / (1.0 - beta2**t)
        w = w - lr * m_hat / (np.sqrt(v_hat) + eps)
        if t in step_set:
            yield t, w.copy()


def decoupled_zero_grad_retention(
    weights: np.ndarray,
    steps: int,
    *,
    lr: float = 1e-4,
    weight_decay: float = 5e-7,
) -> np.ndarray:
    """Closed-form zero-data-gradient AdamW multiplicative retention `(1 - lr * weight_decay)^steps`."""
    if steps < 0 or lr <= 0.0 or weight_decay < 0.0:
        raise ValueError("Nonnegative steps/weight_decay and positive lr required.")
    factor = (1.0 - lr * weight_decay) ** int(steps)
    return (np.asarray(weights, dtype=np.float64) * factor).astype(weights.dtype)


def invertible_branch(x_grid: np.ndarray, y_terminal: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """Extract the strictly increasing positive normal-float branch above preceding nonmonotone excursions."""
    bad = np.flatnonzero((y_terminal <= 0.0) | np.r_[False, np.diff(y_terminal) <= 0.0])
    k = int(bad[-1] + 1) if bad.size else 0
    if k + 2 >= len(y_terminal):
        return x_grid[:0], y_terminal[:0], float("inf")
    prefix_max = float(np.abs(y_terminal[:k]).max(initial=0.0))
    floor = max(FP32_NORMAL_FLOOR, float(y_terminal[k]), prefix_max)
    return x_grid[k:], y_terminal[k:], floor


def fit_stratified_gennorm_from_quantiles(
    obs_quantiles: np.ndarray,
    *,
    lr: float = 1e-4,
    decay: float = 5e-7,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    amsgrad: bool = True,
    candidates: np.ndarray = DOSE_CANDIDATES,
) -> Dict[str, object]:
    """Estimate coupled-decay step count directly from an `(S, 11)` array of eligible row quantiles on `QUANTILE_GRID`."""
    obs = np.asarray(obs_quantiles, dtype=np.float64)
    if obs.ndim != 2 or obs.shape[1] != QUANTILE_GRID.size or obs.shape[0] == 0:
        return {
            "status": "UNIDENTIFIABLE",
            "eligible_strata": 0,
            "best": None,
            "profile": [],
        }
    upper = float(obs[:, -1].max() + 2.0 * float(np.max(candidates)) * lr + 10.0)
    x0 = np.geomspace(1e-38, upper, FIT_GRID_POINTS)
    profile = []

    for n_steps, w_term in coupled_zero_grad_trajectories(
        x0, candidates, lr=lr, decay=decay, beta1=beta1, beta2=beta2, eps=eps, amsgrad=amsgrad
    ):
        x_br, y_br, floor = invertible_branch(x0, w_term)
        if x_br.size == 0:
            continue
        viable = (obs[:, 0] > floor) & (obs[:, -1] <= y_br[-1])
        if not np.any(viable):
            continue
        u_hat = np.log(np.interp(obs[viable], y_br, x_br))
        resid = u_hat[:, None, :] - LOG_GG_TEMPLATES[None, :, :]
        mu_hat = resid[:, :, CALIBRATION_INDICES].mean(axis=2)
        sq_err = (resid - mu_hat[:, :, None]) ** 2
        best_shape_idx = sq_err[:, :, CALIBRATION_INDICES].mean(axis=2).argmin(axis=1)
        test_mse = sq_err[np.arange(len(best_shape_idx)), best_shape_idx][:, TEST_INDICES].mean(axis=1)

        all_losses = np.full(len(obs), np.inf, dtype=np.float64)
        all_losses[viable] = test_mse
        med_loss = float(np.median(all_losses))
        if np.isfinite(med_loss):
            profile.append(
                {
                    "steps": int(n_steps),
                    "tau": float(n_steps * lr),
                    "test_median_mse_log": med_loss,
                    "viable_strata": int(viable.sum()),
                }
            )

    if not profile:
        return {
            "status": "UNIDENTIFIABLE",
            "eligible_strata": int(obs.shape[0]),
            "best": None,
            "profile": [],
        }

    winner = min(profile, key=lambda r: r["test_median_mse_log"])
    return {
        "status": "IDENTIFIED",
        "eligible_strata": int(obs.shape[0]),
        "best": winner,
        "profile": profile,
    }


def fit_stratified_gennorm_dose(
    absent_slices: Mapping[Tuple[str, int], np.ndarray],
    *,
    lr: float = 1e-4,
    decay: float = 5e-7,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    amsgrad: bool = True,
    candidates: np.ndarray = DOSE_CANDIDATES,
    min_stratum_size: int = 128,
) -> Dict[str, object]:
    """Estimate unknown coupled-decay step count `n_hat_blind` from child-only absent slices `{W^(g,z)}` (`amsgrad=True` for MACE; pass `amsgrad=False` for standard Adam such as CHGNet or SevenNet-0)."""
    strata_meta = []
    observed_q = []
    for (group_name, atomic_z), arr in absent_slices.items():
        flat = np.asarray(arr).ravel()
        if flat.size < min_stratum_size:
            continue
        q = np.quantile(np.abs(flat.astype(np.float64)), QUANTILE_GRID)
        if float(q[0]) < FP32_NORMAL_FLOOR:
            continue
        strata_meta.append({"tensor": str(group_name), "Z": int(atomic_z), "weights": int(flat.size)})
        observed_q.append(q)

    if not strata_meta:
        return {
            "status": "UNIDENTIFIABLE",
            "eligible_strata": 0,
            "best": None,
            "profile": [],
        }

    res = fit_stratified_gennorm_from_quantiles(
        np.stack(observed_q, axis=0),
        lr=lr,
        decay=decay,
        beta1=beta1,
        beta2=beta2,
        eps=eps,
        amsgrad=amsgrad,
        candidates=candidates,
    )
    if res["status"] == "IDENTIFIED":
        res["strata"] = strata_meta
    return res


def recover_coordinates_bracketed(
    groups: Mapping[str, np.ndarray],
    steps: int,
    *,
    lr: float = 1e-4,
    decay: float = 5e-7,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    amsgrad: bool = True,
    max_rounds: int = 24,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Dict[str, int]], Dict[str, object]]:
    """Recover normal-branch FP32 coordinates via bracketed bisection while leaving subnormals bit-identical (`amsgrad=True` for MACE; pass `amsgrad=False` for standard Adam such as CHGNet or SevenNet-0)."""
    if not groups or not all(a.dtype == np.float32 and a.size > 0 and np.isfinite(a).all() for a in groups.values()):
        raise ValueError("Nonempty finite float32 arrays are required.")

    def advance(mags: np.ndarray) -> np.ndarray:
        return next(
            coupled_zero_grad_trajectories(
                mags, [int(steps)], lr=lr, decay=decay, beta1=beta1, beta2=beta2, eps=eps, amsgrad=amsgrad
            )
        )[1]

    upper = max(float(np.abs(a).max()) for a in groups.values()) + 2.0 * float(steps) * lr + 10.0
    grid = np.geomspace(1e-38, upper, INVERSE_GRID_POINTS)
    x_br, y_br, floor = invertible_branch(grid, advance(grid))

    joined = np.concatenate([np.abs(a.ravel()) for a in groups.values()])
    unique_mags, inv_idx = np.unique(joined, return_inverse=True)
    target = unique_mags.astype(np.float64)
    eligible = (target > floor) & (target <= y_br[-1]) if x_br.size else np.zeros(len(target), dtype=bool)
    active_ids = np.flatnonzero(eligible)
    t = target[active_ids]

    j = np.searchsorted(y_br, t, side="left")
    lo, hi = x_br[j - 1].copy(), x_br[j].copy()
    flo, fhi = y_br[j - 1].copy(), y_br[j].copy()
    valid = (lo <= hi) & (flo <= t) & (t <= fhi)
    rounds_run = 0

    for _ in range(max_rounds):
        need = np.flatnonzero(valid & ((hi - lo) > (ABS_TOL + REL_TOL * hi)))
        if need.size == 0:
            break
        rounds_run += 1
        centers, lookup = np.unique(0.5 * (lo[need] + hi[need]), return_inverse=True)
        z = advance(centers)[lookup]
        ordered = np.isfinite(z) & (flo[need] <= z) & (z <= fhi[need])
        valid[need[~ordered]] = False
        go_left = ordered & (z < t[need])
        go_right = ordered & (~go_left)
        idx_l, idx_r = need[go_left], need[go_right]
        lo[idx_l], flo[idx_l] = centers[lookup[go_left]], z[go_left]
        hi[idx_r], fhi[idx_r] = centers[lookup[go_right]], z[go_right]

    valid &= ((hi - lo) <= (ABS_TOL + REL_TOL * hi)) & (flo <= t) & (t <= fhi)
    accept_mask = np.zeros(len(target), dtype=bool)
    accept_mask[active_ids[valid]] = True
    recovered_unique = unique_mags.copy()
    recovered_unique[active_ids[valid]] = (0.5 * (lo[valid] + hi[valid])).astype(np.float32)

    updates: Dict[str, np.ndarray] = {}
    counts: Dict[str, Dict[str, int]] = {}
    cursor = 0
    for name, arr in groups.items():
        idx_view = inv_idx[cursor : cursor + arr.size].reshape(arr.shape)
        keep = accept_mask[idx_view]
        out = np.where(keep, np.copysign(recovered_unique[idx_view], arr), arr)
        if not np.array_equal(out[~keep].view("u4"), arr[~keep].view("u4")):
            raise ArithmeticError("Failed to preserve exact binary32 bits on unrecovered entries.")
        updates[name] = out
        counts[name] = {
            "weights": int(arr.size),
            "recovered": int(keep.sum()),
            "unrecovered": int(arr.size - keep.sum()),
            "exact_zero": int(np.count_nonzero(arr == 0.0)),
            "subnormal_nonzero": int(np.count_nonzero((arr != 0.0) & (np.abs(arr) < FP32_NORMAL_FLOOR))),
        }
        cursor += arr.size

    diagnostics = {
        "grid_points": INVERSE_GRID_POINTS,
        "rounds_executed": rounds_run,
        "branch_floor": float(floor) if np.isfinite(floor) else None,
        "unique_magnitudes": int(len(target)),
        "eligible_unique": int(len(t)),
        "accepted_unique": int(valid.sum()),
    }
    return updates, counts, diagnostics


UNSTRATIFIED_GAUSS_PROBS = np.array([0.15, 0.30, 0.50, 0.70, 0.85, 0.95], dtype=np.float64)
UNSTRATIFIED_GAUSS_TEMPLATES = norm.ppf((1.0 + UNSTRATIFIED_GAUSS_PROBS) / 2.0)
UNSTRATIFIED_PROFILE_PROBS = np.array([0.005, 0.01, 0.02, 0.04, 0.08, 0.14, 0.20, 0.30, 0.45, 0.60, 0.75, 0.875, 0.95], dtype=np.float64)
UNSTRATIFIED_STUDENT_DFS = np.array([1.25, 1.5, 2.0, 3.0, 4.0, 6.0, 10.0, 20.0, 50.0, 1000.0], dtype=np.float64)
UNSTRATIFIED_LOG_T_TEMPLATES = np.log(student_t_dist.ppf((1.0 + UNSTRATIFIED_PROFILE_PROBS[None, :]) / 2.0, df=UNSTRATIFIED_STUDENT_DFS[:, None]))


def fit_unstratified_priors_dose(
    absent_groups: Mapping[str, np.ndarray] | Sequence[np.ndarray],
    *,
    lr: float = 1e-4,
    decay: float = 5e-7,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    amsgrad: bool = True,
    candidates: np.ndarray = DOSE_CANDIDATES,
) -> Dict[str, object]:
    """Estimate coupled-decay step counts under pooled unstratified Gaussian, kernel-width, and Student-t priors."""
    items = list(absent_groups.values()) if isinstance(absent_groups, Mapping) else list(absent_groups)
    if not items:
        raise ValueError("At least one absent-slice tensor group is required.")
    arrays = [np.asarray(v) for v in items]
    for arr in arrays:
        if arr.dtype.kind != "f" or arr.size < 64 or not np.isfinite(arr).all():
            raise ValueError("Each absent-slice tensor group must contain at least 64 finite floating-point scalars.")

    # 1. Pooled half-normal Gaussian scale-profile estimator
    scales = np.geomspace(1e-6, 10.0, 401)
    gauss_obs = [np.quantile(np.abs(a.astype(np.float64)), UNSTRATIFIED_GAUSS_PROBS) for a in arrays]
    dtype_floors = [float(np.finfo(a.dtype).tiny) for a in arrays]
    gauss_profile = []
    for n_steps, grid in coupled_zero_grad_trajectories(
        scales[:, None] * UNSTRATIFIED_GAUSS_TEMPLATES[None, :],
        candidates,
        lr=lr,
        decay=decay,
        beta1=beta1,
        beta2=beta2,
        eps=eps,
        amsgrad=amsgrad,
    ):
        ordered = (grid > 0.0).all(axis=1) & (np.diff(grid, axis=1) > 0.0).all(axis=1)
        losses, fitted = [], []
        for obs_g, fl_g in zip(gauss_obs, dtype_floors):
            keep = obs_g >= fl_g
            if int(keep.sum()) < 3:
                continue
            delta = np.log(np.maximum(grid[:, keep], fl_g)) - np.log(obs_g[keep])
            err = np.mean(delta**2, axis=1)
            err[~ordered] = np.inf
            if not np.isfinite(err).any():
                break
            j_best = int(err.argmin())
            losses.append(float(err[j_best]))
            fitted.append(float(scales[j_best]))
        else:
            if losses:
                gauss_profile.append({"steps": int(n_steps), "mse_log": float(np.mean(losses)), "parent_scales": fitted})
    best_gauss = min(gauss_profile, key=lambda r: r["mse_log"]) if gauss_profile else None

    # 2. Pooled central kernel-width (5 lowest quantiles) and heavy-tailed Student-t (13 quantiles) estimators
    obs_p = np.array([np.quantile(np.abs(a.astype(np.float64)), UNSTRATIFIED_PROFILE_PROBS) for a in arrays], dtype=np.float64)
    upper = float(obs_p.max() + 2.0 * float(np.max(candidates)) * lr + 10.0)
    x0 = np.geomspace(1e-38, upper, FIT_GRID_POINTS)
    kw_profile = []
    st_profile = []
    for n_steps, w_term in coupled_zero_grad_trajectories(
        x0, candidates, lr=lr, decay=decay, beta1=beta1, beta2=beta2, eps=eps, amsgrad=amsgrad
    ):
        x_br, y_br, floor = invertible_branch(x0, w_term)
        if x_br.size == 0:
            continue
        q_inv = np.interp(obs_p, y_br, x_br)
        for prior_key, ncols in (("kernel_width", 5), ("student_t", len(UNSTRATIFIED_PROFILE_PROBS))):
            ranks = obs_p[:, :ncols]
            if not bool(((ranks > floor) & (ranks <= y_br[-1])).all()):
                continue
            lq = np.log(q_inv[:, :ncols])
            tmpl = np.log(UNSTRATIFIED_PROFILE_PROBS[:ncols])[None, :] if prior_key == "kernel_width" else UNSTRATIFIED_LOG_T_TEMPLATES
            delta = lq[:, None, :] - tmpl[None, :, :]
            loc = delta.mean(axis=-1)
            resid = ((delta - loc[:, :, None]) ** 2).mean(axis=-1)
            j_idx = int(resid.mean(axis=0).argmin())
            entry = {
                "steps": int(n_steps),
                "mse_log_quantile": float(resid[:, j_idx].mean()),
                "tensor_scales": np.exp(loc[:, j_idx]).tolist(),
            }
            if prior_key == "student_t":
                entry["shared_df"] = float(UNSTRATIFIED_STUDENT_DFS[j_idx])
                st_profile.append(entry)
            else:
                kw_profile.append(entry)

    best_kw = min(kw_profile, key=lambda r: r["mse_log_quantile"]) if kw_profile else None
    best_st = min(st_profile, key=lambda r: r["mse_log_quantile"]) if st_profile else None
    return {
        "gaussian": {"status": "IDENTIFIED" if best_gauss is not None else "UNIDENTIFIABLE", "best": best_gauss},
        "kernel_width": {"status": "IDENTIFIED" if best_kw is not None else "UNIDENTIFIABLE", "best": best_kw},
        "student_t": {"status": "IDENTIFIED" if best_st is not None else "UNIDENTIFIABLE", "best": best_st},
    }
