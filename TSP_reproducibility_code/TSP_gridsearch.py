"""Two-stage annealing-parameter search for symmetric TSP.

Sequential 2-opt; sigmoid, Metropolis, threshold accepting (TA), and
M-level quantized sigmoid acceptance. Edit the configuration in main().
"""

from __future__ import annotations

import math
import os
import re
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# TSPLIB input and reference tour lengths
# ---------------------------------------------------------------------------

INSTANCE_FILE_MAP = {
    "bays29": "bays29.tsp.txt",
    "att48": "att48.tsp.txt",
    "kroA100": "kroA100.tsp.txt",
    "ch150": "ch150.tsp.txt",
    "gil262": "gil262.tsp.txt",
    "lin318": "lin318.tsp.txt",
    "gr202": "gr202.tsp.txt",
    "att532": "att532.tsp.txt",
    "bayg29": "bayg29.tsp.txt",
    "swiss42": "swiss42.tsp.txt",
    "gr48": "gr48.tsp.txt",
    "ulysses22": "ulysses22.tsp.txt",
    "burma14": "burma14.tsp.txt"
}

BEST_KNOWN_MAP = {
    "bays29": 2020,
    "att48": 10628,
    "kroA100": 21282,
    "ch150": 6528,
    "gil262": 2378,
    "gr202": 40160,
    "lin318": 42029,
    "att532": 27686,
    "bayg29": 1610,
    "swiss42": 1273,
    "gr48": 5046,
    "ulysses22": 7013,
    "burma14": 3323,
}


def distance_ATT(a, b, c, d):
    """TSPLIB pseudo-Euclidean (ATT) distance."""
    x_d = a - c
    y_d = b - d
    rij = ((x_d ** 2 + y_d ** 2) / 10.0) ** 0.5
    tij = round(rij)
    if tij < rij:
        dij = tij + 1
    else:
        dij = tij
    return dij


def distance_2D(a: float, b: float, c: float, d: float):
    """Euclidean distance with the rounding convention of the original experiments."""
    return round(((a - c) ** 2 + (b - d) ** 2) ** 0.5)


def transform_GEO(a: float):
    """Convert a TSPLIB GEO coordinate (degrees and minutes) to radians."""
    PI = 3.141592
    deg = int(a)   # TSPLIB GEO convention
    minute = a - deg
    rad = PI * (deg + 5.0 * minute / 3.0) / 180.0
    return rad


def distance_GEO(a: float, b: float, c: float, d: float):
    """TSPLIB geographical distance."""
    RRR = 6378.388
    q1 = np.cos(transform_GEO(b) - transform_GEO(d))
    q2 = np.cos(transform_GEO(a) - transform_GEO(c))
    q3 = np.cos(transform_GEO(a) + transform_GEO(c))
    dij = int(RRR * np.arccos(0.5 * ((1.0 + q1) * q2 - (1.0 - q1) * q3)) + 1.0)
    return dij


def _get_header_value(lines, key, cast=str):
    """Extract a colon-separated TSPLIB header field."""
    pattern = re.compile(rf"^{re.escape(key)}\s*:\s*(.+)$", re.IGNORECASE)
    for line in lines:
        m = pattern.match(line.strip())
        if m:
            return cast(m.group(1).strip())
    raise ValueError(f"Missing header field: {key}")


def _find_section_start(lines, section_name):
    """Return the line index immediately after a named TSPLIB section."""
    target = section_name.strip().upper()
    for i, line in enumerate(lines):
        if line.strip().upper() == target:
            return i + 1
    raise ValueError(f"Missing section: {section_name}")


def _parse_explicit_matrix(lines, n, edge_weight_format):
    """Read a symmetric FULL_MATRIX, UPPER_ROW or LOWER_DIAG_ROW matrix."""

    fmt = edge_weight_format.strip().upper()

    # Determine the expected number of weights.
    if fmt == "FULL_MATRIX":
        expected = n * n

    elif fmt == "UPPER_ROW":
        expected = n * (n - 1) // 2

    elif fmt == "LOWER_DIAG_ROW":
        expected = n * (n + 1) // 2

    else:
        raise NotImplementedError(
            f"Unsupported EDGE_WEIGHT_FORMAT: {fmt}"
        )

    # Read EDGE_WEIGHT_SECTION.
    start = _find_section_start(lines, "EDGE_WEIGHT_SECTION")
    numbers = []

    for line in lines[start:]:
        s = line.strip()

        if not s:
            continue

        # Stop at EOF or the next section.
        if s.upper() == "EOF" or s.upper().endswith("_SECTION"):
            break

        try:
            numbers.extend(int(x) for x in s.split())
        except ValueError as exc:
            raise ValueError(
                f"Non-integer data in EDGE_WEIGHT_SECTION: {s}"
            ) from exc

        if len(numbers) > expected:
            raise ValueError(
                f"{fmt} contains too many values: "
                f"expected {expected} values, read {len(numbers)} values"
            )

    # Check the number of weights.
    if len(numbers) != expected:
        raise ValueError(
            f"{fmt} has an incorrect number of values: "
            f"expected {expected} values, got {len(numbers)} values"
        )

    values = np.asarray(numbers, dtype=int)

    # Reconstruct the full distance matrix.
    if fmt == "FULL_MATRIX":
        dist_matrix = values.reshape((n, n))

    else:
        dist_matrix = np.zeros((n, n), dtype=int)

        if fmt == "UPPER_ROW":
            # Strict upper triangle, excluding the diagonal.
            i, j = np.triu_indices(n, k=1)

        elif fmt == "LOWER_DIAG_ROW":
            # Lower triangle, including the diagonal.
            i, j = np.tril_indices(n, k=0)

        # Fill the stored triangle.
        dist_matrix[i, j] = values

        # Mirror the weights.
        dist_matrix[j, i] = values

    # Validate the matrix.
    if not np.all(np.diag(dist_matrix) == 0):
        raise ValueError("Distance matrix diagonal must be zero.")

    if not np.array_equal(dist_matrix, dist_matrix.T):
        raise ValueError("Distance matrix must be symmetric.")

    if np.any(dist_matrix < 0):
        raise ValueError("Distance matrix contains negative weights.")

    return dist_matrix


def _parse_node_coords(lines, n):
    """Read coordinates and sort them by the original node identifiers."""
    start = _find_section_start(lines, "NODE_COORD_SECTION")
    coords = []

    for line in lines[start:]:
        s = line.strip()
        if not s:
            continue
        if s.upper() == "EOF":
            break

        parts = s.split()
        if len(parts) < 3:
            continue

        idx = int(parts[0])
        x = float(parts[1])
        y = float(parts[2])
        coords.append((idx, x, y))

    coords.sort(key=lambda t: t[0])

    if len(coords) != n:
        raise ValueError(f"Incorrect number of coordinates: expected {n} values, got {len(coords)} values")

    return coords


def _build_distance_matrix(coords, distance_func):
    """Construct a symmetric integer distance matrix from coordinates."""
    n = len(coords)
    dist_matrix = np.zeros((n, n), dtype=int)

    for i in range(n):
        _, xi, yi = coords[i]
        for j in range(i + 1, n):
            _, xj, yj = coords[j]
            d = distance_func(xi, yi, xj, yj)
            dist_matrix[i, j] = d
            dist_matrix[j, i] = d

    return dist_matrix


def load_tsp_instance(instance_name: str, base_dir: str | Path):
    """Return the distance matrix and reference length for a supported instance."""
    if instance_name not in INSTANCE_FILE_MAP:
        raise ValueError(
            f"Unknown instance: {instance_name}; supported instances: {list(INSTANCE_FILE_MAP.keys())}"
        )

    file_path = Path(base_dir) / INSTANCE_FILE_MAP[instance_name]
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    lines = file_path.read_text(encoding="utf-8", errors="ignore").splitlines()

    n = _get_header_value(lines, "DIMENSION", cast=int)
    edge_weight_type = _get_header_value(lines, "EDGE_WEIGHT_TYPE", cast=str).upper()

    if edge_weight_type == "EXPLICIT":
        edge_weight_format = _get_header_value(
            lines, "EDGE_WEIGHT_FORMAT", cast=str
        ).strip().upper()

        dist_matrix = _parse_explicit_matrix(
            lines, n, edge_weight_format
        )

    elif edge_weight_type == "ATT":
        coords = _parse_node_coords(lines, n)
        dist_matrix = _build_distance_matrix(coords, distance_ATT)

    elif edge_weight_type == "EUC_2D":
        coords = _parse_node_coords(lines, n)
        dist_matrix = _build_distance_matrix(coords, distance_2D)

    elif edge_weight_type == "GEO":
        coords = _parse_node_coords(lines, n)
        dist_matrix = _build_distance_matrix(coords, distance_GEO)

    else:
        raise NotImplementedError(f"Unsupported EDGE_WEIGHT_TYPE: {edge_weight_type}")

    return dist_matrix, BEST_KNOWN_MAP[instance_name]


# ---------------------------------------------------------------------------
# Tour representation and sequential 2-opt proposals
# ---------------------------------------------------------------------------


def _init_tour(City_nums: int, rng: np.random.Generator, init_seed: Optional[int] = 10) -> np.ndarray:
    """Return a zero-based permutation; a separate seed fixes the initial tour."""
    if init_seed is None:
        return rng.permutation(City_nums).astype(np.int64)
    rng_init = np.random.default_rng(int(init_seed))
    return rng_init.permutation(City_nums).astype(np.int64)


def tour_length(tour: np.ndarray, D: np.ndarray) -> float:
    """Sum the distances along the closed tour, including its return edge."""
    nxt = np.roll(tour, -1)
    return float(np.sum(D[tour, nxt]))


def delta_2opt_single(tour: np.ndarray, D: np.ndarray, i: int, k: int) -> float:
    """Compute the cost change for reversing tour[i+1:k+1] (i < k) in O(1)."""
    n = int(tour.shape[0])
    i = int(i) % n
    k = int(k) % n
    if i == k:
        return 0.0

    if i > k:
        i, k = k, i

    # Adjacent or wrap-around adjacent cuts are null moves.
    if k == i + 1:
        return 0.0
    if i == 0 and k == n - 1:
        return 0.0

    a = int(tour[i])
    b = int(tour[(i + 1) % n])
    c = int(tour[k])
    d = int(tour[(k + 1) % n])

    # Replace edges (a,b), (c,d) with (a,c), (b,d).
    old = D[a, b] + D[c, d]
    new = D[a, c] + D[b, d]
    return float(new - old)


def apply_2opt_inplace(tour: np.ndarray, i: int, k: int) -> None:
    """Apply the same 2-opt reversal in place, leaving degenerate moves unchanged."""
    n = int(tour.shape[0])
    i = int(i) % n
    k = int(k) % n
    if i == k:
        return
    if i > k:
        i, k = k, i

    # Use the same null-move convention as delta_2opt_single.
    if k == i + 1:
        return
    if i == 0 and k == n - 1:
        return

    tour[i + 1 : k + 1] = tour[i + 1 : k + 1][::-1]


# ---------------------------------------------------------------------------
# Acceptance rules and M-level probability quantization
# ---------------------------------------------------------------------------


def sigmoid_scalar(x: float) -> float:
    """Numerically stable scalar sigmoid."""
    x = float(x)
    if x >= 0.0:
        return float(1.0 / (1.0 + math.exp(-x)))
    ex = math.exp(x)
    return float(ex / (1.0 + ex))


def acceptance_probability_scalar(delta: float, T: float, acceptance_rule: str = "sigmoid") -> float:
    """
    Return the acceptance probability for a proposed move with
        delta = E_new - E_old
    under the selected acceptance rule.

    Rules:
      - sigmoid:    p = 1 / (1 + exp(delta / T))
      - metropolis: p = 1                         if delta <= 0
                    exp(-delta / T)               if delta > 0
      - TA:         p = 1                         if delta <= theta
                    0                             otherwise
                    where theta is represented by the schedule variable T.

    For TA, the returned value is exactly 0 or 1; therefore the accept/reject
    decision is deterministic even if the common code path draws a uniform
    variate. Keeping that common draw preserves the RNG stream alignment with
    the other baselines, so a given run_seed continues to generate the same
    2-opt proposal sequence across algorithms.
    """
    delta = float(delta)
    T = float(T)
    if T <= 0.0:
        raise ValueError("Schedule variable T/theta must be positive.")

    rule = str(acceptance_rule).strip().lower()
    if rule in ("sigmoid", "barker", "gibbs"):
        return sigmoid_scalar(-delta / T)

    if rule in ("metropolis", "metro"):
        if delta <= 0.0:
            return 1.0
        return float(math.exp(-delta / T))

    if rule in ("ta", "threshold_accepting", "threshold-accepting"):
        return 1.0 if delta <= T else 0.0

    raise ValueError(
        "acceptance_rule must be one of: sigmoid | metropolis | TA "
        "(M-level quantization is selected separately)."
    )


def logit(p: np.ndarray | float, eps: float = 1e-12) -> np.ndarray | float:
    """Logit with the original numerical clipping convention."""
    p = np.clip(p, eps, 1.0 - eps)
    return np.log(p / (1.0 - p))

# The quantizer receives a local field H = -delta and a temperature T.
FieldQuantizer = Callable[[float, float], float]


def make_quantize_p_from_levels(p_levels: np.ndarray) -> FieldQuantizer:
    """Construct the nearest-level quantizer in the local-field domain.

    For adjacent levels p_j and p_(j+1), the probability midpoint b_j
    corresponds to a field boundary T * logit(b_j), since p = sigmoid(H/T).
    A midpoint tie is assigned to the lower level (searchsorted side='left').
    No sigmoid, exponential or random draw is needed in this quantizer.
    """
    p_levels = np.clip(np.asarray(p_levels, dtype=np.float64), 0.0, 1.0)
    p_levels = np.unique(np.sort(p_levels))
    if p_levels.size < 2:
        raise ValueError("Need at least 2 probability levels.")
    mid_p = 0.5 * (p_levels[:-1] + p_levels[1:])
    score_thr = logit(mid_p, eps=1e-12)

    def quantize_p(H: float, T: float) -> float:
        # Retain the original field-domain floating-point operations.
        H_arr = np.array([H], dtype=np.float64)
        T = float(T)
        if T <= 0:
            raise ValueError("Temperature T must be positive.")
        H_thr = T * score_thr
        idx = np.searchsorted(H_thr, H_arr, side="left")
        idx = np.clip(idx, 0, p_levels.size - 1)
        return float(p_levels[idx][0])

    return quantize_p


def levels_uniform_p_mid_tread(M: int) -> np.ndarray:
    """M equally spaced probability levels including both 0 and 1."""
    if M < 2:
        raise ValueError("M must be at least 2.")
    return np.linspace(0.0, 1.0, M)


def select_algorithm(algo_name: str) -> Tuple[Optional[FieldQuantizer], str]:
    """Select sigmoid, TA, metropolis, or M followed by an integer >= 2.

    M-level rules use sigmoid-derived scan centers, but the acceptance
    probability itself is obtained directly by field threshold comparison.
    """
    if algo_name in ("sigmoid", "TA", "metropolis"):
        return None, algo_name
    match = re.fullmatch(r"M([1-9][0-9]*)", algo_name)
    if match and int(match.group(1)) >= 2:
        return make_quantize_p_from_levels(
            levels_uniform_p_mid_tread(int(match.group(1)))
        ), "sigmoid"
    raise ValueError("algo_name must be sigmoid, TA, metropolis or M<n> (n >= 2).")


# ---------------------------------------------------------------------------
# Geometric annealing and a single optimization trajectory
# ---------------------------------------------------------------------------


def exponential_annealing(T0, alpha, k):
    """Temperature (or TA threshold) at stage k."""
    return T0 * (alpha ** k)


def _compute_alpha_from_T0_T1(T0: float, T1: float, K: int) -> float:
    """Set the geometric decay so stage K-1 reaches T1."""
    if not (T0 > 0 and T1 > 0):
        raise ValueError("T0 and T1 must be positive.")
    if not (T0 > T1):
        raise ValueError("Require T0 > T1.")
    if K < 2:
        raise ValueError("K (number of temperatures) must be >= 2.")
    return float((T1 / T0) ** (1.0 / float(K - 1)))


def SA_TSP_async(
    D_matrix: np.ndarray,
    rng: np.random.Generator,
    quantize_p: Optional[FieldQuantizer] = None,
    *,
    init_seed: Optional[int] = 10,
    iterations: int = 50,
    iteration: int = 20000,
    T0: float = 100.0,
    alpha: float = 0.92,
    acceptance_rule: str = "sigmoid",
) -> Tuple[float, np.ndarray]:
    """Run sequential 2-opt annealing; return the best length and tour seen.

    iterations = number of temperature stages (K).
    iteration = proposal attempts per stage (L), including null moves.
    The same proposal and uniform-draw sequence is used across algorithms
    for paired seeds; the tours themselves may evolve differently.
    """
    n = int(D_matrix.shape[0])
    tour = _init_tour(n, rng=rng, init_seed=init_seed)
    E = tour_length(tour, D_matrix)
    best_E = float(E)
    best_tour = tour.copy()
    temps = [exponential_annealing(T0, alpha, k) for k in range(iterations)]

    for ti in range(iterations):
        T = float(temps[ti])
        for _ in range(iteration):
            # Uniformly sample two distinct edge-start indices. Adjacent cuts
            # are kept as null proposals, as in the original benchmarks.
            i = int(rng.integers(0, n))
            k = int(rng.integers(0, n - 1))
            if k >= i:
                k += 1

            delta = float(delta_2opt_single(tour, D_matrix, i=i, k=k))
            if quantize_p is None:
                p_used = acceptance_probability_scalar(delta, T, acceptance_rule=acceptance_rule)
            else:
                p_used = quantize_p(-delta, T)

            # Always consume one uniform variate, even for p=0 or p=1 (TA
            # and M-level deterministic branches). This preserves the paired
            # software RNG streams; it is not a hardware random-bit count.
            accept = bool(rng.random() < p_used)
            if accept:
                apply_2opt_inplace(tour, i=i, k=k)
                E = E + delta

            if E < best_E:
                best_E = float(E)
                best_tour = tour.copy()

    return float(best_E), best_tour


def run_one_sa_best_length(
    *, D: np.ndarray, quantize_p: Optional[FieldQuantizer],
    acceptance_rule: str, run_seed: int, init_seed: Optional[int],
    K: int, L: int, T0: float, T1: float,
) -> float:
    """Run one seeded trajectory with a geometric K-stage schedule."""
    alpha = _compute_alpha_from_T0_T1(float(T0), float(T1), int(K))
    rng = np.random.default_rng(int(run_seed))
    best_E, _ = SA_TSP_async(
        D, rng=rng, quantize_p=quantize_p, init_seed=init_seed,
        iterations=int(K), iteration=int(L), T0=float(T0), alpha=float(alpha),
        acceptance_rule=acceptance_rule,
    )
    return float(best_E)


# ---------------------------------------------------------------------------
# Seeded runs and relative optimality gaps
# ---------------------------------------------------------------------------


def evaluate_runs(
    *,
    D: np.ndarray,
    quantize_p: Optional[FieldQuantizer],
    acceptance_rule: str,
    algo_name: str,
    points: List[Tuple[float, float]],
    seeds: List[int],
    init_seed_mode: str,
    K: int,
    L: int,
    best_known: float,
    stage: str,
) -> pd.DataFrame:
    """Evaluate each (T0,T1) and seed; keep the original per-run CSV schema."""
    rows = []
    for (T0, T1) in points:
        for s in seeds:
            if init_seed_mode == "same_as_run_seed":
                init_seed = int(s)
            elif init_seed_mode == "fixed":
                init_seed = 10
            elif init_seed_mode == "none":
                init_seed = None
            else:
                raise ValueError("init_seed_mode must be: same_as_run_seed | fixed | none")

            best_E = run_one_sa_best_length(
                D=D, quantize_p=quantize_p, acceptance_rule=acceptance_rule,
                run_seed=int(s),
                init_seed=init_seed,
                K=int(K), L=int(L),
                T0=float(T0), T1=float(T1),
            )
            gap = (float(best_E) - float(best_known)) / float(best_known)
            rows.append({
                "stage": stage,
                "algo": algo_name,
                "seed": int(s),
                "T0": float(T0),
                "T1": float(T1),
                "K": int(K),
                "L": int(L),
                "alpha": _compute_alpha_from_T0_T1(float(T0), float(T1), int(K)),
                "best_length": float(best_E),
                "gap": float(gap),
            })

    return pd.DataFrame(rows)


def summarize_runs(runs_df: pd.DataFrame) -> pd.DataFrame:
    """Rank pairs by 0.5 * median gap + 0.5 * 90th-percentile gap.

    Mean gap is the secondary sort key, matching the original implementation.
    """
    summary_df = (
        runs_df
        .groupby(["stage", "algo", "T0", "T1", "K", "L", "alpha"], as_index=False)
        .agg(
            gap_median=("gap", "median"),
            gap_mean=("gap", "mean"),
            gap_std=("gap", "std"),
            gap_min=("gap", "min"),
            gap_max=("gap", "max"),
            gap_90pct=("gap", lambda x: x.quantile(0.90)),
            runs=("gap", "count"),
        )
        .assign(score=lambda df: 0.5 * df["gap_median"] + 0.5 * df["gap_90pct"])
        .sort_values(["score", "gap_mean"], ascending=True)
        .reset_index(drop=True)
    )
    return summary_df

# ---------------------------------------------------------------------------
# Pilot sampling and temperature-grid construction
# ---------------------------------------------------------------------------


def estimate_typical_uphill_delta(
    D: np.ndarray,
    *,
    n_samples: int = 40000,
    n_tours: int = 10,
    quantile: float = 0.5,
    rng_seed: int = 0,
) -> float:
    """Estimate a positive 2-opt cost quantile from random, lightly mixed tours."""
    rng = np.random.default_rng(int(rng_seed))
    n = int(D.shape[0])
    per_tour = max(1, int(n_samples // max(1, n_tours)))
    deltas_pos = []

    for _ in range(int(n_tours)):
        tour = rng.permutation(n).astype(np.int64)
        for _s in range(per_tour):
            i = int(rng.integers(0, n))
            k = int(rng.integers(0, n - 1))
            if k >= i:
                k += 1
            d = float(delta_2opt_single(tour, D, i=i, k=k))
            if d > 0:
                deltas_pos.append(d)

            # Light mixing prevents all samples from using one fixed random tour.
            if rng.random() < 0.2:
                apply_2opt_inplace(tour, i=i, k=k)
    print("len(deltas_pos):", len(deltas_pos))
    if len(deltas_pos) < 50:
        raise RuntimeError("Too few uphill deltas collected; increase n_samples or check move operator.")
    return float(np.quantile(np.asarray(deltas_pos, dtype=np.float64), float(quantile)))


def temperature_from_uphill_accept_sigmoid(delta_ref: float, p_uphill: float) -> float:
    """Invert p = 1/(1+exp(delta_ref/T)) for 0 < p < 0.5."""
    delta_ref = float(delta_ref)
    p = float(p_uphill)
    if not (delta_ref > 0):
        raise ValueError("delta_ref must be > 0.")
    if not (0.0 < p < 0.5):
        raise ValueError("For sigmoid acceptance and ΔE>0, require p_uphill in (0, 0.5).")
    return float(delta_ref / np.log((1.0 - p) / p))


def temperature_from_uphill_accept_metropolis(delta_ref: float, p_uphill: float) -> float:
    """Invert p = exp(-delta_ref/T) for 0 < p < 1."""
    delta_ref = float(delta_ref)
    p = float(p_uphill)
    if not (delta_ref > 0):
        raise ValueError("delta_ref must be > 0.")
    if not (0.0 < p < 1.0):
        raise ValueError("For Metropolis uphill acceptance, require p_uphill in (0,1).")
    return float(-delta_ref / np.log(p))


def suggest_temperature_centers(
    D: np.ndarray,
    *,
    acceptance_rule: str = "sigmoid",
    p0_uphill: float = 0.45,
    p1_uphill: float = 1e-3,
    delta_quantile: float = 0.5,
    pilot_samples: int = 40000,
    pilot_tours: int = 10,
    pilot_seed: int = 123,
) -> Tuple[float, float, float]:
    """
    Suggest (T0_center, T1_center) from a pilot ΔE_+ distribution.

    Metropolis uses its own inverse acceptance relation. Sigmoid and M-level rules use the
    original sigmoid relation. TA intentionally reuses the same sigmoid-derived
    centers as a scale-setting heuristic, while T itself is interpreted as the
    threshold theta during optimization.

    Returns (T0_center, T1_center, delta_ref).
    """
    delta_ref = estimate_typical_uphill_delta(
        D, n_samples=pilot_samples, n_tours=pilot_tours, quantile=delta_quantile, rng_seed=pilot_seed
    )
    rule = str(acceptance_rule).strip().lower()
    if rule in ("metropolis", "metro"):
        # Metropolis-specific reference scale:
        # p = exp(-delta_ref/T)  =>  T = -delta_ref/ln(p)
        T0 = temperature_from_uphill_accept_metropolis(delta_ref, p0_uphill)
        T1 = temperature_from_uphill_accept_metropolis(delta_ref, p1_uphill)
    else:
        # Sigmoid, M-level rules and TA use the same sigmoid-derived scan-center convention.
        # For TA this is only a scale-setting heuristic: the schedule variable T
        # is interpreted directly as the deterministic threshold theta.
        T0 = temperature_from_uphill_accept_sigmoid(delta_ref, p0_uphill)
        T1 = temperature_from_uphill_accept_sigmoid(delta_ref, p1_uphill)
    if T0 <= T1:
        # very unlikely with p0>p1, but keep safe
        T0, T1 = max(T0, T1 * 10.0), min(T1, T0 / 10.0)
    return float(T0), float(T1), float(delta_ref)


def make_log_grid(center: float, *, span_decades: float, num: int) -> np.ndarray:
    """Create a symmetric logarithmic grid around a positive center."""
    center = float(center)
    if center <= 0:
        raise ValueError("center must be positive.")
    lo = 10.0 ** (math.log10(center) - float(span_decades))
    hi = 10.0 ** (math.log10(center) + float(span_decades))
    return np.logspace(math.log10(lo), math.log10(hi), int(num)).astype(np.float64)


def refine_points_around_top(
    *,
    top_points: List[Tuple[float, float]],
    refine_grid_n: int = 3,
    refine_step_decades: float = 0.15,
) -> List[Tuple[float, float]]:
    """
    Local densification around each (T0,T1) in log-space.
    Creates a refine_grid_n x refine_grid_n neighborhood per point with step refine_step_decades (in log10).
    Deduplicates points (rounded in log10).
    """
    offsets = np.linspace(-float(refine_step_decades), float(refine_step_decades), int(refine_grid_n))
    out = {}
    for (T0, T1) in top_points:
        x0, y0 = math.log10(float(T0)), math.log10(float(T1))
        for dx in offsets:
            for dy in offsets:
                T0p = 10.0 ** (x0 + float(dx))
                T1p = 10.0 ** (y0 + float(dy))
                if T0p <= T1p:
                    continue
                key = (round(math.log10(T0p), 6), round(math.log10(T1p), 6))
                out[key] = (float(T0p), float(T1p))
    return list(out.values())


def plot_heatmap_from_summary(
    *,
    summary_df: pd.DataFrame,
    T0_values: np.ndarray,
    T1_values: np.ndarray,
    value_col: str,
    title: str,
    out_png: str,
) -> None:
    """
    Heatmap on log10(T0), log10(T1) grid.
    """
    # build a Z matrix aligned to the provided grid arrays
    T0_values = np.asarray(T0_values, dtype=np.float64)
    T1_values = np.asarray(T1_values, dtype=np.float64)

    z = np.full((T1_values.size, T0_values.size), np.nan, dtype=np.float64)
    lookup = {(float(r.T0), float(r.T1)): float(getattr(r, value_col)) for r in summary_df.itertuples(index=False)}

    for yi, T1 in enumerate(T1_values):
        for xi, T0 in enumerate(T0_values):
            if float(T0) > float(T1):
                val = lookup.get((float(T0), float(T1)))
                if val is not None:
                    z[yi, xi] = val

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111)
    im = ax.imshow(
        z,
        origin="lower",
        aspect="auto",
        interpolation="nearest",
        extent=[math.log10(T0_values.min()), math.log10(T0_values.max()),
                math.log10(T1_values.min()), math.log10(T1_values.max())],
    )
    ax.set_xlabel("log10(T0)")
    ax.set_ylabel("log10(T1)")
    ax.set_title(title)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(value_col)
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Two-stage parameter search
# ---------------------------------------------------------------------------


def grid_search_two_stage(
    *,
    D: np.ndarray,
    algo_name: str,
    quantize_p: Optional[FieldQuantizer],
    acceptance_rule: str,
    best_known: float,
    out_dir: str,
    K: int = 50,
    L: int = 20000,
    # coarse grid config
    coarse_n: int = 8,
    span_decades_T0: float = 4.0,
    span_decades_T1: float = 4.0,
    train_seeds: Optional[List[int]] = None,
    R_train: int = 5,
    # selection + refine
    top_n: int = 10,
    refine_grid_n: int = 3,
    refine_step_decades: float = 0.15,
    val_seeds: Optional[List[int]] = None,
    R_val: int = 10,
    init_seed_mode: str = "same_as_run_seed",
    # pilot (to set centers)
    p0_uphill: float = 0.45,
    p1_uphill: float = 1e-3,
    budget: Optional[int] = None,
    case_name: str = "case_name"
) -> Dict[str, object]:
    """Run coarse and fine scans, save tables/plots, and return the best row."""
    # The filename suffixes below preserve the original archive naming.
    if budget is None:
        budget = K * L
    if budget != K * L:
        raise ValueError("budget must equal K * L.")
    os.makedirs(out_dir, exist_ok=True)

    if train_seeds is None:
        train_seeds = list(range(0, 50))
    if val_seeds is None:
        val_seeds = list(range(1000, 1100))

    # 1) choose scan centers from pilot ΔE+
    T0_center, T1_center, delta_ref = suggest_temperature_centers(
        D,
        acceptance_rule=acceptance_rule,
        p0_uphill=p0_uphill,
        p1_uphill=p1_uphill,
        pilot_samples=40000,
        pilot_tours=10,
        pilot_seed=123,
    )
    print("T0_center:", T0_center)
    print("T1_center:", T1_center)
    T0_values = make_log_grid(T0_center, span_decades=span_decades_T0, num=coarse_n)
    T1_values = make_log_grid(T1_center, span_decades=span_decades_T1, num=coarse_n)

    coarse_points = [(float(T0), float(T1)) for T0 in T0_values for T1 in T1_values if float(T0) > float(T1)]

    # 2) coarse evaluation
    coarse_runs = evaluate_runs(
        D=D, quantize_p=quantize_p, acceptance_rule=acceptance_rule, algo_name=algo_name,
        points=coarse_points,
        seeds=list(map(int, train_seeds[:int(R_train)])),
        init_seed_mode=init_seed_mode,
        K=int(K), L=int(L),
        best_known=float(best_known),
        stage="coarse",
    )

    coarse_summary = summarize_runs(coarse_runs)
    coarse_runs_csv = os.path.join(out_dir, f"{algo_name}_{case_name}_coarse_runs_{budget}_+-4.csv")
    coarse_sum_csv = os.path.join(out_dir, f"{algo_name}_{case_name}_coarse_summary_{budget}_+-4.csv")
    coarse_runs.to_csv(coarse_runs_csv, index=False)
    coarse_summary.to_csv(coarse_sum_csv, index=False)

    coarse_png = os.path.join(out_dir, f"{algo_name}_{case_name}_coarse_heatmap_score_{budget}_+-4.png")
    plot_heatmap_from_summary(
        summary_df=coarse_summary,
        T0_values=T0_values,
        T1_values=T1_values,
        value_col="score",
        title=f"[{algo_name}] coarse grid (score), ΔE+_ref≈{delta_ref:.2f}",
        out_png=coarse_png,
    )

    # 3) select top points and refine neighborhood
    top_n = int(min(int(top_n), coarse_summary.shape[0]))
    top_pts = [(float(r.T0), float(r.T1)) for r in coarse_summary.head(top_n).itertuples(index=False)]
    fine_points = refine_points_around_top(
        top_points=top_pts,
        refine_grid_n=int(refine_grid_n),
        refine_step_decades=float(refine_step_decades),
    )

    # 4) Fine evaluation with validation seeds (no additional re-check).
    fine_runs = evaluate_runs(
        D=D, quantize_p=quantize_p, acceptance_rule=acceptance_rule, algo_name=algo_name,
        points=fine_points,
        seeds=list(map(int, val_seeds[:int(R_val)])),
        init_seed_mode=init_seed_mode,
        K=int(K), L=int(L),
        best_known=float(best_known),
        stage="fine",
    )

    fine_summary = summarize_runs(fine_runs)
    fine_runs_csv = os.path.join(out_dir, f"{algo_name}_{case_name}_fine_runs_{budget}_+-0.5.csv")
    fine_sum_csv = os.path.join(out_dir, f"{algo_name}_{case_name}_fine_summary_{budget}_+-0.5.csv")
    fine_runs.to_csv(fine_runs_csv, index=False)
    fine_summary.to_csv(fine_sum_csv, index=False)

    # For fine stage, heatmap isn't necessarily rectangular; we also provide a scatter plot in log space.
    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(111)
    sc = ax.scatter(
        np.log10(fine_summary["T0"].to_numpy(dtype=np.float64)),
        np.log10(fine_summary["T1"].to_numpy(dtype=np.float64)),
        c=fine_summary["score"].to_numpy(dtype=np.float64),
        s=60,
    )
    ax.set_xlabel("log10(T0)")
    ax.set_ylabel("log10(T1)")
    ax.set_title(f"[{algo_name}] fine candidates (score)")
    cb = fig.colorbar(sc, ax=ax)
    cb.set_label("score")
    fig.tight_layout()
    fine_png = os.path.join(out_dir, f"{algo_name}_{case_name}_fine_scatter_score_{budget}_+-0.5.png")
    fig.savefig(fine_png, dpi=200)
    plt.close(fig)

    best_row = fine_summary.iloc[0].to_dict() if fine_summary.shape[0] else {}
    return {
        "algo": algo_name,
        "delta_ref": float(delta_ref),
        "T0_center": float(T0_center),
        "T1_center": float(T1_center),
        "coarse_runs_csv": coarse_runs_csv,
        "coarse_summary_csv": coarse_sum_csv,
        "coarse_plot_png": coarse_png,
        "fine_runs_csv": fine_runs_csv,
        "fine_summary_csv": fine_sum_csv,
        "fine_plot_png": fine_png,
        "best": best_row,
    }


# ---------------------------------------------------------------------------
# Experiment configuration and entry point
# ---------------------------------------------------------------------------


def main():
    # ===== User configuration =====
    case_name = "burma14"               # Any key in INSTANCE_FILE_MAP
    algo_name = "sigmoid"               # sigmoid | TA | metropolis | M2, M3, M5, ...
    root_path = Path(__file__).resolve().parent / "data"  # TSPLIB files and results
    K = 50                              # Temperature stages
    L_list = [20, 60, 200, 600, 2000, 6000]  # Original active scan budgets
    # Append 20000 to tune the additional 1,000,000-attempt budget.
    coarse_n = 10
    R_train = 20
    top_n = 3
    R_val = 100
    train_seeds = list(range(0, 20))
    val_seeds = list(range(1000, 1100))
    init_seed_mode = "same_as_run_seed"
    # ==============================

    D, best_known = load_tsp_instance(case_name, root_path)
    quantize_p, acceptance_rule = select_algorithm(algo_name)
    for L in L_list:
        budget = K * L
        print(f"case={case_name}, algo={algo_name}, L={L}, budget={budget}")
        out_dir = root_path / case_name / f"gridsearch_outputs_{case_name}_budget_{budget}" / algo_name
        res = grid_search_two_stage(
            D=D, algo_name=algo_name, quantize_p=quantize_p,
            acceptance_rule=acceptance_rule, best_known=best_known,
            out_dir=str(out_dir), K=K, L=L,
            coarse_n=coarse_n, span_decades_T0=4.0, span_decades_T1=4.0,
            train_seeds=train_seeds, R_train=R_train, top_n=top_n,
            refine_grid_n=3, refine_step_decades=0.5,
            val_seeds=val_seeds, R_val=R_val, init_seed_mode=init_seed_mode,
            # TA uses sigmoid-derived centers only as a scale-setting heuristic.
            # Metropolis uses its own inverse acceptance formula.
            p0_uphill=0.45, p1_uphill=1e-3, budget=budget, case_name=case_name,
        )
        print(f"[{algo_name}] best:", res["best"])
        for key in ("coarse_runs_csv", "coarse_summary_csv", "coarse_plot_png",
                    "fine_runs_csv", "fine_summary_csv", "fine_plot_png"):
            print(f"{key}: {res[key]}")


if __name__ == "__main__":
    main()
