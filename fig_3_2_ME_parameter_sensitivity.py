"""Global parameter sensitivity of M/E feasibility in the five FLI1 models.

M/E feasibility is assessed in two stages:
1. integrate the upstream G2-P-G1 system from a common HSC-like state;
2. require the terminal upstream state to pass the M/E marker gate and require
   two stable FLI1 roots, one above 0.75 and one below 0.25.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import time

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
from SALib.analyze import sobol as sobol_analyze
from SALib.sample import sobol as sobol_sample
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "code" / "Data"
FIG_DIR = BASE_DIR / "figure"
OUT_RAW = DATA_DIR / "HSC_3.2_ME_sensitivity_raw.tsv"
OUT_MODEL = DATA_DIR / "HSC_3.2_ME_model_summary.tsv"
OUT_SENS = DATA_DIR / "HSC_3.2_ME_parameter_sensitivity.tsv"
OUT_RANK = DATA_DIR / "HSC_3.2_ME_parameter_ranking.tsv"
OUT_JSON = DATA_DIR / "HSC_3.2_ME_sensitivity_metadata.json"
OUT_FIG_PDF = BASE_DIR / "HSC_Fig3.2_ME_parameter_sensitivity.pdf"
OUT_FIG_PNG = FIG_DIR / "HSC_Fig3.2_ME_parameter_sensitivity.png"

N_BASE = 1024
SEED = 20261120
T_END = 300.0
INITIAL_UPSTREAM = np.array([1.0, 1.0, 0.0])

MU_G2 = 1.0
K_G2 = 0.30

PARAM_NAMES = (
    "mu_P_ratio",
    "mu_G1_ratio",
    "mu_F_ratio",
    "K_P_ratio",
    "K_G1_ratio",
    "K_F_ratio",
    "n",
    "delta_P_ratio",
    "A_over_mu_F",
)
PARAM_LABELS = (
    r"$\mu_P/\mu_{G2}$",
    r"$\mu_{G1}/\mu_{G2}$",
    r"$\mu_F/\mu_{G2}$",
    r"$K_P/K_{G2}$",
    r"$K_{G1}/K_{G2}$",
    r"$K_F/K_{G2}$",
    r"$n$",
    r"$\delta_P/\mu_{G2}$",
    r"$A/\mu_F$",
)
LOWER = np.array(
    [0.005, 0.05, 0.20, 0.25, 0.5, 0.1, 1.5, 0.04, 1.0e-4],
    dtype=float,
)
UPPER = np.array(
    [0.05, 0.50, 1.00, 2.0, 2.0, 1.0, 3.0, 0.05, 1.0],
    dtype=float,
)
LOG_SCALE = np.array(
    [True, True, True, False, False, False, False, False, True],
    dtype=bool,
)
REFERENCE = np.array(
    [0.0105, 0.15, 0.40, 0.50, 1.30, 0.30, 2.0, 0.045, 2.5e-3],
    dtype=float,
)

MODELS = (
    ("G2-only", 1.0, 0.0, 0.0, "#0072B2"),
    ("G1-only", 0.0, 1.0, 0.0, "#E69F00"),
    ("AND", 0.0, 0.0, 1.0, "#CC79A7"),
    ("OR", 0.5, 0.5, 0.0, "#009E73"),
    ("BOOST", 0.5, 0.0, 0.5, "#D55E00"),
)
MODEL_NAMES = tuple(model[0] for model in MODELS)
SHORT_LABELS = ("G2", "G1", "AND", "OR", "BOOST")

ROOT_GRID = np.unique(
    np.concatenate(
        (
            [0.0],
            np.logspace(-8.0, -2.0, 50),
            np.linspace(0.011, 3.0, 500),
        )
    )
)


def scale_unit_rows(unit_rows):
    """Map unit-cube coordinates to the physical parameter ranges."""
    unit_rows = np.asarray(unit_rows, dtype=float)
    physical = np.empty_like(unit_rows)
    for index in range(unit_rows.shape[1]):
        if LOG_SCALE[index]:
            physical[:, index] = 10.0 ** (
                np.log10(LOWER[index])
                + unit_rows[:, index]
                * (np.log10(UPPER[index]) - np.log10(LOWER[index]))
            )
        else:
            physical[:, index] = (
                LOWER[index] + unit_rows[:, index] * (UPPER[index] - LOWER[index])
            )
    return physical


def parameter_coordinates(physical_row):
    physical_row = np.asarray(physical_row, dtype=float)
    coords = np.empty_like(physical_row)
    for index, value in enumerate(physical_row):
        if LOG_SCALE[index]:
            coords[index] = (
                np.log(value) - np.log(LOWER[index])
            ) / (np.log(UPPER[index]) - np.log(LOWER[index]))
        else:
            coords[index] = (value - LOWER[index]) / (UPPER[index] - LOWER[index])
    return coords


def hill_scalar(x, threshold, n):
    x = max(float(x), 0.0)
    threshold = float(threshold)
    if x == 0.0:
        return 0.0
    xn = x**n
    return xn / (threshold**n + xn)


def unpack(params):
    mu_p, mu_g1, mu_f, kp_ratio, kg1_ratio, kf_ratio, n, delta_p, a_over_mu_f = (
        np.asarray(params, dtype=float)
    )
    return {
        "mu_p": mu_p,
        "mu_g1": mu_g1,
        "mu_f": mu_f,
        "kp": kp_ratio * K_G2,
        "kg1": kg1_ratio * K_G2,
        "kf": kf_ratio * K_G2,
        "n": n,
        "delta_p": delta_p,
        "a_over_mu_f": a_over_mu_f,
    }


def upstream_rhs(_t, state, params):
    g2, p, g1 = np.maximum(np.asarray(state, dtype=float), 0.0)
    values = unpack(params)
    n = values["n"]
    kg1 = values["kg1"]
    kp = values["kp"]
    mu_p = values["mu_p"]
    mu_g1 = values["mu_g1"]
    delta_p = values["delta_p"]

    h_g2 = hill_scalar(g2, K_G2, n)
    h_g1 = hill_scalar(g1, kg1, n)
    h_p = hill_scalar(p, kp, n)

    dg2 = MU_G2 * h_g2 * (1.0 - h_g1) - MU_G2 * g2
    dp = (
        mu_p
        * h_p
        * (1.0 - h_g1)
        * (1.0 - h_g2)
        - (mu_p + delta_p) * p
    )
    dg1 = (
        mu_g1
        * (h_g1 + h_g2)
        * (1.0 - h_p)
        - mu_g1 * g1
    )
    return np.array([dg2, dp, dg1], dtype=float)


def integrate_upstream(params):
    solution = solve_ivp(
        upstream_rhs,
        (0.0, T_END),
        INITIAL_UPSTREAM,
        args=(params,),
        method="LSODA",
        rtol=2.0e-6,
        atol=1.0e-9,
        max_step=2.0,
    )
    if not solution.success:
        return False, np.nan, np.nan, np.nan, np.nan

    terminal = np.maximum(solution.y[:, -1], 0.0)
    residual = np.linalg.norm(upstream_rhs(T_END, terminal, params))
    if residual >= 1.0e-4:
        extended = solve_ivp(
            upstream_rhs,
            (0.0, 2.0 * T_END),
            INITIAL_UPSTREAM,
            args=(params,),
            method="LSODA",
            rtol=2.0e-6,
            atol=1.0e-9,
            max_step=5.0,
        )
        if extended.success:
            candidate = np.maximum(extended.y[:, -1], 0.0)
            candidate_residual = np.linalg.norm(
                upstream_rhs(2.0 * T_END, candidate, params)
            )
            if candidate_residual < residual:
                terminal = candidate
                residual = candidate_residual

    if residual >= 1.0e-4:
        long_solution = solve_ivp(
            upstream_rhs,
            (0.0, 4.0 * T_END),
            INITIAL_UPSTREAM,
            args=(params,),
            method="LSODA",
            rtol=1.0e-6,
            atol=1.0e-9,
            max_step=10.0,
        )
        if long_solution.success:
            long_terminal = np.maximum(long_solution.y[:, -1], 0.0)
            long_residual = np.linalg.norm(
                upstream_rhs(4.0 * T_END, long_terminal, params)
            )
            if long_residual < residual:
                terminal = long_terminal
                residual = long_residual

    converged = residual < 1.0e-4
    return (
        bool(converged),
        float(terminal[0]),
        float(terminal[1]),
        float(terminal[2]),
        float(residual),
    )


def stable_f_roots(drive, kf, n):
    def residual(f_value):
        return -f_value + hill_scalar(f_value, kf, n) + drive

    values = np.array([residual(point) for point in ROOT_GRID])
    roots = []
    if abs(values[0]) < 1.0e-12:
        roots.append(0.0)

    for index in np.where(values[:-1] * values[1:] < 0.0)[0]:
        roots.append(
            float(
                brentq(
                    residual,
                    ROOT_GRID[index],
                    ROOT_GRID[index + 1],
                    xtol=1.0e-10,
                )
            )
        )

    unique_roots = []
    for root in roots:
        if root >= 0.0 and not any(abs(root - old) < 1.0e-8 for old in unique_roots):
            unique_roots.append(root)

    stable = []
    threshold_n = kf**n
    for root in unique_roots:
        derivative = (
            -1.0
            + n
            * threshold_n
            * root ** (n - 1.0)
            / (threshold_n + root**n) ** 2
        )
        if derivative < 0.0:
            stable.append(root)
    return sorted(stable)


def evaluate_sample(params):
    converged, g2, p, g1, residual = integrate_upstream(params)
    gate = (
        converged
        and g2 <= 0.25
        and p <= 0.20
        and g1 >= 0.50
    )
    values = unpack(params)
    h_g2 = hill_scalar(g2, K_G2, values["n"]) if np.isfinite(g2) else 0.0
    h_g1 = hill_scalar(g1, values["kg1"], values["n"]) if np.isfinite(g1) else 0.0

    flags = []
    low_branches = []
    high_branches = []
    root_counts = []
    for _, beta, gamma, phi, _ in MODELS:
        if not gate:
            flags.append(False)
            low_branches.append(np.nan)
            high_branches.append(np.nan)
            root_counts.append(0)
            continue

        drive = values["a_over_mu_f"] * (
            beta * h_g2
            + gamma * h_g1
            + phi * h_g1 * h_g2
        )
        roots = stable_f_roots(drive, values["kf"], values["n"])
        flag = len(roots) >= 2 and min(roots) <= 0.25 and max(roots) >= 0.75
        flags.append(bool(flag))
        low_branches.append(float(min(roots)) if roots else np.nan)
        high_branches.append(float(max(roots)) if roots else np.nan)
        root_counts.append(len(roots))

    return {
        "gate": bool(gate),
        "converged": bool(converged),
        "g2_terminal": g2,
        "p_terminal": p,
        "g1_terminal": g1,
        "stationarity_residual": residual,
        "flags": np.asarray(flags, dtype=bool),
        "low_branches": np.asarray(low_branches, dtype=float),
        "high_branches": np.asarray(high_branches, dtype=float),
        "root_counts": np.asarray(root_counts, dtype=int),
    }


def wilson_interval(successes, total, z=1.959963984540054):
    if total == 0:
        return np.nan, np.nan
    p_hat = successes / total
    denominator = 1.0 + z**2 / total
    center = (p_hat + z**2 / (2.0 * total)) / denominator
    half_width = (
        z
        * np.sqrt(
            p_hat * (1.0 - p_hat) / total + z**2 / (4.0 * total**2)
        )
        / denominator
    )
    return center - half_width, center + half_width


def logistic_direction(unit_rows, outcomes):
    """Fit a ridge-logistic model in the unit parameter cube."""
    outcomes = np.asarray(outcomes, dtype=float)
    if outcomes.min() == outcomes.max():
        return np.zeros(unit_rows.shape[1])

    means = unit_rows.mean(axis=0)
    scales = unit_rows.std(axis=0)
    scales[scales == 0.0] = 1.0
    design = np.column_stack(
        (np.ones(unit_rows.shape[0]), (unit_rows - means) / scales)
    )

    def objective(coef):
        linear = design @ coef
        loss = np.mean(np.logaddexp(0.0, linear) - outcomes * linear)
        return loss + 1.0e-3 * np.sum(coef[1:] ** 2)

    result = minimize(
        objective,
        np.zeros(design.shape[1]),
        method="BFGS",
    )
    return result.x[1:]


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    started = time.time()
    problem = {
        "num_vars": len(PARAM_NAMES),
        "names": list(PARAM_NAMES),
        "bounds": [[0.0, 1.0] for _ in PARAM_NAMES],
    }
    unit_rows = sobol_sample.sample(
        problem,
        N_BASE,
        calc_second_order=False,
        scramble=True,
        seed=SEED,
    )
    physical_rows = scale_unit_rows(unit_rows)

    flags = np.zeros((unit_rows.shape[0], len(MODELS)), dtype=bool)
    gates = np.zeros(unit_rows.shape[0], dtype=bool)
    converged = np.zeros(unit_rows.shape[0], dtype=bool)
    terminal_g2 = np.full(unit_rows.shape[0], np.nan)
    terminal_p = np.full(unit_rows.shape[0], np.nan)
    terminal_g1 = np.full(unit_rows.shape[0], np.nan)
    residuals = np.full(unit_rows.shape[0], np.nan)
    low_branches = np.full_like(flags, np.nan, dtype=float)
    high_branches = np.full_like(flags, np.nan, dtype=float)
    root_counts = np.zeros_like(flags, dtype=int)

    print(
        f"Evaluating {unit_rows.shape[0]} Sobol samples "
        f"({len(PARAM_NAMES)} parameters, {len(MODELS)} models)",
        flush=True,
    )
    for sample_index, params in enumerate(physical_rows):
        result = evaluate_sample(params)
        gates[sample_index] = result["gate"]
        converged[sample_index] = result["converged"]
        terminal_g2[sample_index] = result["g2_terminal"]
        terminal_p[sample_index] = result["p_terminal"]
        terminal_g1[sample_index] = result["g1_terminal"]
        residuals[sample_index] = result["stationarity_residual"]
        flags[sample_index] = result["flags"]
        low_branches[sample_index] = result["low_branches"]
        high_branches[sample_index] = result["high_branches"]
        root_counts[sample_index] = result["root_counts"]

        if (sample_index + 1) % 512 == 0:
            print(
                f"  completed {sample_index + 1}/{unit_rows.shape[0]}",
                flush=True,
            )

    with OUT_RAW.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(
            ["sample_id"]
            + [f"u_{name}" for name in PARAM_NAMES]
            + list(PARAM_NAMES)
            + [
                "converged",
                "stationarity_residual",
                "G2_terminal",
                "P_terminal",
                "G1_terminal",
                "ME_gate",
            ]
            + [f"ME_{name}" for name in MODEL_NAMES]
            + [f"low_F_{name}" for name in MODEL_NAMES]
            + [f"high_F_{name}" for name in MODEL_NAMES]
            + [f"stable_roots_{name}" for name in MODEL_NAMES]
        )
        for row_index in range(unit_rows.shape[0]):
            writer.writerow(
                [row_index + 1]
                + unit_rows[row_index].tolist()
                + physical_rows[row_index].tolist()
                + [
                    int(converged[row_index]),
                    residuals[row_index],
                    terminal_g2[row_index],
                    terminal_p[row_index],
                    terminal_g1[row_index],
                    int(gates[row_index]),
                ]
                + flags[row_index].astype(int).tolist()
                + low_branches[row_index].tolist()
                + high_branches[row_index].tolist()
                + root_counts[row_index].tolist()
            )

    # The first N rows of the Saltelli matrix are the A matrix.
    base_units = unit_rows[:N_BASE]
    model_summary_rows = []
    sensitivity_rows = []
    overall_st = {name: [] for name in PARAM_NAMES}

    for model_index, (model_name, _, _, _, _) in enumerate(MODELS):
        outcomes = flags[:, model_index].astype(float)
        base_outcomes = outcomes[:N_BASE]
        successes = int(base_outcomes.sum())
        fraction = successes / N_BASE
        ci_low, ci_high = wilson_interval(successes, N_BASE)

        analysis = sobol_analyze.analyze(
            problem,
            outcomes,
            calc_second_order=False,
            num_resamples=256,
            conf_level=0.95,
            seed=SEED,
        )
        s1 = np.nan_to_num(np.asarray(analysis["S1"], dtype=float))
        st = np.nan_to_num(np.asarray(analysis["ST"], dtype=float))
        st_conf = np.nan_to_num(np.asarray(analysis["ST_conf"], dtype=float))
        logistic = logistic_direction(base_units, base_outcomes)

        directions = []
        for param_index in range(len(PARAM_NAMES)):
            low_mask = base_units[:, param_index] <= 0.25
            high_mask = base_units[:, param_index] >= 0.75
            low_mean = (
                float(base_outcomes[low_mask].mean())
                if np.any(low_mask)
                else np.nan
            )
            high_mean = (
                float(base_outcomes[high_mask].mean())
                if np.any(high_mask)
                else np.nan
            )
            directions.append(high_mean - low_mean)
        directions = np.asarray(directions)

        st_rank = np.argsort(st)[::-1]
        strongest_index = int(st_rank[0])
        weakest_index = int(st_rank[-1])
        model_summary_rows.append(
            {
                "model": model_name,
                "ME_fraction": fraction,
                "CI95_low": ci_low,
                "CI95_high": ci_high,
                "strongest_parameter": PARAM_NAMES[strongest_index],
                "strongest_ST": st[strongest_index],
                "strongest_direction": directions[strongest_index],
                "weakest_parameter": PARAM_NAMES[weakest_index],
                "weakest_ST": st[weakest_index],
            }
        )

        for param_index, param_name in enumerate(PARAM_NAMES):
            overall_st[param_name].append(st[param_index])
            sensitivity_rows.append(
                {
                    "model": model_name,
                    "parameter": param_name,
                    "S1": s1[param_index],
                    "ST": st[param_index],
                    "ST_conf": st_conf[param_index],
                    "interaction_ST_minus_S1": st[param_index] - s1[param_index],
                    "direction_high_minus_low": directions[param_index],
                    "standardized_logistic_coefficient": logistic[param_index],
                }
            )

    model_summary_rows.sort(key=lambda row: row["ME_fraction"], reverse=True)
    with OUT_MODEL.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(model_summary_rows[0].keys()),
            delimiter="\t",
        )
        writer.writeheader()
        writer.writerows(model_summary_rows)

    with OUT_SENS.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(sensitivity_rows[0].keys()),
            delimiter="\t",
        )
        writer.writeheader()
        writer.writerows(sensitivity_rows)

    ranking_rows = []
    for param_name in PARAM_NAMES:
        values = np.asarray(overall_st[param_name], dtype=float)
        ranking_rows.append(
            {
                "parameter": param_name,
                "mean_ST_across_models": float(values.mean()),
                "max_ST_across_models": float(values.max()),
                "models_with_ST_above_0.05": int(np.sum(values > 0.05)),
            }
        )
    ranking_rows.sort(
        key=lambda row: row["mean_ST_across_models"],
        reverse=True,
    )
    with OUT_RANK.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(ranking_rows[0].keys()),
            delimiter="\t",
        )
        writer.writeheader()
        writer.writerows(ranking_rows)

    reference_result = evaluate_sample(REFERENCE)
    metadata = {
        "seed": SEED,
        "sobol_base_samples": N_BASE,
        "total_sobol_model_evaluations": int(unit_rows.shape[0]),
        "t_end": T_END,
        "initial_upstream": INITIAL_UPSTREAM.tolist(),
        "parameter_names": list(PARAM_NAMES),
        "lower_bounds": LOWER.tolist(),
        "upper_bounds": UPPER.tolist(),
        "log_scaled_parameters": [
            PARAM_NAMES[i] for i in range(len(PARAM_NAMES)) if LOG_SCALE[i]
        ],
        "reference_parameters": REFERENCE.tolist(),
        "reference_ME_gate": reference_result["gate"],
        "reference_ME_flags": dict(
            zip(MODEL_NAMES, reference_result["flags"].astype(int).tolist())
        ),
        "ME_definition": {
            "G2": "<=0.25",
            "P": "<=0.20",
            "G1": ">=0.50",
            "M_F": ">=0.75",
            "E_F": "<=0.25",
            "requires_two_stable_F_roots": True,
        },
        "elapsed_seconds": time.time() - started,
    }
    OUT_JSON.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    # Four-panel summary.
    model_names = [row["model"] for row in model_summary_rows]
    fractions = np.array([row["ME_fraction"] for row in model_summary_rows])
    ci_low = np.array([row["CI95_low"] for row in model_summary_rows])
    ci_high = np.array([row["CI95_high"] for row in model_summary_rows])
    model_colors = {
        model[0]: model[4]
        for model in MODELS
    }

    st_matrix = np.zeros((len(MODELS), len(PARAM_NAMES)))
    direction_matrix = np.zeros_like(st_matrix)
    for row in sensitivity_rows:
        model_index = MODEL_NAMES.index(row["model"])
        param_index = PARAM_NAMES.index(row["parameter"])
        st_matrix[model_index, param_index] = row["ST"]
        direction_matrix[model_index, param_index] = row[
            "direction_high_minus_low"
        ]

    fig = plt.figure(figsize=(18.0, 11.0))
    grid = fig.add_gridspec(
        2,
        2,
        width_ratios=(0.95, 1.35),
        height_ratios=(0.90, 1.05),
        wspace=0.28,
        hspace=0.32,
    )

    ax_fraction = fig.add_subplot(grid[0, 0])
    y_positions = np.arange(len(model_names))
    ax_fraction.barh(
        y_positions,
        100.0 * fractions,
        color=[model_colors[name] for name in model_names],
        alpha=0.85,
    )
    ax_fraction.errorbar(
        100.0 * fractions,
        y_positions,
        xerr=np.vstack(
            (
                100.0 * (fractions - ci_low),
                100.0 * (ci_high - fractions),
            )
        ),
        fmt="none",
        ecolor="#333333",
        capsize=3,
        linewidth=1.0,
    )
    ax_fraction.set_yticks(y_positions, model_names)
    ax_fraction.invert_yaxis()
    ax_fraction.set_xlabel("M/E-feasible parameter fraction (%)")
    ax_fraction.set_xlim(0.0, 100.0)
    ax_fraction.set_title("M/E feasibility", loc="left", fontweight="bold")
    ax_fraction.grid(axis="x", alpha=0.2)

    ax_st = fig.add_subplot(grid[0, 1])
    st_image = ax_st.imshow(
        st_matrix,
        cmap="YlGnBu",
        vmin=0.0,
        vmax=max(float(st_matrix.max()), 0.05),
        aspect="auto",
    )
    ax_st.set_xticks(
        np.arange(len(PARAM_NAMES)),
        PARAM_LABELS,
        rotation=35,
        ha="right",
    )
    ax_st.set_yticks(np.arange(len(MODELS)), SHORT_LABELS)
    ax_st.set_title("Total-order Sobol index", loc="left", fontweight="bold")
    for row in range(st_matrix.shape[0]):
        for column in range(st_matrix.shape[1]):
            value = st_matrix[row, column]
            text_color = "white" if value > 0.55 * st_image.norm.vmax else "black"
            ax_st.text(
                column,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=7,
                color=text_color,
            )
    st_colorbar = fig.colorbar(st_image, ax=ax_st, fraction=0.035, pad=0.02)
    st_colorbar.set_label("$S_T$")

    ax_direction = fig.add_subplot(grid[1, 0])
    direction_limit = max(float(np.max(np.abs(direction_matrix))), 0.05)
    direction_image = ax_direction.imshow(
        direction_matrix,
        cmap="RdBu_r",
        norm=TwoSlopeNorm(
            vmin=-direction_limit,
            vcenter=0.0,
            vmax=direction_limit,
        ),
        aspect="auto",
    )
    ax_direction.set_xticks(
        np.arange(len(PARAM_NAMES)),
        PARAM_LABELS,
        rotation=35,
        ha="right",
    )
    ax_direction.set_yticks(np.arange(len(MODELS)), SHORT_LABELS)
    ax_direction.set_title(
        "Direction: upper quartile minus lower quartile",
        loc="left",
        fontweight="bold",
    )
    for row in range(direction_matrix.shape[0]):
        for column in range(direction_matrix.shape[1]):
            value = direction_matrix[row, column]
            text_color = "white" if abs(value) > 0.55 * direction_limit else "black"
            ax_direction.text(
                column,
                row,
                f"{value:+.2f}",
                ha="center",
                va="center",
                fontsize=7,
                color=text_color,
            )
    direction_colorbar = fig.colorbar(
        direction_image,
        ax=ax_direction,
        fraction=0.035,
        pad=0.02,
    )
    direction_colorbar.set_label("Δ M/E feasibility")

    ax_rank = fig.add_subplot(grid[1, 1])
    rank_names = [row["parameter"] for row in ranking_rows]
    rank_values = [row["mean_ST_across_models"] for row in ranking_rows]
    rank_labels = [
        PARAM_LABELS[PARAM_NAMES.index(name)]
        for name in rank_names
    ]
    ax_rank.barh(
        np.arange(len(rank_names))[::-1],
        rank_values,
        color="#4C78A8",
        alpha=0.85,
    )
    ax_rank.set_yticks(
        np.arange(len(rank_names))[::-1],
        rank_labels,
    )
    ax_rank.set_xlabel("Mean total-order Sobol index")
    ax_rank.set_title(
        "Overall parameter ranking",
        loc="left",
        fontweight="bold",
    )
    ax_rank.grid(axis="x", alpha=0.2)

    fig.savefig(OUT_FIG_PDF, bbox_inches="tight")
    fig.savefig(OUT_FIG_PNG, dpi=180, bbox_inches="tight")
    plt.close(fig)

    print("Model summary:")
    for row in model_summary_rows:
        print(
            f"  {row['model']}: V_ME={row['ME_fraction']:.4f}, "
            f"strongest={row['strongest_parameter']} "
            f"(ST={row['strongest_ST']:.4f}), "
            f"weakest={row['weakest_parameter']} "
            f"(ST={row['weakest_ST']:.4f})"
        )
    print("Overall parameter ranking:")
    for row in ranking_rows:
        print(
            f"  {row['parameter']}: mean ST="
            f"{row['mean_ST_across_models']:.4f}"
        )
    print(f"Saved raw samples: {OUT_RAW}")
    print(f"Saved model summary: {OUT_MODEL}")
    print(f"Saved sensitivity table: {OUT_SENS}")
    print(f"Saved parameter ranking: {OUT_RANK}")
    print(f"Saved figure: {OUT_FIG_PDF}")


if __name__ == "__main__":
    main()
