"""Section 3.3: commitment threshold and M-state stability.

The analysis uses the shared M/E-feasible parameter samples from the final
four-scramble Section 3.2 analysis. The complete four-variable system is
integrated with LSODA. Three model-comparison metrics are computed:

1. Fcrit(0): minimum initial FLI1 that commits to M.
2. |lambda_M|: local restoration rate at the M steady state.
3. Delta_F_critical: FLI1 drop from M that reaches the E basin boundary.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

import fig_3_2_ME_parameter_sensitivity as base


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = base.DATA_DIR
FIG_DIR = base.FIG_DIR
RAW_32 = DATA_DIR / "HSC_3.2_ME_sensitivity_raw_4scrambles.tsv"
OUT_METRICS = DATA_DIR / "HSC_3.3_three_metric_values.tsv"
OUT_SUMMARY = DATA_DIR / "HSC_3.3_three_metric_summary.tsv"
OUT_PAIRS = DATA_DIR / "HSC_3.3_pairwise_metric_advantages.tsv"
OUT_JSON = DATA_DIR / "HSC_3.3_three_metric_metadata.json"
OUT_PDF = BASE_DIR / "HSC_Fig3.3_commitment_stability.pdf"
OUT_PNG = FIG_DIR / "HSC_Fig3.3_commitment_stability.png"

N_BASE = 1024
T_MAX = 500.0
EXTENDED_TIME_LIMITS = (1000.0, 2000.0)
CONVERGENCE_WINDOW = 50.0
CONVERGENCE_POINTS = 101
DERIVATIVE_TOL = 1.0e-4
STATE_CHANGE_TOL = 1.0e-4
F_LOW = 0.25
F_HIGH = 0.75
FCRIT_ITERATIONS = 11

PARAM_COLUMNS = tuple(base.PARAM_NAMES)
MODEL_NAMES = tuple(base.MODEL_NAMES)
MODEL_INFO = tuple(base.MODELS)
PRIMARY_MODELS = ("G2-only", "AND", "BOOST")
MODEL_COLORS = {row[0]: row[4] for row in MODEL_INFO}
MODEL_PARAMS = {
    row[0]: {"beta": float(row[1]), "gamma": float(row[2]), "phi": float(row[3])}
    for row in MODEL_INFO
}


def hill_derivative(value, threshold, exponent):
    value = max(float(value), 0.0)
    threshold = float(threshold)
    if value <= 0.0:
        return 0.0
    threshold_n = threshold**exponent
    return (
        exponent
        * threshold_n
        * value ** (exponent - 1.0)
        / (threshold_n + value**exponent) ** 2
    )


def full_rhs(_t, state, params, beta, gamma, phi):
    g2, p, g1, f_value = np.maximum(np.asarray(state, dtype=float), 0.0)
    values = base.unpack(params)
    n = values["n"]
    h_g2 = base.hill_scalar(g2, base.K_G2, n)
    h_g1 = base.hill_scalar(g1, values["kg1"], n)
    h_p = base.hill_scalar(p, values["kp"], n)
    h_f = base.hill_scalar(f_value, values["kf"], n)
    activation = beta * h_g2 + gamma * h_g1 + phi * h_g1 * h_g2
    total_a = values["a_over_mu_f"] * values["mu_f"]

    dg2 = base.MU_G2 * h_g2 * (1.0 - h_g1) - base.MU_G2 * g2
    dp = (
        values["mu_p"]
        * h_p
        * (1.0 - h_g1)
        * (1.0 - h_g2)
        - (values["mu_p"] + values["delta_p"]) * p
    )
    dg1 = (
        values["mu_g1"]
        * (h_g1 + h_g2)
        * (1.0 - h_p)
        - values["mu_g1"] * g1
    )
    df = values["mu_f"] * (h_f - f_value) + total_a * activation
    return np.array([dg2, dp, dg1, df], dtype=float)


def integrate_full(params, model_name, f0, validate=False, t_end=T_MAX):
    model = MODEL_PARAMS[model_name]
    t_eval = None
    if validate:
        t_eval = np.linspace(
            t_end - CONVERGENCE_WINDOW,
            t_end,
            CONVERGENCE_POINTS,
        )
    solution = solve_ivp(
        full_rhs,
        (0.0, t_end),
        np.array([1.0, 1.0, 0.0, f0], dtype=float),
        args=(params, model["beta"], model["gamma"], model["phi"]),
        method="LSODA",
        rtol=2.0e-6,
        atol=1.0e-9,
        max_step=5.0,
        t_eval=t_eval,
    )
    if not solution.success:
        return {
            "converged": False,
            "terminal": np.full(4, np.nan),
            "residual": np.inf,
            "window_change": np.inf,
            "time_used": t_end,
        }

    terminal = np.maximum(solution.y[:, -1], 0.0)
    residual = float(
        np.linalg.norm(
            full_rhs(
                t_end,
                terminal,
                params,
                model["beta"],
                model["gamma"],
                model["phi"],
            )
        )
    )
    window_change = (
        float(np.max(np.abs(solution.y[:, -1] - solution.y[:, 0])))
        if validate
        else 0.0
    )
    converged = (
        np.isfinite(residual)
        and residual < DERIVATIVE_TOL
        and window_change < STATE_CHANGE_TOL
    )
    return {
        "converged": bool(converged),
        "terminal": terminal,
        "residual": residual,
        "window_change": window_change,
        "time_used": t_end,
    }


def classify_terminal(result):
    if not result["converged"]:
        return "unresolved"
    g2, p, g1, f_value = result["terminal"]
    marker_state = g2 <= 0.25 and p <= 0.20 and g1 >= 0.50
    if not marker_state:
        return "unresolved"
    if f_value >= F_HIGH:
        return "M"
    if f_value <= F_LOW:
        return "E"
    return "unresolved"


def integrate_endpoint(params, model_name, f0):
    result = integrate_full(params, model_name, f0, validate=True)
    if result["converged"]:
        return result
    for time_limit in EXTENDED_TIME_LIMITS:
        result = integrate_full(
            params,
            model_name,
            f0,
            validate=True,
            t_end=time_limit,
        )
        if result["converged"]:
            return result
    return result


def critical_initial_f(params, model_name, low_result, high_result):
    if classify_terminal(low_result) != "E":
        return np.nan, "low_not_E"
    if classify_terminal(high_result) != "M":
        return np.nan, "high_not_M"

    lower = 0.0
    upper = 1.0
    bisection_horizon = max(low_result["time_used"], high_result["time_used"])
    for _ in range(FCRIT_ITERATIONS):
        midpoint = 0.5 * (lower + upper)
        result = integrate_full(
            params,
            model_name,
            midpoint,
            validate=False,
            t_end=bisection_horizon,
        )
        state = classify_terminal(result)
        if state == "M":
            upper = midpoint
        elif state == "E":
            lower = midpoint
        else:
            return np.nan, "bisection_unresolved"
    return 0.5 * (lower + upper), "ok"


def local_stability_rates(params, model_name, terminal):
    values = base.unpack(params)
    g2, p, g1, _f_value = terminal
    n = values["n"]
    h_g2 = base.hill_scalar(g2, base.K_G2, n)
    h_g1 = base.hill_scalar(g1, values["kg1"], n)
    model = MODEL_PARAMS[model_name]
    drive = values["a_over_mu_f"] * (
        model["beta"] * h_g2
        + model["gamma"] * h_g1
        + model["phi"] * h_g1 * h_g2
    )
    stable_roots = base.stable_f_roots(drive, values["kf"], n)
    if len(stable_roots) < 2:
        return np.nan, np.nan, np.nan, np.nan, np.nan

    f_e = min(stable_roots)
    f_m = max(stable_roots)
    h_prime_m = hill_derivative(f_m, values["kf"], n)
    h_prime_e = hill_derivative(f_e, values["kf"], n)
    lambda_m = values["mu_f"] * (h_prime_m - 1.0)
    lambda_e = values["mu_f"] * (h_prime_e - 1.0)

    def scalar_rhs(f_scan):
        return -f_scan + base.hill_scalar(f_scan, values["kf"], n) + drive

    left = f_e + 1.0e-8
    right = f_m - 1.0e-8
    if scalar_rhs(left) * scalar_rhs(right) >= 0.0:
        return f_e, f_m, lambda_m, lambda_e, np.nan
    f_unstable = float(brentq(scalar_rhs, left, right, xtol=1.0e-11))
    return f_e, f_m, lambda_m, lambda_e, f_unstable


def evaluate_model(params, model_name):
    low_result = integrate_endpoint(params, model_name, 0.0)
    high_result = integrate_endpoint(params, model_name, 1.0)
    low_state = classify_terminal(low_result)
    high_state = classify_terminal(high_result)
    fcrit, fcrit_status = critical_initial_f(
        params,
        model_name,
        low_result,
        high_result,
    )

    f_e = np.nan
    f_m = np.nan
    lambda_m = np.nan
    lambda_e = np.nan
    f_unstable = np.nan
    if high_state == "M":
        f_e, f_m, lambda_m, lambda_e, f_unstable = local_stability_rates(
            params,
            model_name,
            high_result["terminal"],
        )
    delta_critical = f_m - f_unstable if np.isfinite(f_unstable) else np.nan
    valid = (
        low_state == "E"
        and high_state == "M"
        and fcrit_status == "ok"
        and np.isfinite(fcrit)
        and np.isfinite(lambda_m)
        and np.isfinite(lambda_e)
        and lambda_m < 0.0
        and lambda_e < 0.0
        and np.isfinite(delta_critical)
        and delta_critical > 0.0
    )
    if valid:
        invalid_reason = "ok"
    elif low_state != "E":
        invalid_reason = f"low_{low_state}"
    elif high_state != "M":
        invalid_reason = f"high_{high_state}"
    else:
        invalid_reason = fcrit_status
    return {
        "model": model_name,
        "valid": int(valid),
        "invalid_reason": invalid_reason,
        "low_state": low_state,
        "high_state": high_state,
        "low_terminal_F": float(low_result["terminal"][3])
        if np.isfinite(low_result["terminal"][3])
        else np.nan,
        "high_terminal_F": float(high_result["terminal"][3])
        if np.isfinite(high_result["terminal"][3])
        else np.nan,
        "Fcrit": float(fcrit),
        "F_E": float(f_e),
        "F_M": float(f_m),
        "F_unstable": float(f_unstable),
        "lambda_M": float(lambda_m),
        "lambda_E": float(lambda_e),
        "abs_lambda_M": float(abs(lambda_m)) if np.isfinite(lambda_m) else np.nan,
        "Delta_F_critical": float(delta_critical),
        "low_residual": float(low_result["residual"]),
        "high_residual": float(high_result["residual"]),
        "low_window_change": float(low_result["window_change"]),
        "high_window_change": float(high_result["window_change"]),
    }


def evaluate_parameter_row(row):
    params = row[list(PARAM_COLUMNS)].to_numpy(dtype=float)
    return [
        {
            "scramble": int(row["scramble"]),
            "sample_id": int(row["sample_id"]),
            **evaluate_model(params, model_name),
        }
        for model_name in MODEL_NAMES
    ]


def summarize_metrics(metrics):
    summary_rows = []
    for model_name in MODEL_NAMES:
        subset = metrics[
            (metrics["model"] == model_name) & (metrics["valid"] == 1)
        ]
        row = {
            "model": model_name,
            "valid_samples": int(len(subset)),
            "valid_fraction": float(
                len(subset) / max((metrics["model"] == model_name).sum(), 1)
            ),
        }
        for metric in ("Fcrit", "abs_lambda_M", "Delta_F_critical"):
            values = subset[metric].to_numpy(dtype=float)
            row[f"{metric}_median"] = float(np.nanmedian(values))
            row[f"{metric}_q25"] = float(np.nanquantile(values, 0.25))
            row[f"{metric}_q75"] = float(np.nanquantile(values, 0.75))
        summary_rows.append(row)
    return pd.DataFrame(summary_rows)


def pairwise_advantages(metrics):
    valid = metrics[metrics["valid"] == 1].copy()
    wide = valid.pivot_table(
        index=["scramble", "sample_id"],
        columns="model",
        values=["Fcrit", "abs_lambda_M", "Delta_F_critical"],
        aggfunc="first",
    )
    rows = []
    for first_index, first in enumerate(MODEL_NAMES):
        for second in MODEL_NAMES[first_index + 1 :]:
            columns = [
                ("Fcrit", first),
                ("Fcrit", second),
                ("abs_lambda_M", first),
                ("abs_lambda_M", second),
                ("Delta_F_critical", first),
                ("Delta_F_critical", second),
            ]
            pair = wide[columns].dropna()
            fcrit_first = pair[("Fcrit", first)].to_numpy(dtype=float)
            fcrit_second = pair[("Fcrit", second)].to_numpy(dtype=float)
            lambda_first = pair[("abs_lambda_M", first)].to_numpy(dtype=float)
            lambda_second = pair[("abs_lambda_M", second)].to_numpy(dtype=float)
            delta_first = pair[("Delta_F_critical", first)].to_numpy(dtype=float)
            delta_second = pair[("Delta_F_critical", second)].to_numpy(dtype=float)
            rows.append(
                {
                    "model_A": first,
                    "model_B": second,
                    "paired_samples": int(len(pair)),
                    "P_A_lower_Fcrit": float(np.mean(fcrit_first < fcrit_second)),
                    "P_equal_Fcrit": float(np.mean(np.isclose(fcrit_first, fcrit_second, rtol=0.0, atol=1.0e-14))),
                    "P_A_higher_Fcrit": float(np.mean(fcrit_first > fcrit_second)),
                    "P_A_higher_abs_lambda_M": float(np.mean(lambda_first > lambda_second)),
                    "P_equal_abs_lambda_M": float(np.mean(np.isclose(lambda_first, lambda_second, rtol=0.0, atol=1.0e-14))),
                    "P_A_lower_abs_lambda_M": float(np.mean(lambda_first < lambda_second)),
                    "P_A_larger_Delta_F_critical": float(np.mean(delta_first > delta_second)),
                    "P_equal_Delta_F_critical": float(np.mean(np.isclose(delta_first, delta_second, rtol=0.0, atol=1.0e-14))),
                    "P_A_smaller_Delta_F_critical": float(np.mean(delta_first < delta_second)),
                    "median_Fcrit_difference_A_minus_B": float(np.median(fcrit_first - fcrit_second)),
                    "median_abs_lambda_M_difference_A_minus_B": float(np.median(lambda_first - lambda_second)),
                    "median_Delta_F_critical_difference_A_minus_B": float(np.median(delta_first - delta_second)),
                }
            )
    return pd.DataFrame(rows)


def add_primary_best_wins(metrics):
    primary = metrics[
        (metrics["valid"] == 1) & metrics["model"].isin(PRIMARY_MODELS)
    ].copy()
    best_rows = []
    for (scramble, sample_id), group in primary.groupby(["scramble", "sample_id"]):
        if len(group) != len(PRIMARY_MODELS):
            continue
        row = {"scramble": int(scramble), "sample_id": int(sample_id)}
        for metric, higher_is_better in (
            ("Fcrit", False),
            ("abs_lambda_M", True),
            ("Delta_F_critical", True),
        ):
            values = group[metric].to_numpy(dtype=float)
            best_value = np.nanmax(values) if higher_is_better else np.nanmin(values)
            tolerance = max(1.0e-12, 1.0e-10 * abs(best_value))
            tied_models = sorted(
                group.loc[np.abs(values - best_value) <= tolerance, "model"].tolist()
            )
            strict_models = sorted(
                group.loc[np.isclose(values, best_value, rtol=0.0, atol=1.0e-14), "model"].tolist()
            )
            row[f"best_or_tied_{metric}"] = "|".join(tied_models)
            row[f"strict_best_{metric}"] = (
                strict_models[0] if len(strict_models) == 1 else "tie"
            )
        best_rows.append(row)
    best = pd.DataFrame(best_rows)
    rows = []
    for model_name in PRIMARY_MODELS:
        row = {"model": model_name, "samples_with_all_three_primary_models": int(len(best))}
        for metric in ("Fcrit", "abs_lambda_M", "Delta_F_critical"):
            row[f"best_or_tied_fraction_{metric}"] = float(
                np.mean(
                    best[f"best_or_tied_{metric}"].str.split("|").map(
                        lambda values: model_name in values
                    )
                )
            ) if len(best) else np.nan
            row[f"strict_best_fraction_{metric}"] = float(
                np.mean(best[f"strict_best_{metric}"] == model_name)
            ) if len(best) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_paired_primary(metrics):
    valid = metrics[
        (metrics["valid"] == 1) & metrics["model"].isin(PRIMARY_MODELS)
    ]
    wide = valid.pivot(
        index=["scramble", "sample_id"],
        columns="model",
        values=["Fcrit", "abs_lambda_M", "Delta_F_critical"],
    ).dropna()
    rows = []
    for model_name in PRIMARY_MODELS:
        row = {"model": model_name, "paired_samples": int(len(wide))}
        for metric in ("Fcrit", "abs_lambda_M", "Delta_F_critical"):
            values = wide[(metric, model_name)].to_numpy(dtype=float)
            row[f"{metric}_median"] = float(np.median(values))
            row[f"{metric}_q25"] = float(np.quantile(values, 0.25))
            row[f"{metric}_q75"] = float(np.quantile(values, 0.75))
        rows.append(row)
    return pd.DataFrame(rows)


def plot_metrics(metrics, output_pdf, output_png, models_for_plot=MODEL_NAMES):
    valid = metrics[metrics["valid"] == 1]
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.6), constrained_layout=True)
    metric_info = (
        ("Fcrit", r"Commitment threshold, $F_{\mathrm{crit}}(0)$", "A"),
        ("abs_lambda_M", r"Local M-state stability, $|\lambda_M|$", "B"),
        ("Delta_F_critical", r"Finite perturbation tolerance, $\Delta F_{\mathrm{crit}}$", "C"),
    )
    positions = np.arange(len(models_for_plot))
    for ax, (metric, ylabel, panel) in zip(axes, metric_info):
        distributions = [
            valid.loc[valid["model"] == model_name, metric].to_numpy(dtype=float)
            for model_name in models_for_plot
        ]
        box = ax.boxplot(
            distributions,
            positions=positions,
            widths=0.58,
            patch_artist=True,
            showfliers=False,
        )
        for patch, model_name in zip(box["boxes"], models_for_plot):
            patch.set_facecolor(MODEL_COLORS[model_name])
            patch.set_alpha(0.78)
        ax.set_xticks(positions, models_for_plot, rotation=22, ha="right")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{panel}  {ylabel}", loc="left", fontsize=12, fontweight="bold")
        ax.grid(axis="y", alpha=0.2)
        medians = [float(np.nanmedian(values)) for values in distributions]
        upper = max(float(np.nanquantile(values, 0.9)) for values in distributions)
        lower = min(float(np.nanquantile(values, 0.1)) for values in distributions)
        offset = 0.025 * (upper - lower if upper > lower else 1.0)
        for x_value, median in zip(positions, medians):
            ax.text(
                x_value,
                upper + offset,
                f"{median:.3g}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    fig.savefig(output_pdf, bbox_inches="tight")
    fig.savefig(output_png, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--selection", choices=("all5", "top3"), default="all5")
    args = parser.parse_args()
    started = time.time()

    usecols = ["scramble", "sample_id", "converged"] + list(PARAM_COLUMNS) + [
        f"ME_{name}" for name in MODEL_NAMES
    ]
    raw = pd.read_csv(RAW_32, sep="\t", usecols=usecols)
    base_rows = raw[raw["sample_id"] <= N_BASE].copy()
    selection_models = (
        MODEL_NAMES if args.selection == "all5" else PRIMARY_MODELS
    )
    common = base_rows[
        base_rows[[f"ME_{name}" for name in selection_models]]
        .astype(bool)
        .all(axis=1)
    ].copy()
    common = common.sort_values(["scramble", "sample_id"]).reset_index(drop=True)
    if args.limit > 0:
        common = common.iloc[: args.limit].copy()

    print(f"Common M/E-feasible samples: {len(common)}", flush=True)
    records = []
    with ThreadPoolExecutor(max_workers=max(args.workers, 1)) as executor:
        iterator = executor.map(
            evaluate_parameter_row,
            (row for _, row in common.iterrows()),
        )
        for completed_count, result_rows in enumerate(iterator, start=1):
            records.extend(result_rows)
            if completed_count % 25 == 0 or completed_count == len(common):
                print(
                    f"completed {completed_count}/{len(common)} parameter samples",
                    flush=True,
                )

    metrics = pd.DataFrame(records)
    summary = summarize_metrics(metrics)
    pairs = pairwise_advantages(metrics)
    primary_best = add_primary_best_wins(metrics)
    primary_paired_summary = summarize_paired_primary(metrics)

    suffix = "_test" if args.limit > 0 else ""
    if args.selection == "top3":
        suffix += "_top3"
    out_metrics = OUT_METRICS.with_name(OUT_METRICS.stem + suffix + OUT_METRICS.suffix)
    out_summary = OUT_SUMMARY.with_name(OUT_SUMMARY.stem + suffix + OUT_SUMMARY.suffix)
    out_pairs = OUT_PAIRS.with_name(OUT_PAIRS.stem + suffix + OUT_PAIRS.suffix)
    out_json = OUT_JSON.with_name(OUT_JSON.stem + suffix + OUT_JSON.suffix)
    out_pdf = OUT_PDF.with_name(OUT_PDF.stem + suffix + OUT_PDF.suffix)
    out_png = OUT_PNG.with_name(OUT_PNG.stem + suffix + OUT_PNG.suffix)

    metrics.to_csv(out_metrics, sep="\t", index=False)
    summary.to_csv(out_summary, sep="\t", index=False)
    pairs.to_csv(out_pairs, sep="\t", index=False)
    primary_best.to_csv(
        DATA_DIR / f"HSC_3.3_primary_best_wins{suffix}.tsv",
        sep="\t",
        index=False,
    )
    primary_paired_summary.to_csv(
        DATA_DIR / f"HSC_3.3_three_metric_summary{suffix}_paired.tsv",
        sep="\t",
        index=False,
    )
    plot_metrics(
        metrics,
        out_pdf,
        out_png,
        models_for_plot=PRIMARY_MODELS if args.selection == "top3" else MODEL_NAMES,
    )
    metadata = {
        "source_file": str(RAW_32),
        "sample_selection": (
            "sample_id <= 1024 and all five ME flags = 1"
            if args.selection == "all5"
            else "sample_id <= 1024 and G2-only, AND, and BOOST ME flags = 1"
        ),
        "common_samples": int(len(common)),
        "primary_paired_valid_samples": int(
            primary_paired_summary["paired_samples"].iloc[0]
        ),
        "models": list(MODEL_NAMES),
        "T_MAX": T_MAX,
        "extended_time_limits": list(EXTENDED_TIME_LIMITS),
        "convergence_window": CONVERGENCE_WINDOW,
        "derivative_tolerance": DERIVATIVE_TOL,
        "state_change_tolerance": STATE_CHANGE_TOL,
        "F_low": F_LOW,
        "F_high": F_HIGH,
        "Fcrit_bisection_iterations": FCRIT_ITERATIONS,
        "elapsed_seconds": float(time.time() - started),
    }
    out_json.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(summary.to_string(index=False), flush=True)
    print(primary_best.to_string(index=False), flush=True)
    print(f"Saved metrics: {out_metrics}", flush=True)
    print(f"Saved figure: {out_pdf}", flush=True)


if __name__ == "__main__":
    main()
