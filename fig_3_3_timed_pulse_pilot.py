"""Pilot analysis of single pre-commitment pulses for Section 3.3.

For each parameter, all three leading models start from the same absolute
initial FLI1 level:

    F0 = 1.1 * max(Fcrit_G2-only, Fcrit_AND, Fcrit_BOOST).

A single pulse is applied at normalized pre-M time s=0.2, 0.5, or 0.8.
For each time, the maximum perturbation strength compatible with stable M is
computed. The worst time is the one with the smallest critical strength.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

import fig_3_2_ME_parameter_sensitivity as base
import fig_3_3_commitment_stability as core


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = base.DATA_DIR
METRICS_33 = DATA_DIR / "HSC_3.3_three_metric_values_top3.tsv"
RAW_32 = DATA_DIR / "HSC_3.2_ME_sensitivity_raw_4scrambles.tsv"
OUT_VALUES = DATA_DIR / "HSC_3.3_timed_pulse_values.tsv"
OUT_WORST = DATA_DIR / "HSC_3.3_timed_pulse_worst.tsv"
OUT_SUMMARY = DATA_DIR / "HSC_3.3_timed_pulse_summary.tsv"
OUT_JSON = DATA_DIR / "HSC_3.3_timed_pulse_metadata.json"

MODELS = tuple(core.PRIMARY_MODELS)
TIME_GRIDS_BY_SCENARIO = {
    "G2_down": (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 0.9),
    "G1_down": (0.0, 0.2, 0.5, 0.8),
    "P_up": (0.0, 0.2, 0.5, 0.8),
    "F_down": (0.0, 0.025, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.55, 0.70, 0.85),
    "G2_down_G1_down": (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 0.9),
    "G2_down_P_up": (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 0.9),
    "G1_down_P_up": (0.0, 0.2, 0.5, 0.8),
    "G2_down_G1_down_P_up": (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 0.9),
    "G2_down_G1_down_P_up_F_down": (
        0.0,
        0.025,
        0.05,
        0.10,
        0.15,
        0.20,
        0.25,
        0.30,
        0.40,
        0.55,
        0.70,
        0.85,
    ),
}
PULSE_DURATION = 2.0
DELTA_MAX = 1.0
BISECTION_ITERATIONS = 5
BASELINE_MAX = 250.0
FINAL_MAX = 250.0

SCENARIOS = (
    ("G2_down", True, False, False, False),
    ("G1_down", False, True, False, False),
    ("P_up", False, False, True, False),
    ("F_down", False, False, False, True),
    ("G2_down_G1_down", True, True, False, False),
    ("G2_down_P_up", True, False, True, False),
    ("G1_down_P_up", False, True, True, False),
    ("G2_down_G1_down_P_up", True, True, True, False),
    ("G2_down_G1_down_P_up_F_down", True, True, True, True),
)


def perturbed_rhs(
    t,
    state,
    params,
    beta,
    gamma,
    phi,
    pulse_start,
    pulse_end,
    g2_down,
    g1_down,
    p_up,
    f_down,
    delta,
):
    g2, p, g1, f_value = np.maximum(np.asarray(state, dtype=float), 0.0)
    values = base.unpack(params)
    n = values["n"]
    h_g2 = base.hill_scalar(g2, base.K_G2, n)
    h_g1 = base.hill_scalar(g1, values["kg1"], n)
    h_p = base.hill_scalar(p, values["kp"], n)
    h_f = base.hill_scalar(f_value, values["kf"], n)
    activation = beta * h_g2 + gamma * h_g1 + phi * h_g1 * h_g2
    total_a = values["a_over_mu_f"] * values["mu_f"]
    active = pulse_start <= t < pulse_end
    g2_scale = max(1.0 - delta, 0.0) if active and g2_down else 1.0
    g1_scale = max(1.0 - delta, 0.0) if active and g1_down else 1.0
    p_scale = 1.0 + delta if active and p_up else 1.0
    f_extra = delta if active and f_down else 0.0

    dg2 = g2_scale * base.MU_G2 * h_g2 * (1.0 - h_g1) - base.MU_G2 * g2
    dp = (
        p_scale
        * values["mu_p"]
        * h_p
        * (1.0 - h_g1)
        * (1.0 - h_g2)
        - (values["mu_p"] + values["delta_p"]) * p
    )
    dg1 = (
        g1_scale
        * values["mu_g1"]
        * (h_g1 + h_g2)
        * (1.0 - h_p)
        - values["mu_g1"] * g1
    )
    df = values["mu_f"] * (h_f - f_value) + total_a * activation
    df -= f_extra * values["mu_f"] * f_value
    return np.array([dg2, dp, dg1, df], dtype=float)


def solve_trajectory(
    params,
    model_name,
    f0,
    pulse_start,
    pulse_end,
    flags,
    delta,
    final_time,
    with_trajectory=False,
):
    model = core.MODEL_PARAMS[model_name]
    t_eval = (
        np.linspace(0.0, final_time, int(final_time) + 1)
        if with_trajectory
        else None
    )
    return solve_ivp(
        perturbed_rhs,
        (0.0, final_time),
        np.array([1.0, 1.0, 0.0, f0], dtype=float),
        args=(
            params,
            model["beta"],
            model["gamma"],
            model["phi"],
            pulse_start,
            pulse_end,
            *flags,
            delta,
        ),
        method="LSODA",
        rtol=2.0e-6,
        atol=1.0e-9,
        max_step=2.0,
        t_eval=t_eval,
    )


def first_sustained_crossing(t_values, f_values, threshold=0.75, hold=5.0):
    above = f_values >= threshold
    for index in np.flatnonzero(above):
        end_index = np.searchsorted(
            t_values,
            t_values[index] + hold,
            side="right",
        )
        if end_index <= len(above) and np.all(above[index:end_index]):
            return float(t_values[index])
    return np.nan


def baseline_m_time(params, model_name, f0):
    solution = solve_trajectory(
        params,
        model_name,
        f0,
        0.0,
        0.0,
        (False, False, False, False),
        0.0,
        BASELINE_MAX,
        with_trajectory=True,
    )
    if not solution.success:
        return np.nan
    return first_sustained_crossing(solution.t, solution.y[3])


def classify_solution(params, model_name, solution):
    if not solution.success:
        return "unresolved"
    terminal = np.maximum(solution.y[:, -1], 0.0)
    model = core.MODEL_PARAMS[model_name]
    residual = np.linalg.norm(
        core.full_rhs(
            FINAL_MAX,
            terminal,
            params,
            model["beta"],
            model["gamma"],
            model["phi"],
        )
    )
    if residual >= 1.0e-4:
        return "unresolved"
    g2, p, g1, f_value = terminal
    if not (g2 <= 0.25 and p <= 0.20 and g1 >= 0.50):
        return "unresolved"
    if f_value >= 0.75:
        return "M"
    if f_value <= 0.25:
        return "E"
    return "unresolved"


def critical_delta(
    params,
    model_name,
    f0,
    pulse_start,
    flags,
):
    baseline = solve_trajectory(
        params,
        model_name,
        f0,
        pulse_start,
        pulse_start + PULSE_DURATION,
        flags,
        0.0,
        FINAL_MAX,
    )
    if classify_solution(params, model_name, baseline) != "M":
        return np.nan, "baseline_not_M"

    upper_solution = solve_trajectory(
        params,
        model_name,
        f0,
        pulse_start,
        pulse_start + PULSE_DURATION,
        flags,
        DELTA_MAX,
        FINAL_MAX,
    )
    if classify_solution(params, model_name, upper_solution) == "M":
        return DELTA_MAX, "M_at_upper_bound"

    lower = 0.0
    upper = DELTA_MAX
    for _ in range(BISECTION_ITERATIONS):
        midpoint = 0.5 * (lower + upper)
        result = solve_trajectory(
            params,
            model_name,
            f0,
            pulse_start,
            pulse_start + PULSE_DURATION,
            flags,
            midpoint,
            FINAL_MAX,
        )
        if classify_solution(params, model_name, result) == "M":
            lower = midpoint
        else:
            upper = midpoint
    return lower, "ok"


def evaluate_parameter(row, metric_map):
    params = row[list(core.PARAM_COLUMNS)].to_numpy(dtype=float)
    key = (int(row["scramble"]), int(row["sample_id"]))
    fcrit_by_model = metric_map[key]
    f0_common = 1.1 * max(fcrit_by_model.values())
    m_times = {
        model_name: baseline_m_time(params, model_name, f0_common)
        for model_name in MODELS
    }
    if not all(np.isfinite(value) for value in m_times.values()):
        return []
    perturbation_end = max(m_times.values())
    values = []
    for scenario_name, *flags in SCENARIOS:
        for model_name in MODELS:
            by_time = {}
            for time_fraction in TIME_GRIDS_BY_SCENARIO[scenario_name]:
                pulse_start = time_fraction * perturbation_end
                critical, status = critical_delta(
                    params,
                    model_name,
                    f0_common,
                    pulse_start,
                    tuple(flags),
                )
                by_time[time_fraction] = (critical, status)
                values.append(
                    {
                        "scramble": key[0],
                        "sample_id": key[1],
                        "model": model_name,
                        "scenario": scenario_name,
                        "time_fraction": time_fraction,
                        "critical_delta": critical,
                        "status": status,
                        "common_F0": f0_common,
                        "perturbation_end": perturbation_end,
                    }
                )
            finite_times = [
                time_fraction
                for time_fraction, (critical, _status) in by_time.items()
                if np.isfinite(critical)
            ]
            if finite_times:
                worst_time = min(
                    finite_times,
                    key=lambda time_fraction: by_time[time_fraction][0],
                )
                worst_delta = by_time[worst_time][0]
                worst_status = by_time[worst_time][1]
            else:
                worst_time = np.nan
                worst_delta = np.nan
                worst_status = "no_valid_time"
            values.append(
                {
                    "scramble": key[0],
                    "sample_id": key[1],
                    "model": model_name,
                    "scenario": scenario_name,
                    "time_fraction": "worst",
                    "critical_delta": worst_delta,
                    "status": worst_status,
                    "common_F0": f0_common,
                    "perturbation_end": perturbation_end,
                }
            )
    return values


def summarize(values):
    valid = values[values["status"].isin(["ok", "M_at_upper_bound"])]
    rows = []
    for scenario_name, *_ in SCENARIOS:
        for time_fraction in (*TIME_GRIDS_BY_SCENARIO[scenario_name], "worst"):
            for model_name in MODELS:
                subset = valid[
                    (valid["scenario"] == scenario_name)
                    & (valid["time_fraction"] == time_fraction)
                    & (valid["model"] == model_name)
                ]
                metric = subset["critical_delta"].to_numpy(dtype=float)
                rows.append(
                    {
                        "scenario": scenario_name,
                        "time_fraction": time_fraction,
                        "model": model_name,
                        "valid_samples": int(len(subset)),
                        "median_critical_delta": float(np.median(metric)),
                        "mean_critical_delta": float(np.mean(metric)),
                        "q25": float(np.quantile(metric, 0.25)),
                        "q75": float(np.quantile(metric, 0.75)),
                        "upper_bound_fraction": float(
                            np.mean(subset["status"] == "M_at_upper_bound")
                        ),
                    }
                )
    return pd.DataFrame(rows)


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    parser = argparse.ArgumentParser()
    parser.add_argument("--per-scramble", type=int, default=10)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--selection-mode",
        choices=("fcrit", "sample_id"),
        default="fcrit",
    )
    args = parser.parse_args()
    started = time.time()

    metrics = pd.read_csv(METRICS_33, sep="\t")
    primary = metrics[
        (metrics["valid"] == 1) & metrics["model"].isin(MODELS)
    ].copy()
    paired = (
        primary.groupby(["scramble", "sample_id"])["model"]
        .nunique()
        .loc[lambda values: values == len(MODELS)]
        .reset_index()[["scramble", "sample_id"]]
    )
    metric_map = {
        (int(key[0]), int(key[1])): dict(
            zip(group["model"], group["Fcrit"])
        )
        for key, group in primary.groupby(["scramble", "sample_id"])
    }
    paired["max_Fcrit"] = [
        max(metric_map[(int(row.scramble), int(row.sample_id))].values())
        for row in paired.itertuples(index=False)
    ]

    selected_parts = []
    for scramble, group in paired.groupby("scramble"):
        sort_columns = (
            ["max_Fcrit", "sample_id"]
            if args.selection_mode == "fcrit"
            else ["sample_id"]
        )
        ordered = group.sort_values(sort_columns).reset_index(drop=True)
        if len(ordered) <= args.per_scramble:
            selected_parts.append(ordered)
            continue
        indices = np.linspace(
            0,
            len(ordered) - 1,
            args.per_scramble,
            dtype=int,
        )
        selected_parts.append(ordered.iloc[indices])
    selected = pd.concat(selected_parts, ignore_index=True)

    usecols = ["scramble", "sample_id"] + list(core.PARAM_COLUMNS)
    raw = pd.read_csv(RAW_32, sep="\t", usecols=usecols)
    raw = raw[raw["sample_id"] <= core.N_BASE]
    work = selected.merge(raw, on=["scramble", "sample_id"], how="left")

    print(f"Pilot paired samples: {len(work)}", flush=True)
    records = []
    with ThreadPoolExecutor(max_workers=max(args.workers, 1)) as executor:
        for completed_count, result_rows in enumerate(
            executor.map(
                lambda row: evaluate_parameter(row, metric_map),
                (row for _, row in work.iterrows()),
            ),
            start=1,
        ):
            records.extend(result_rows)
            print(f"completed {completed_count}/{len(work)}", flush=True)

    values = pd.DataFrame(records)
    worst = values[values["time_fraction"] == "worst"].copy()
    summary = summarize(values)
    suffix = f"_pilot{len(work)}_{args.selection_mode}"
    out_values = OUT_VALUES.with_name(OUT_VALUES.stem + suffix + OUT_VALUES.suffix)
    out_worst = OUT_WORST.with_name(OUT_WORST.stem + suffix + OUT_WORST.suffix)
    out_summary = OUT_SUMMARY.with_name(OUT_SUMMARY.stem + suffix + OUT_SUMMARY.suffix)
    out_json = OUT_JSON.with_name(OUT_JSON.stem + suffix + OUT_JSON.suffix)
    values.to_csv(out_values, sep="\t", index=False)
    worst.to_csv(out_worst, sep="\t", index=False)
    summary.to_csv(out_summary, sep="\t", index=False)
    metadata = {
        "pilot_samples": int(len(work)),
        "samples_per_scramble": int(args.per_scramble),
        "selection_mode": args.selection_mode,
        "time_grids_by_scenario": {
            scenario: list(TIME_GRIDS_BY_SCENARIO[scenario])
            for scenario, *_ in SCENARIOS
        },
        "pulse_duration": PULSE_DURATION,
        "delta_range": [0.0, DELTA_MAX],
        "bisection_iterations": BISECTION_ITERATIONS,
        "initial_F": "1.1 * max_i(Fcrit_i)",
        "scenarios": [row[0] for row in SCENARIOS],
        "worst_time_rule": "argmin_s critical_delta",
        "elapsed_seconds": float(time.time() - started),
    }
    out_json.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(
        summary[summary["time_fraction"] == "worst"].to_string(index=False),
        flush=True,
    )
    print(f"Saved values: {out_values}", flush=True)


if __name__ == "__main__":
    main()
