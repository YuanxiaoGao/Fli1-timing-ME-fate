"""Post-burn-in single-pulse perturbation pilot for Section 3.3.

The initial FLI1 level is common across the three leading models and is chosen
above every model's Fcrit. Perturbations begin only after G2 first falls below
0.95 of its initial value. Three pulses are tested over the remaining pre-M
interval, with pulse duration equal to 20% of that interval.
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

import fig_3_3_commitment_stability as core
import fig_3_3_timed_pulse_pilot as pulse


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = core.DATA_DIR
METRICS_33 = DATA_DIR / "HSC_3.3_three_metric_values_top3.tsv"
RAW_32 = DATA_DIR / "HSC_3.2_ME_sensitivity_raw_4scrambles.tsv"
OUT_VALUES = DATA_DIR / "HSC_3.3_postburnin_pulse_values"
OUT_WORST = DATA_DIR / "HSC_3.3_postburnin_pulse_worst"
OUT_SUMMARY = DATA_DIR / "HSC_3.3_postburnin_pulse_summary"
OUT_JSON = DATA_DIR / "HSC_3.3_postburnin_pulse_metadata"

MODELS = tuple(core.PRIMARY_MODELS)
TIME_FRACTIONS = (0.2, 0.5, 0.8)
PULSE_WINDOW_FRACTION = 0.2
DELTA_MAX = 1.0
BISECTION_ITERATIONS = 5
BASELINE_MAX = pulse.BASELINE_MAX
FINAL_MAX = pulse.FINAL_MAX
SCENARIOS = pulse.SCENARIOS


def baseline_reference(params, model_name, f0):
    model = core.MODEL_PARAMS[model_name]
    t_eval = np.arange(0.0, BASELINE_MAX + 0.25, 0.25)
    solution = solve_ivp(
        pulse.perturbed_rhs,
        (0.0, BASELINE_MAX),
        np.array([1.0, 1.0, 0.0, f0], dtype=float),
        args=(
            params,
            model["beta"],
            model["gamma"],
            model["phi"],
            0.0,
            0.0,
            False,
            False,
            False,
            False,
            0.0,
        ),
        method="LSODA",
        rtol=2.0e-6,
        atol=1.0e-9,
        max_step=2.0,
        t_eval=t_eval,
    )
    if not solution.success:
        return np.nan, np.nan
    t_m = pulse.first_sustained_crossing(solution.t, solution.y[3])
    g2_below = np.flatnonzero(solution.y[0] <= 0.99)
    t_burn_in = float(solution.t[g2_below[0]]) if len(g2_below) else np.nan
    return t_m, t_burn_in


def critical_delta(
    params,
    model_name,
    f0,
    pulse_start,
    pulse_end,
    flags,
):
    baseline = pulse.solve_trajectory(
        params,
        model_name,
        f0,
        pulse_start,
        pulse_end,
        flags,
        0.0,
        FINAL_MAX,
    )
    if pulse.classify_solution(params, model_name, baseline) != "M":
        return np.nan, "baseline_not_M"

    upper_solution = pulse.solve_trajectory(
        params,
        model_name,
        f0,
        pulse_start,
        pulse_end,
        flags,
        DELTA_MAX,
        FINAL_MAX,
    )
    if pulse.classify_solution(params, model_name, upper_solution) == "M":
        return DELTA_MAX, "M_at_upper_bound"

    lower = 0.0
    upper = DELTA_MAX
    for _ in range(BISECTION_ITERATIONS):
        midpoint = 0.5 * (lower + upper)
        result = pulse.solve_trajectory(
            params,
            model_name,
            f0,
            pulse_start,
            pulse_end,
            flags,
            midpoint,
            FINAL_MAX,
        )
        if pulse.classify_solution(params, model_name, result) == "M":
            lower = midpoint
        else:
            upper = midpoint
    return lower, "ok"


def evaluate_parameter(row, metric_map):
    params = row[list(core.PARAM_COLUMNS)].to_numpy(dtype=float)
    key = (int(row["scramble"]), int(row["sample_id"]))
    fcrit_by_model = metric_map[key]
    f0_common = 1.1 * max(fcrit_by_model.values())

    reference = {
        model_name: baseline_reference(params, model_name, f0_common)
        for model_name in MODELS
    }
    if not all(
        np.isfinite(t_m) and np.isfinite(t_burn_in)
        for t_m, t_burn_in in reference.values()
    ):
        return []
    t_m_end = max(t_m for t_m, _ in reference.values())
    t_burn_in = max(t_burn_in for _, t_burn_in in reference.values())
    effective_window = t_m_end - t_burn_in
    if effective_window <= 0.0:
        return []
    pulse_duration = PULSE_WINDOW_FRACTION * effective_window

    rows = []
    for scenario_name, *flags in SCENARIOS:
        for model_name in MODELS:
            by_time = {}
            for time_fraction in TIME_FRACTIONS:
                pulse_start = (
                    t_burn_in + time_fraction * effective_window
                )
                pulse_end = pulse_start + pulse_duration
                critical, status = critical_delta(
                    params,
                    model_name,
                    f0_common,
                    pulse_start,
                    pulse_end,
                    tuple(flags),
                )
                by_time[time_fraction] = (critical, status)
                rows.append(
                    {
                        "scramble": key[0],
                        "sample_id": key[1],
                        "model": model_name,
                        "scenario": scenario_name,
                        "time_fraction": time_fraction,
                        "critical_delta": critical,
                        "status": status,
                        "common_F0": f0_common,
                        "burn_in_time": t_burn_in,
                        "M_end_time": t_m_end,
                        "pulse_duration": pulse_duration,
                    }
                )
            finite_times = [
                time_fraction
                for time_fraction, (critical, _) in by_time.items()
                if np.isfinite(critical)
            ]
            if finite_times:
                worst_time = min(
                    finite_times,
                    key=lambda time_fraction: by_time[time_fraction][0],
                )
                worst_delta, worst_status = by_time[worst_time]
            else:
                worst_time = np.nan
                worst_delta = np.nan
                worst_status = "no_valid_time"
            rows.append(
                {
                    "scramble": key[0],
                    "sample_id": key[1],
                    "model": model_name,
                    "scenario": scenario_name,
                    "time_fraction": "worst",
                    "critical_delta": worst_delta,
                    "status": worst_status,
                    "common_F0": f0_common,
                    "burn_in_time": t_burn_in,
                    "M_end_time": t_m_end,
                    "pulse_duration": pulse_duration,
                }
            )
    return rows


def summarize(values):
    valid = values[values["status"].isin(["ok", "M_at_upper_bound"])]
    rows = []
    for scenario_name, *_ in SCENARIOS:
        for time_fraction in (*TIME_FRACTIONS, "worst"):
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
        ordered = group.sort_values(["max_Fcrit", "sample_id"]).reset_index(drop=True)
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

    print(f"Post-burn-in pilot samples: {len(work)}", flush=True)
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
    suffix = f"_pilot{len(work)}"
    out_values = Path(str(OUT_VALUES) + suffix + ".tsv")
    out_worst = Path(str(OUT_WORST) + suffix + ".tsv")
    out_summary = Path(str(OUT_SUMMARY) + suffix + ".tsv")
    out_json = Path(str(OUT_JSON) + suffix + ".json")
    values.to_csv(out_values, sep="\t", index=False)
    worst.to_csv(out_worst, sep="\t", index=False)
    summary.to_csv(out_summary, sep="\t", index=False)
    metadata = {
        "pilot_samples": int(len(work)),
        "samples_per_scramble": int(args.per_scramble),
        "selection_mode": "max_Fcrit_quantiles",
        "initial_F": "1.1 * max_i(Fcrit_i)",
        "burn_in_rule": "first t with G2 <= 0.99 * G2(0)",
        "time_fractions_over_remaining_pre_M_window": list(TIME_FRACTIONS),
        "pulse_duration_fraction_of_effective_window": PULSE_WINDOW_FRACTION,
        "delta_range": [0.0, DELTA_MAX],
        "scenarios": [row[0] for row in SCENARIOS],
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
