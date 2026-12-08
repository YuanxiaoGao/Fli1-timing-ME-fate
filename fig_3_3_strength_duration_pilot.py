"""Two-dimensional strength-duration perturbation pilot for Section 3.3.

The protocol is post-burn-in and uses the same absolute F0 for all three
leading models. Strength and pulse duration are both scanned.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

import fig_3_3_commitment_stability as core
import fig_3_3_postburnin_pulse as post


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = core.DATA_DIR
OUT_VALUES = DATA_DIR / "HSC_3.3_strength_duration_values"
OUT_SUMMARY = DATA_DIR / "HSC_3.3_strength_duration_summary"
OUT_AREA = DATA_DIR / "HSC_3.3_strength_duration_area"
OUT_PAIRS = DATA_DIR / "HSC_3.3_strength_duration_pairwise"
OUT_JSON = DATA_DIR / "HSC_3.3_strength_duration_metadata"

MODELS = tuple(core.PRIMARY_MODELS)
TIME_FRACTIONS = (0.2, 0.5, 0.8)
DURATION_FRACTIONS = (0.05, 0.10, 0.20, 0.30, 0.45, 0.60)
DELTA_MAX = 2.0
BISECTION_ITERATIONS = 6


def critical_delta_2d(
    params,
    model_name,
    f0,
    pulse_start,
    pulse_duration,
    flags,
):
    pulse_end = pulse_start + pulse_duration
    baseline = post.pulse.solve_trajectory(
        params,
        model_name,
        f0,
        pulse_start,
        pulse_end,
        flags,
        0.0,
        post.FINAL_MAX,
    )
    if post.pulse.classify_solution(params, model_name, baseline) != "M":
        return np.nan, "baseline_not_M"

    upper_solution = post.pulse.solve_trajectory(
        params,
        model_name,
        f0,
        pulse_start,
        pulse_end,
        flags,
        DELTA_MAX,
        post.FINAL_MAX,
    )
    if post.pulse.classify_solution(params, model_name, upper_solution) == "M":
        return DELTA_MAX, "M_at_upper_bound"

    lower = 0.0
    upper = DELTA_MAX
    for _ in range(BISECTION_ITERATIONS):
        midpoint = 0.5 * (lower + upper)
        result = post.pulse.solve_trajectory(
            params,
            model_name,
            f0,
            pulse_start,
            pulse_end,
            flags,
            midpoint,
            post.FINAL_MAX,
        )
        if post.pulse.classify_solution(params, model_name, result) == "M":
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
        model_name: post.baseline_reference(params, model_name, f0_common)
        for model_name in MODELS
    }
    if not all(
        np.isfinite(t_m) and np.isfinite(t_b)
        for t_m, t_b in reference.values()
    ):
        return []
    t_m_end = max(t_m for t_m, _ in reference.values())
    t_burn_in = max(t_b for _, t_b in reference.values())
    effective_window = t_m_end - t_burn_in
    if effective_window <= 0.0:
        return []

    records = []
    for scenario_name, *flags in post.SCENARIOS:
        for model_name in MODELS:
            for time_fraction in TIME_FRACTIONS:
                pulse_start = t_burn_in + time_fraction * effective_window
                max_duration_fraction = 1.0 - time_fraction
                for duration_fraction in DURATION_FRACTIONS:
                    if duration_fraction > max_duration_fraction + 1.0e-12:
                        continue
                    pulse_duration = duration_fraction * effective_window
                    critical, status = critical_delta_2d(
                        params,
                        model_name,
                        f0_common,
                        pulse_start,
                        pulse_duration,
                        tuple(flags),
                    )
                    records.append(
                        {
                            "scramble": key[0],
                            "sample_id": key[1],
                            "model": model_name,
                            "scenario": scenario_name,
                            "time_fraction": time_fraction,
                            "duration_fraction": duration_fraction,
                            "pulse_duration": pulse_duration,
                            "critical_delta": critical,
                            "status": status,
                            "common_F0": f0_common,
                            "burn_in_time": t_burn_in,
                            "M_end_time": t_m_end,
                        }
                    )
    return records


def summarize(values):
    valid = values[values["status"].isin(["ok", "M_at_upper_bound"])]
    rows = []
    for scenario_name, *_ in post.SCENARIOS:
        for time_fraction in TIME_FRACTIONS:
            for duration_fraction in DURATION_FRACTIONS:
                for model_name in MODELS:
                    subset = valid[
                        (valid["scenario"] == scenario_name)
                        & (valid["time_fraction"] == time_fraction)
                        & (
                            np.isclose(
                                valid["duration_fraction"],
                                duration_fraction,
                            )
                        )
                        & (valid["model"] == model_name)
                    ]
                    if subset.empty:
                        continue
                    metric = subset["critical_delta"].to_numpy(dtype=float)
                    rows.append(
                        {
                            "scenario": scenario_name,
                            "time_fraction": time_fraction,
                            "duration_fraction": duration_fraction,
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


def duration_areas(values):
    valid = values[values["status"].isin(["ok", "M_at_upper_bound"])]
    rows = []
    for scenario_name, *_ in post.SCENARIOS:
        for model_name in MODELS:
            for (scramble, sample_id), group in valid[
                (valid["scenario"] == scenario_name)
                & (valid["model"] == model_name)
            ].groupby(["scramble", "sample_id"]):
                time_areas = []
                for time_fraction, time_group in group.groupby("time_fraction"):
                    ordered = time_group.sort_values("duration_fraction")
                    if len(ordered) < 2:
                        continue
                    area = float(
                        np.trapezoid(
                            ordered["critical_delta"].to_numpy(dtype=float),
                            ordered["duration_fraction"].to_numpy(dtype=float),
                        )
                    )
                    time_areas.append(area)
                if time_areas:
                    rows.append(
                        {
                            "scramble": int(scramble),
                            "sample_id": int(sample_id),
                            "scenario": scenario_name,
                            "model": model_name,
                            "worst_time_area": float(min(time_areas)),
                        }
                    )
    per_sample = pd.DataFrame(rows)
    summary_rows = []
    for scenario_name, *_ in post.SCENARIOS:
        for model_name in MODELS:
            subset = per_sample[
                (per_sample["scenario"] == scenario_name)
                & (per_sample["model"] == model_name)
            ]
            metric = subset["worst_time_area"].to_numpy(dtype=float)
            summary_rows.append(
                {
                    "scenario": scenario_name,
                    "model": model_name,
                    "valid_samples": int(len(subset)),
                    "median_worst_time_area": float(np.median(metric)),
                    "mean_worst_time_area": float(np.mean(metric)),
                    "q25": float(np.quantile(metric, 0.25)),
                    "q75": float(np.quantile(metric, 0.75)),
                }
            )
    return per_sample, pd.DataFrame(summary_rows)


def pairwise_areas(per_sample):
    rows = []
    for scenario_name, *_ in post.SCENARIOS:
        subset = per_sample[per_sample["scenario"] == scenario_name]
        wide = subset.pivot_table(
            index=["scramble", "sample_id"],
            columns="model",
            values="worst_time_area",
            aggfunc="first",
        )
        for first, second in (
            ("G2-only", "BOOST"),
            ("G2-only", "AND"),
            ("BOOST", "AND"),
        ):
            pair = wide[[first, second]].dropna()
            difference = pair[first] - pair[second]
            rows.append(
                {
                    "scenario": scenario_name,
                    "model_A": first,
                    "model_B": second,
                    "paired_samples": int(len(pair)),
                    "wins": int((difference > 1.0e-12).sum()),
                    "ties": int((np.abs(difference) <= 1.0e-12).sum()),
                    "losses": int((difference < -1.0e-12).sum()),
                    "median_difference": float(np.median(difference)),
                }
            )
    return pd.DataFrame(rows)


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    parser = argparse.ArgumentParser()
    parser.add_argument("--per-scramble", type=int, default=5)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    started = time.time()

    metrics = pd.read_csv(post.METRICS_33, sep="\t")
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
        indices = np.linspace(
            0,
            len(ordered) - 1,
            args.per_scramble,
            dtype=int,
        )
        selected_parts.append(ordered.iloc[indices])
    selected = pd.concat(selected_parts, ignore_index=True)

    raw = pd.read_csv(
        post.RAW_32,
        sep="\t",
        usecols=["scramble", "sample_id"] + list(core.PARAM_COLUMNS),
    )
    raw = raw[raw["sample_id"] <= core.N_BASE]
    work = selected.merge(raw, on=["scramble", "sample_id"], how="left")

    print(f"Strength-duration pilot samples: {len(work)}", flush=True)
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
    summary = summarize(values)
    per_sample_area, area_summary = duration_areas(values)
    pairwise = pairwise_areas(per_sample_area)
    suffix = f"_pilot{len(work)}"
    out_values = Path(str(OUT_VALUES) + suffix + ".tsv")
    out_summary = Path(str(OUT_SUMMARY) + suffix + ".tsv")
    out_area = Path(str(OUT_AREA) + suffix + ".tsv")
    out_pairs = Path(str(OUT_PAIRS) + suffix + ".tsv")
    out_json = Path(str(OUT_JSON) + suffix + ".json")
    values.to_csv(out_values, sep="\t", index=False)
    summary.to_csv(out_summary, sep="\t", index=False)
    area_summary.to_csv(out_area, sep="\t", index=False)
    pairwise.to_csv(out_pairs, sep="\t", index=False)
    metadata = {
        "pilot_samples": int(len(work)),
        "samples_per_scramble": int(args.per_scramble),
        "time_fractions": list(TIME_FRACTIONS),
        "duration_fractions": list(DURATION_FRACTIONS),
        "delta_range": [0.0, DELTA_MAX],
        "bisection_iterations": BISECTION_ITERATIONS,
        "elapsed_seconds": float(time.time() - started),
    }
    out_json.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(area_summary.to_string(index=False), flush=True)
    print(pairwise.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
