"""Four-scramble Sobol analysis of M/E-constrained parameter sensitivity."""

from __future__ import annotations

import csv
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np
from SALib.analyze import sobol as sobol_analyze
from SALib.sample import sobol as sobol_sample
from scipy.stats import t as student_t

import fig_3_2_ME_parameter_sensitivity as base


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = base.DATA_DIR
FIG_DIR = base.FIG_DIR
OUT_RAW = DATA_DIR / "HSC_3.2_ME_sensitivity_raw_4scrambles.tsv"
OUT_REPLICATES = DATA_DIR / "HSC_3.2_ME_replicate_summary.tsv"
OUT_MODEL = DATA_DIR / "HSC_3.2_ME_model_summary.tsv"
OUT_SENS = DATA_DIR / "HSC_3.2_ME_parameter_sensitivity.tsv"
OUT_RANK = DATA_DIR / "HSC_3.2_ME_parameter_ranking.tsv"
OUT_JSON = DATA_DIR / "HSC_3.2_ME_sensitivity_metadata.json"
OUT_FIG_PDF = BASE_DIR / "HSC_Fig3.2_ME_parameter_sensitivity.pdf"
OUT_FIG_PNG = FIG_DIR / "HSC_Fig3.2_ME_parameter_sensitivity.png"

N_BASE = 1024
N_SCRAMBLES = 4
SEEDS = tuple(20261120 + index for index in range(N_SCRAMBLES))

PARAM_NAMES = base.PARAM_NAMES
PARAM_LABELS = base.PARAM_LABELS
MODELS = base.MODELS
MODEL_NAMES = base.MODEL_NAMES
SHORT_LABELS = base.SHORT_LABELS


def evaluate_scramble(seed):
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
        seed=seed,
    )
    physical_rows = base.scale_unit_rows(unit_rows)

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
        f"scramble seed={seed}: evaluating {unit_rows.shape[0]} samples",
        flush=True,
    )
    for sample_index, params in enumerate(physical_rows):
        result = base.evaluate_sample(params)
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

        if (sample_index + 1) % 1024 == 0:
            print(
                f"  completed {sample_index + 1}/{unit_rows.shape[0]}",
                flush=True,
            )

    return {
        "seed": seed,
        "unit_rows": unit_rows,
        "physical_rows": physical_rows,
        "flags": flags,
        "gates": gates,
        "converged": converged,
        "terminal_g2": terminal_g2,
        "terminal_p": terminal_p,
        "terminal_g1": terminal_g1,
        "residuals": residuals,
        "low_branches": low_branches,
        "high_branches": high_branches,
        "root_counts": root_counts,
    }


def summarize_mean_sd(values):
    values = np.asarray(values, dtype=float)
    mean = float(np.mean(values))
    sd = float(np.std(values, ddof=1))
    half_width = float(
        student_t.ppf(0.975, df=N_SCRAMBLES - 1)
        * sd
        / np.sqrt(N_SCRAMBLES)
    )
    return mean, sd, half_width


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    started = time.time()
    with ThreadPoolExecutor(max_workers=N_SCRAMBLES) as executor:
        scrambles = list(executor.map(evaluate_scramble, SEEDS))

    with OUT_RAW.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(
            ["scramble", "seed", "sample_id"]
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
        for scramble_index, result in enumerate(scrambles):
            for row_index in range(N_BASE * (len(PARAM_NAMES) + 2)):
                writer.writerow(
                    [
                        scramble_index + 1,
                        result["seed"],
                        row_index + 1,
                    ]
                    + result["unit_rows"][row_index].tolist()
                    + result["physical_rows"][row_index].tolist()
                    + [
                        int(result["converged"][row_index]),
                        result["residuals"][row_index],
                        result["terminal_g2"][row_index],
                        result["terminal_p"][row_index],
                        result["terminal_g1"][row_index],
                        int(result["gates"][row_index]),
                    ]
                    + result["flags"][row_index].astype(int).tolist()
                    + result["low_branches"][row_index].tolist()
                    + result["high_branches"][row_index].tolist()
                    + result["root_counts"][row_index].tolist()
                )

    problem = {
        "num_vars": len(PARAM_NAMES),
        "names": list(PARAM_NAMES),
        "bounds": [[0.0, 1.0] for _ in PARAM_NAMES],
    }
    replicate_rows = []
    model_replicates = {
        model_name: {
            "fraction": [],
            "s1": [],
            "st": [],
            "direction": [],
            "logistic": [],
            "gate_fraction": [],
        }
        for model_name in MODEL_NAMES
    }

    for scramble_index, result in enumerate(scrambles):
        base_slice = slice(0, N_BASE)
        for model_index, model_name in enumerate(MODEL_NAMES):
            outcomes = result["flags"][:, model_index].astype(float)
            base_outcomes = outcomes[base_slice]
            fraction = float(base_outcomes.mean())
            gate_fraction = float(result["gates"][base_slice].mean())
            analysis = sobol_analyze.analyze(
                problem,
                outcomes,
                calc_second_order=False,
                num_resamples=256,
                conf_level=0.95,
                seed=result["seed"],
            )
            s1 = np.nan_to_num(np.asarray(analysis["S1"], dtype=float))
            st = np.nan_to_num(np.asarray(analysis["ST"], dtype=float))
            base_units = result["unit_rows"][base_slice]
            logistic = base.logistic_direction(base_units, base_outcomes)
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

            model_replicates[model_name]["fraction"].append(fraction)
            model_replicates[model_name]["s1"].append(s1)
            model_replicates[model_name]["st"].append(st)
            model_replicates[model_name]["direction"].append(directions)
            model_replicates[model_name]["logistic"].append(logistic)
            model_replicates[model_name]["gate_fraction"].append(gate_fraction)
            replicate_rows.append(
                {
                    "scramble": scramble_index + 1,
                    "seed": result["seed"],
                    "model": model_name,
                    "ME_fraction": fraction,
                    "ME_gate_fraction": gate_fraction,
                    "strongest_parameter": PARAM_NAMES[int(np.argmax(st))],
                    "strongest_ST": float(np.max(st)),
                }
            )

    replicate_df_rows = replicate_rows
    with OUT_REPLICATES.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(replicate_df_rows[0].keys()),
            delimiter="\t",
        )
        writer.writeheader()
        writer.writerows(replicate_df_rows)

    model_summary_rows = []
    sensitivity_rows = []
    overall_st = {param_name: [] for param_name in PARAM_NAMES}

    for model_name in MODEL_NAMES:
        data = model_replicates[model_name]
        fraction_mean, fraction_sd, fraction_half = summarize_mean_sd(
            data["fraction"]
        )
        gate_mean, gate_sd, gate_half = summarize_mean_sd(data["gate_fraction"])
        s1_array = np.asarray(data["s1"], dtype=float)
        st_array = np.asarray(data["st"], dtype=float)
        direction_array = np.asarray(data["direction"], dtype=float)
        logistic_array = np.asarray(data["logistic"], dtype=float)

        s1_mean = s1_array.mean(axis=0)
        s1_sd = s1_array.std(axis=0, ddof=1)
        st_mean = st_array.mean(axis=0)
        st_sd = st_array.std(axis=0, ddof=1)
        direction_mean = direction_array.mean(axis=0)
        direction_sd = direction_array.std(axis=0, ddof=1)
        logistic_mean = logistic_array.mean(axis=0)

        strongest_index = int(np.argmax(st_mean))
        weakest_index = int(np.argmin(st_mean))
        model_summary_rows.append(
            {
                "model": model_name,
                "ME_fraction_mean": fraction_mean,
                "ME_fraction_sd": fraction_sd,
                "CI95_low": fraction_mean - fraction_half,
                "CI95_high": fraction_mean + fraction_half,
                "replicate_min": float(np.min(data["fraction"])),
                "replicate_max": float(np.max(data["fraction"])),
                "ME_gate_fraction_mean": gate_mean,
                "ME_gate_fraction_sd": gate_sd,
                "strongest_parameter": PARAM_NAMES[strongest_index],
                "strongest_ST_mean": float(st_mean[strongest_index]),
                "strongest_ST_sd": float(st_sd[strongest_index]),
                "strongest_direction_mean": float(direction_mean[strongest_index]),
                "weakest_parameter": PARAM_NAMES[weakest_index],
                "weakest_ST_mean": float(st_mean[weakest_index]),
            }
        )

        for param_index, param_name in enumerate(PARAM_NAMES):
            overall_st[param_name].append(st_mean[param_index])
            sensitivity_rows.append(
                {
                    "model": model_name,
                    "parameter": param_name,
                    "S1_mean": s1_mean[param_index],
                    "S1_sd": s1_sd[param_index],
                    "ST_mean": st_mean[param_index],
                    "ST_sd": st_sd[param_index],
                    "interaction_ST_minus_S1": st_mean[param_index]
                    - s1_mean[param_index],
                    "direction_mean": direction_mean[param_index],
                    "direction_sd": direction_sd[param_index],
                    "standardized_logistic_coefficient_mean": logistic_mean[
                        param_index
                    ],
                }
            )

    model_summary_rows.sort(
        key=lambda row: row["ME_fraction_mean"],
        reverse=True,
    )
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
                "sd_ST_across_models": float(values.std(ddof=1)),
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

    reference_result = base.evaluate_sample(base.REFERENCE)
    metadata = {
        "seed": list(SEEDS),
        "n_scrambles": N_SCRAMBLES,
        "sobol_base_samples_per_scramble": N_BASE,
        "total_saltelli_evaluations_per_scramble": N_BASE
        * (len(PARAM_NAMES) + 2),
        "total_evaluations_all_scrambles": N_SCRAMBLES
        * N_BASE
        * (len(PARAM_NAMES) + 2),
        "t_critical_95_df3": float(student_t.ppf(0.975, df=N_SCRAMBLES - 1)),
        "t_end": base.T_END,
        "initial_upstream": base.INITIAL_UPSTREAM.tolist(),
        "parameter_names": list(PARAM_NAMES),
        "lower_bounds": base.LOWER.tolist(),
        "upper_bounds": base.UPPER.tolist(),
        "log_scaled_parameters": [
            PARAM_NAMES[index]
            for index in range(len(PARAM_NAMES))
            if base.LOG_SCALE[index]
        ],
        "reference_parameters": base.REFERENCE.tolist(),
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
    OUT_JSON.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    model_names = [row["model"] for row in model_summary_rows]
    fractions = np.array([row["ME_fraction_mean"] for row in model_summary_rows])
    ci_low = np.array([row["CI95_low"] for row in model_summary_rows])
    ci_high = np.array([row["CI95_high"] for row in model_summary_rows])
    color_a = "#B08A3E"
    color_b = "#2F6C9E"
    cmap_c = LinearSegmentedColormap.from_list(
        "Blues_truncated",
        plt.get_cmap("Blues")(np.linspace(0.05, 0.78, 256)),
    )
    cmap_d = LinearSegmentedColormap.from_list(
        "BlueOrange",
        ["#2166AC", "#F7F7F7", "#E69F00"],
    )

    st_matrix = np.zeros((len(MODELS), len(PARAM_NAMES)))
    st_sd_matrix = np.zeros_like(st_matrix)
    direction_matrix = np.zeros_like(st_matrix)
    for row in sensitivity_rows:
        model_index = MODEL_NAMES.index(row["model"])
        param_index = PARAM_NAMES.index(row["parameter"])
        st_matrix[model_index, param_index] = row["ST_mean"]
        st_sd_matrix[model_index, param_index] = row["ST_sd"]
        direction_matrix[model_index, param_index] = row["direction_mean"]

    def panel_heading(ax, letter, title):
        ax.text(
            -0.035,
            1.05,
            letter,
            transform=ax.transAxes,
            fontsize=30,
            fontweight="bold",
            ha="left",
            va="center",
            clip_on=False,
        )
        ax.text(
            0.008,
            1.05,
            title,
            transform=ax.transAxes,
            fontsize=17.0,
            ha="left",
            va="center",
            clip_on=False,
        )

    fig = plt.figure(figsize=(24.0, 12.5))
    grid = fig.add_gridspec(
        2,
        2,
        left=0.050,
        right=0.970,
        bottom=0.115,
        top=0.925,
        wspace=0.15,
        hspace=0.32,
    )

    ax_fraction = fig.add_subplot(grid[0, 0])
    y_positions = np.arange(len(model_names))
    ax_fraction.barh(
        y_positions,
        100.0 * fractions,
        color=color_a,
        height=0.8 * (2.0 / 3.0),
        alpha=1.0,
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
        fmt="o",
        markersize=4,
        color="#222222",
        ecolor="#333333",
        capsize=3,
        linewidth=1.0,
    )
    for model_name in model_names:
        row = next(item for item in model_summary_rows if item["model"] == model_name)
        y_value = model_names.index(model_name)
        ax_fraction.scatter(
            [100.0 * row["replicate_min"], 100.0 * row["replicate_max"]],
            [y_value, y_value],
            marker="|",
            color="#555555",
            zorder=5,
        )
    ax_fraction.set_yticks(y_positions, model_names)
    ax_fraction.invert_yaxis()
    ax_fraction.set_xlabel("M/E-feasible parameter fraction (%)", fontsize=19)
    ax_fraction.tick_params(axis="x", labelsize=19)
    ax_fraction.tick_params(axis="y", labelsize=16.5)
    ax_fraction.set_xlim(0.0, 100.0)
    panel_heading(
        ax_fraction,
        "A",
        "M/E-feasible fraction of parameter space",
    )
    ax_fraction.grid(axis="x", alpha=0.2)

    ax_rank = fig.add_subplot(grid[0, 1])
    rank_names = [row["parameter"] for row in ranking_rows]
    rank_values = [row["mean_ST_across_models"] for row in ranking_rows]
    rank_labels = [
        PARAM_LABELS[PARAM_NAMES.index(name)]
        for name in rank_names
    ]
    ax_rank.barh(
        np.arange(len(rank_names))[::-1],
        rank_values,
        color=color_b,
        alpha=1.0,
    )
    ax_rank.set_yticks(
        np.arange(len(rank_names))[::-1],
        rank_labels,
    )
    ax_rank.set_xlabel("Mean total-order Sobol index", fontsize=19)
    ax_rank.tick_params(axis="both", labelsize=19)
    panel_heading(
        ax_rank,
        "B",
        "Ranked mean Sobol total-order indices ($S_T$) for M/E feasibility",
    )
    ax_rank.grid(axis="x", alpha=0.2)

    ax_st = fig.add_subplot(grid[1, 0])
    st_image = ax_st.imshow(
        st_matrix,
        cmap=cmap_c,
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
    ax_st.set_yticks(np.arange(len(MODELS)), MODEL_NAMES)
    ax_st.tick_params(axis="x", labelsize=19.0)
    ax_st.tick_params(axis="y", labelsize=16.5)
    panel_heading(
        ax_st,
        "C",
        "Model-specific Sobol total-order indices ($S_T$) for M/E feasibility",
    )
    for row in range(st_matrix.shape[0]):
        for column in range(st_matrix.shape[1]):
            value = st_matrix[row, column]
            text_color = "white" if value > 0.55 * st_image.norm.vmax else "black"
            ax_st.text(
                column,
                row,
                f"{value:.2f}\n±{st_sd_matrix[row, column]:.2f}",
                ha="center",
                va="center",
                fontsize=7.5,
                color=text_color,
            )
    st_colorbar = fig.colorbar(st_image, ax=ax_st, fraction=0.035, pad=0.02)
    st_colorbar.set_label("Mean $S_T$", fontsize=12)
    st_colorbar.ax.tick_params(labelsize=10.5)

    ax_direction = fig.add_subplot(grid[1, 1])
    direction_image = ax_direction.imshow(
        direction_matrix,
        cmap=cmap_d,
        norm=TwoSlopeNorm(
            vmin=-1.0,
            vcenter=0.0,
            vmax=1.0,
        ),
        aspect="auto",
    )
    ax_direction.set_xticks(
        np.arange(len(PARAM_NAMES)),
        PARAM_LABELS,
        rotation=35,
        ha="right",
    )
    ax_direction.set_yticks(np.arange(len(MODELS)), MODEL_NAMES)
    ax_direction.tick_params(axis="x", labelsize=19.0)
    ax_direction.tick_params(axis="y", labelsize=16.5)
    for row in range(direction_matrix.shape[0]):
        for column in range(direction_matrix.shape[1]):
            value = direction_matrix[row, column]
            text_color = "white" if abs(value) > 0.55 else "black"
            ax_direction.text(
                column,
                row,
                f"{value:+.2f}",
                ha="center",
                va="center",
                fontsize=8,
                color=text_color,
            )
    panel_heading(
        ax_direction,
        "D",
        "Directional change in M/E feasibility from low to high parameter quartiles",
    )
    direction_colorbar = fig.colorbar(
        direction_image,
        ax=ax_direction,
        fraction=0.035,
        pad=0.02,
    )
    direction_colorbar.set_ticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    direction_colorbar.ax.tick_params(labelsize=10.5)
    direction_colorbar.set_label(
        r"$\Delta_j$"
        "\n"
        "(high quartile − low quartile)",
        fontsize=12,
    )

    fig.savefig(OUT_FIG_PDF, bbox_inches="tight")
    fig.savefig(OUT_FIG_PNG, dpi=180, bbox_inches="tight")
    plt.close(fig)

    print("Four-scramble model summary:")
    for row in model_summary_rows:
        print(
            f"  {row['model']}: "
            f"V_ME={100 * row['ME_fraction_mean']:.2f}% "
            f"(95% CI {100 * row['CI95_low']:.2f}--"
            f"{100 * row['CI95_high']:.2f}%), "
            f"replicates {100 * row['replicate_min']:.2f}--"
            f"{100 * row['replicate_max']:.2f}%, "
            f"strongest={row['strongest_parameter']} "
            f"(mean ST={row['strongest_ST_mean']:.4f}, "
            f"SD={row['strongest_ST_sd']:.4f})"
        )
    print("Four-scramble overall ranking:")
    for row in ranking_rows:
        print(
            f"  {row['parameter']}: mean ST="
            f"{row['mean_ST_across_models']:.4f}, "
            f"model SD={row['sd_ST_across_models']:.4f}"
        )
    print(f"Saved raw data: {OUT_RAW}")
    print(f"Saved replicate summary: {OUT_REPLICATES}")
    print(f"Saved model summary: {OUT_MODEL}")
    print(f"Saved sensitivity table: {OUT_SENS}")
    print(f"Saved ranking: {OUT_RANK}")
    print(f"Saved figure: {OUT_FIG_PDF}")


if __name__ == "__main__":
    main()
