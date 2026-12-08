"""Create the final three-panel layout for Figure 3.3."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "code" / "Data"
FIG_DIR = BASE_DIR / "figure"
METRICS = DATA_DIR / "HSC_3.3_three_metric_values_top3.tsv"
PERTURBATION = DATA_DIR / "HSC_3.3_strength_duration_summary_pilot20.tsv"
OUT_PDF = BASE_DIR / "HSC_Fig3.3_main.pdf"
OUT_PNG = FIG_DIR / "HSC_Fig3.3_main.png"

MODELS = ("G2-only", "BOOST", "AND")
MODEL_COLORS = {
    "G2-only": "#005B96",
    "BOOST": "#C87800",
    "AND": "#00755A",
}
SCENARIO_ORDER = (
    "G2_down",
    "G1_down",
    "P_up",
    "F_down",
    "G2_down_G1_down",
    "G2_down_P_up",
    "G1_down_P_up",
    "G2_down_G1_down_P_up",
    "G2_down_G1_down_P_up_F_down",
)
SCENARIO_LABELS = {
    "G2_down": "G2",
    "G1_down": "G1",
    "P_up": "P",
    "F_down": "F",
    "G2_down_G1_down": "G2+G1",
    "G2_down_P_up": "G2+P",
    "G1_down_P_up": "G1+P",
    "G2_down_G1_down_P_up": "G2+G1+P",
    "G2_down_G1_down_P_up_F_down": "G2+G1+P+F",
}


def style_axis(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=10)
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.6, alpha=0.55)
    ax.set_axisbelow(True)


def bootstrap_mean_ci(values, n_bootstrap=2000, seed=20261127):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    indices = rng.integers(
        0,
        len(values),
        size=(n_bootstrap, len(values)),
    )
    means = values[indices].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def add_panel_title(ax, letter, title):
    ax.text(
        -0.045,
        1.045,
        letter,
        transform=ax.transAxes,
        ha="left",
        va="center",
        fontsize=22,
        fontweight="bold",
        clip_on=False,
    )
    ax.text(
        0.040,
        1.045,
        title,
        transform=ax.transAxes,
        ha="left",
        va="center",
        fontsize=16,
        fontweight="normal",
        clip_on=False,
    )


def plot_threshold_panel(ax, fcrit):
    distributions = [
        fcrit[model_name].to_numpy(dtype=float) for model_name in MODELS
    ]
    positions = np.arange(len(MODELS))
    violin = ax.violinplot(
        distributions,
        positions=positions,
        widths=0.72,
        showextrema=False,
    )
    for body, model_name in zip(violin["bodies"], MODELS):
        body.set_facecolor(MODEL_COLORS[model_name])
        body.set_edgecolor("white")
        body.set_alpha(0.30)

    box = ax.boxplot(
        distributions,
        positions=positions,
        widths=0.18,
        patch_artist=True,
        showfliers=False,
    )
    for patch, model_name in zip(box["boxes"], MODELS):
        patch.set_facecolor("white")
        patch.set_edgecolor(MODEL_COLORS[model_name])
        patch.set_linewidth(1.5)
    for median in box["medians"]:
        median.set_color("#333333")
        median.set_linewidth(1.2)

    rng = np.random.default_rng(20261127)
    for position, model_name, values in zip(positions, MODELS, distributions):
        sample = rng.choice(values, size=min(220, len(values)), replace=False)
        jitter = rng.normal(0.0, 0.055, size=len(sample))
        ax.scatter(
            position + jitter,
            sample,
            s=13,
            color=MODEL_COLORS[model_name],
            alpha=0.20,
            linewidths=0,
            rasterized=True,
        )
        mean = float(np.mean(values))
        ci_low, ci_high = bootstrap_mean_ci(values)
        ax.errorbar(
            position,
            mean,
            yerr=[[mean - ci_low], [ci_high - mean]],
            fmt="D",
            markersize=8,
            color=MODEL_COLORS[model_name],
            markeredgecolor="white",
            markeredgewidth=0.7,
            capsize=3,
            linewidth=1.3,
            zorder=7,
        )

    ymax = max(float(np.quantile(values, 0.97)) for values in distributions)
    for position, model_name, values in zip(positions, MODELS, distributions):
        mean = float(np.mean(values))
        ax.text(
            position,
            mean + 0.012 * ymax,
            f"{mean:.4f}",
            ha="center",
            va="bottom",
            fontsize=10.0,
            color="#111111",
            fontweight="bold",
            bbox={
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.82,
                "pad": 1.0,
            },
            zorder=8,
        )

    ax.set_xticks(positions, MODELS)
    for tick in ax.get_xticklabels():
        tick.set_color("#111111")
    ax.set_ylabel(
        r"Commitment threshold, $F_{\mathrm{crit}}$",
        fontsize=14,
        fontweight="normal",
    )
    ax.tick_params(axis="x", labelsize=12.5)
    ax.tick_params(axis="y", labelsize=11)
    for tick in ax.get_xticklabels():
        tick.set_fontweight("normal")
    for tick in ax.get_yticklabels():
        tick.set_fontweight("normal")
    add_panel_title(
        ax,
        "A",
        "FLI1 commitment threshold",
    )
    style_axis(ax)


def plot_stability_panel(ax, lambda_m, delta_f):
    right = ax.twinx()
    positions = np.arange(len(MODELS))
    lambda_color = "#56B4E9"
    delta_color = "#E69F00"

    lambda_values = []
    delta_values = []
    lambda_ci = []
    delta_ci = []
    for model_name in MODELS:
        lambda_values.append(
            float(np.mean(lambda_m[model_name].to_numpy(dtype=float)))
        )
        delta_values.append(
            float(np.mean(delta_f[model_name].to_numpy(dtype=float)))
        )
        lambda_ci.append(
            bootstrap_mean_ci(lambda_m[model_name].to_numpy(dtype=float))
        )
        delta_ci.append(
            bootstrap_mean_ci(delta_f[model_name].to_numpy(dtype=float))
        )

    lambda_error = np.asarray(
        [
            [value - ci[0] for value, ci in zip(lambda_values, lambda_ci)],
            [ci[1] - value for value, ci in zip(lambda_values, lambda_ci)],
        ]
    )
    delta_error = np.asarray(
        [
            [value - ci[0] for value, ci in zip(delta_values, delta_ci)],
            [ci[1] - value for value, ci in zip(delta_values, delta_ci)],
        ]
    )

    ax.errorbar(
        positions,
        lambda_values,
        yerr=lambda_error,
        color=lambda_color,
        linestyle="-",
        marker="o",
        markersize=7,
        linewidth=3.2,
        capsize=3,
        label=r"$\lambda_M$",
    )
    right.errorbar(
        positions,
        delta_values,
        yerr=delta_error,
        color=delta_color,
        linestyle="--",
        marker="s",
        markersize=6,
        linewidth=1.8,
        capsize=3,
        label=r"$\Delta F_{\mathrm{crit}}$",
    )

    ax.set_xlim(-0.45, len(MODELS) - 0.55)
    ax.set_xticks(positions, MODELS)
    ax.set_ylim(-0.50, -0.42)
    right.set_ylim(0.90, 0.92)
    ax.set_ylabel(
        r"$\lambda_M$",
        fontsize=14,
        color=lambda_color,
        fontweight="normal",
    )
    right.set_ylabel(
        r"$\Delta F_{\mathrm{crit}}$",
        fontsize=14,
        color=delta_color,
        fontweight="normal",
    )
    ax.set_yticks([-0.50, -0.48, -0.46, -0.44, -0.42])
    right.set_yticks([0.90, 0.91, 0.92])
    ax.tick_params(
        axis="y",
        colors="#111111",
        labelsize=11,
        direction="in",
        length=5,
    )
    right.tick_params(
        axis="y",
        colors="#111111",
        labelsize=11,
        direction="in",
        length=5,
    )
    ax.tick_params(axis="x", labelsize=12.5)
    for tick in ax.get_xticklabels():
        tick.set_fontweight("normal")
        tick.set_color("#111111")
    for tick in ax.get_yticklabels():
        tick.set_fontweight("normal")
    for tick in right.get_yticklabels():
        tick.set_fontweight("normal")
    for name, spine in ax.spines.items():
        spine.set_visible(name in {"left", "bottom", "top"})
        spine.set_color("#444444")
    for name, spine in right.spines.items():
        spine.set_visible(name == "right")
        if name == "right":
            spine.set_color("#444444")
    ax.grid(axis="y", color="#E2E2E2", linewidth=0.6, alpha=0.65)
    ax.set_axisbelow(True)
    add_panel_title(
        ax,
        "B",
        "M-state stability and tolerance",
    )


def plot_perturbation_panel(ax, fig):
    perturb = pd.read_csv(PERTURBATION, sep="\t")
    selected = perturb[
        (perturb["time_fraction"].astype(str) == "0.2")
        & np.isclose(
            perturb["duration_fraction"].to_numpy(dtype=float),
            0.60,
        )
    ].copy()
    pivot = selected.pivot(
        index="model",
        columns="scenario",
        values="median_critical_delta",
    ).reindex(index=MODELS, columns=SCENARIO_ORDER)
    pivot = pivot.transpose().reindex(index=SCENARIO_ORDER, columns=MODELS)

    image = ax.imshow(
        pivot.to_numpy(dtype=float),
        cmap=LinearSegmentedColormap.from_list(
            "yellow_white_blue",
            [
                (0.00, "#FFF1A8"),
                (0.25, "#FFFFFF"),
                (0.50, "#CFE5F1"),
                (1.00, "#77A9C7"),
            ],
        ),
        vmin=0.0,
        vmax=2.0,
        aspect="auto",
    )
    ax.set_xticks(
        np.arange(len(MODELS)),
        MODELS,
        rotation=0,
        ha="center",
        fontsize=12.5,
        fontweight="normal",
    )
    ax.set_yticks(
        np.arange(len(SCENARIO_ORDER)),
        [SCENARIO_LABELS[name] for name in SCENARIO_ORDER],
        fontsize=12,
        fontweight="normal",
    )
    for row in range(pivot.shape[0]):
        for column in range(pivot.shape[1]):
            value = float(pivot.iloc[row, column])
            text_color = "#3F3F3F" if value <= 0.8 else "#F7F7F7"
            ax.text(
                column,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                color=text_color,
                fontsize=9.2,
                fontweight="normal",
            )
    ax.set_xticks(
        np.arange(-0.5, len(MODELS), 1.0),
        minor=True,
    )
    ax.set_yticks(
        np.arange(-0.5, len(SCENARIO_ORDER), 1.0),
        minor=True,
    )
    ax.grid(
        which="minor",
        color="#8A8A8A",
        linewidth=0.55,
        alpha=0.85,
    )
    ax.tick_params(which="minor", length=0)
    add_panel_title(
        ax,
        "C",
        "Pre-commitment perturbation tolerance",
    )
    colorbar = fig.colorbar(
        image,
        ax=ax,
        fraction=0.035,
        pad=0.008,
        aspect=16,
    )
    colorbar.set_label(r"Median $\delta_{\mathrm{crit}}$", fontsize=11.5)
    colorbar.ax.tick_params(labelsize=10)
    ax.tick_params(length=0)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    metrics = pd.read_csv(METRICS, sep="\t")
    primary = metrics[
        (metrics["valid"] == 1) & metrics["model"].isin(MODELS)
    ].copy()
    fcrit = primary.pivot(
        index=["scramble", "sample_id"],
        columns="model",
        values="Fcrit",
    ).dropna()
    lambda_m = primary.pivot(
        index=["scramble", "sample_id"],
        columns="model",
        values="lambda_M",
    ).dropna()
    delta_f = primary.pivot(
        index=["scramble", "sample_id"],
        columns="model",
        values="Delta_F_critical",
    ).dropna()

    fig = plt.figure(figsize=(21.0, 6.3))
    outer = fig.add_gridspec(
        1,
        5,
        width_ratios=(1.0, 0.12, 1.0, 0.38, 1.0),
        wspace=0.0,
    )
    fig.subplots_adjust(
        left=0.035,
        right=0.985,
        bottom=0.10,
        top=0.88,
    )
    ax_a = fig.add_subplot(outer[0, 0])
    ax_b = fig.add_subplot(outer[0, 2])
    ax_c = fig.add_subplot(outer[0, 4])

    plot_threshold_panel(ax_a, fcrit)
    plot_stability_panel(ax_b, lambda_m, delta_f)

    plot_perturbation_panel(ax_c, fig)
    fig.savefig(OUT_PDF, bbox_inches="tight")
    fig.savefig(OUT_PNG, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUT_PDF}")
    print(f"Saved {OUT_PNG}")


if __name__ == "__main__":
    main()
