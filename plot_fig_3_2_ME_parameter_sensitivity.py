"""Plot the four-scramble Fig. 3.2 from saved result tables."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "code" / "Data"
FIG_DIR = BASE_DIR / "figure"
MODEL_FILE = DATA_DIR / "HSC_3.2_ME_model_summary.tsv"
SENS_FILE = DATA_DIR / "HSC_3.2_ME_parameter_sensitivity.tsv"
RANK_FILE = DATA_DIR / "HSC_3.2_ME_parameter_ranking.tsv"
OUT_PDF = BASE_DIR / "HSC_Fig3.2_ME_parameter_sensitivity.pdf"
OUT_PNG = FIG_DIR / "HSC_Fig3.2_ME_parameter_sensitivity.png"

PARAM_ORDER = (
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
MODEL_ORDER = ("G2-only", "AND", "BOOST", "OR", "G1-only")
COLOR_A = "#B08A3E"
COLOR_B = "#2F6C9E"
CMAP_C = LinearSegmentedColormap.from_list(
    "Blues_truncated",
    plt.get_cmap("Blues")(np.linspace(0.05, 0.78, 256)),
)
CMAP_D = LinearSegmentedColormap.from_list(
    "BlueOrange",
    ["#2166AC", "#F7F7F7", "#E69F00"],
)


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


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    model_df = pd.read_csv(MODEL_FILE, sep="\t")
    sens_df = pd.read_csv(SENS_FILE, sep="\t")
    rank_df = pd.read_csv(RANK_FILE, sep="\t")

    model_df["model"] = pd.Categorical(
        model_df["model"],
        categories=MODEL_ORDER,
        ordered=True,
    )
    model_df = model_df.sort_values("model")
    model_names = model_df["model"].astype(str).tolist()
    fractions = 100.0 * model_df["ME_fraction_mean"].to_numpy()
    ci_low = 100.0 * model_df["CI95_low"].to_numpy()
    ci_high = 100.0 * model_df["CI95_high"].to_numpy()
    replicate_min = 100.0 * model_df["replicate_min"].to_numpy()
    replicate_max = 100.0 * model_df["replicate_max"].to_numpy()

    st_matrix = np.zeros((len(MODEL_ORDER), len(PARAM_ORDER)))
    st_sd_matrix = np.zeros_like(st_matrix)
    direction_matrix = np.zeros_like(st_matrix)
    for _, row in sens_df.iterrows():
        model_index = MODEL_ORDER.index(row["model"])
        param_index = PARAM_ORDER.index(row["parameter"])
        st_matrix[model_index, param_index] = row["ST_mean"]
        st_sd_matrix[model_index, param_index] = row["ST_sd"]
        direction_matrix[model_index, param_index] = row["direction_mean"]

    ranking = rank_df.set_index("parameter").loc[list(PARAM_ORDER)]
    ranking = ranking.sort_values("mean_ST_across_models", ascending=False)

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

    # A. Model-level M/E feasibility.
    ax_a = fig.add_subplot(grid[0, 0])
    y_positions = np.arange(len(model_names))
    ax_a.barh(
        y_positions,
        fractions,
        color=COLOR_A,
        height=0.8 * (2.0 / 3.0),
        alpha=1.0,
    )
    ax_a.errorbar(
        fractions,
        y_positions,
        xerr=np.vstack(
            (
                fractions - ci_low,
                ci_high - fractions,
            )
        ),
        fmt="o",
        markersize=4,
        color="#222222",
        ecolor="#333333",
        capsize=3,
        linewidth=1.0,
    )
    ax_a.scatter(
        np.column_stack((replicate_min, replicate_max)).ravel(),
        np.repeat(y_positions, 2),
        marker="|",
        s=55,
        color="#555555",
        zorder=5,
    )
    ax_a.set_yticks(y_positions, model_names)
    ax_a.invert_yaxis()
    ax_a.set_xlabel("M/E-feasible parameter fraction (%)", fontsize=19)
    ax_a.tick_params(axis="x", labelsize=19)
    ax_a.tick_params(axis="y", labelsize=16.5)
    ax_a.set_xlim(0.0, 100.0)
    ax_a.grid(axis="x", alpha=0.2)
    panel_heading(
        ax_a,
        "A",
        "M/E-feasible fraction of parameter space",
    )

    # B. Overall parameter ranking.
    ax_b = fig.add_subplot(grid[0, 1])
    rank_names = ranking.index.tolist()
    rank_values = ranking["mean_ST_across_models"].to_numpy()
    rank_labels = [PARAM_LABELS[PARAM_ORDER.index(name)] for name in rank_names]
    ax_b.barh(
        np.arange(len(rank_names))[::-1],
        rank_values,
        color=COLOR_B,
        alpha=1.0,
    )
    ax_b.set_yticks(
        np.arange(len(rank_names))[::-1],
        rank_labels,
    )
    ax_b.set_xlabel("Mean total-order Sobol index", fontsize=19)
    ax_b.tick_params(axis="both", labelsize=19)
    ax_b.grid(axis="x", alpha=0.2)
    panel_heading(
        ax_b,
        "B",
        "Ranked mean Sobol total-order indices ($S_T$) for M/E feasibility",
    )

    # C. Model-specific Sobol total-order sensitivity.
    ax_c = fig.add_subplot(grid[1, 0])
    st_image = ax_c.imshow(
        st_matrix,
        cmap=CMAP_C,
        vmin=0.0,
        vmax=max(float(st_matrix.max()), 0.05),
        aspect="auto",
    )
    ax_c.set_xticks(
        np.arange(len(PARAM_ORDER)),
        PARAM_LABELS,
        rotation=35,
        ha="right",
    )
    ax_c.set_yticks(np.arange(len(MODEL_ORDER)), MODEL_ORDER)
    ax_c.tick_params(axis="x", labelsize=19.0)
    ax_c.tick_params(axis="y", labelsize=16.5)
    for row in range(st_matrix.shape[0]):
        for column in range(st_matrix.shape[1]):
            value = st_matrix[row, column]
            text_color = "white" if value > 0.55 * st_image.norm.vmax else "black"
            ax_c.text(
                column,
                row,
                f"{value:.2f}\n±{st_sd_matrix[row, column]:.2f}",
                ha="center",
                va="center",
                fontsize=7.5,
                color=text_color,
            )
    st_colorbar = fig.colorbar(st_image, ax=ax_c, fraction=0.035, pad=0.02)
    st_colorbar.set_label("Mean $S_T$", fontsize=12)
    st_colorbar.ax.tick_params(labelsize=10.5)
    panel_heading(
        ax_c,
        "C",
        "Model-specific Sobol total-order indices ($S_T$) for M/E feasibility",
    )

    # D. Directional effect between low and high parameter quartiles.
    ax_d = fig.add_subplot(grid[1, 1])
    direction_image = ax_d.imshow(
        direction_matrix,
        cmap=CMAP_D,
        norm=TwoSlopeNorm(
            vmin=-1.0,
            vcenter=0.0,
            vmax=1.0,
        ),
        aspect="auto",
    )
    ax_d.set_xticks(
        np.arange(len(PARAM_ORDER)),
        PARAM_LABELS,
        rotation=35,
        ha="right",
    )
    ax_d.set_yticks(np.arange(len(MODEL_ORDER)), MODEL_ORDER)
    ax_d.tick_params(axis="x", labelsize=19.0)
    ax_d.tick_params(axis="y", labelsize=16.5)
    for row in range(direction_matrix.shape[0]):
        for column in range(direction_matrix.shape[1]):
            value = direction_matrix[row, column]
            text_color = "white" if abs(value) > 0.55 else "black"
            ax_d.text(
                column,
                row,
                f"{value:+.2f}",
                ha="center",
                va="center",
                fontsize=8,
                color=text_color,
            )
    direction_colorbar = fig.colorbar(
        direction_image,
        ax=ax_d,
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
    panel_heading(
        ax_d,
        "D",
        "Directional change in M/E feasibility from low to high parameter quartiles",
    )

    fig.savefig(OUT_PDF, bbox_inches="tight")
    fig.savefig(OUT_PNG, dpi=180, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved PDF: {OUT_PDF}")
    print(f"Saved PNG: {OUT_PNG}")


if __name__ == "__main__":
    main()
