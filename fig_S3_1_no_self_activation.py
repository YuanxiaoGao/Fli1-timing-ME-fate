"""Supplementary Figure S3.1: no FLI1 self-activation."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np


BASE_DIR = Path(__file__).resolve().parents[1]
FIG_DIR = BASE_DIR / "figure"
OUT_PDF = BASE_DIR / "HSC_FigS3.1.pdf"
OUT_PNG = FIG_DIR / "HSC_FigS3.1.png"

A_OVER_MU_F = 2.5e-3
K_G2 = 0.30
K_G1 = 0.39
HILL_N = 2.0

MODELS = (
    ("G2-only", 1.0, 0.0, 0.0, "#0072B2"),
    ("G1-only", 0.0, 1.0, 0.0, "#E69F00"),
    ("AND", 0.0, 0.0, 1.0, "#CC79A7"),
    ("OR", 0.5, 0.5, 0.0, "#009E73"),
    ("BOOST", 0.5, 0.0, 0.5, "#D55E00"),
)


def hill(x, k):
    x = np.asarray(x, dtype=float)
    return x**HILL_N / (k**HILL_N + x**HILL_N)


def steady_f(g2_grid, g1_grid, beta, gamma, phi):
    external_shape = (
        beta * hill(g2_grid, K_G2)
        + gamma * hill(g1_grid, K_G1)
        + phi * hill(g1_grid, K_G1) * hill(g2_grid, K_G2)
    )
    return A_OVER_MU_F * external_shape


def panel_label(ax, label):
    ax.text(
        -0.09,
        1.01,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=14,
        fontweight="bold",
        clip_on=False,
    )


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    grid_n = 181
    g1_values = np.linspace(0.0, 1.5, grid_n)
    g2_values = np.linspace(0.0, 1.5, grid_n)
    g1_grid, g2_grid = np.meshgrid(g1_values, g2_values, indexing="xy")

    fields = np.asarray(
        [
            steady_f(g2_grid, g1_grid, beta, gamma, phi)
            for _, beta, gamma, phi, _ in MODELS
        ]
    )
    maxima = fields.max(axis=(1, 2))

    fig = plt.figure(figsize=(16.0, 9.2))
    axes = (
        fig.add_axes([0.040, 0.575, 0.180, 0.325]),
        fig.add_axes([0.280, 0.575, 0.180, 0.325]),
        fig.add_axes([0.520, 0.575, 0.180, 0.325]),
        fig.add_axes([0.040, 0.105, 0.180, 0.325]),
        fig.add_axes([0.280, 0.105, 0.180, 0.325]),
    )
    summary_ax = fig.add_axes([0.530, 0.105, 0.170, 0.325])
    cax = fig.add_axes([0.483, 0.105, 0.008, 0.325])

    mappable = None
    for index, (ax, model) in enumerate(zip(axes, MODELS)):
        name, _, _, _, color = model
        mappable = ax.pcolormesh(
            g1_grid,
            g2_grid,
            fields[index],
            shading="auto",
            cmap="YlGnBu",
            vmin=0.0,
            vmax=A_OVER_MU_F,
            rasterized=True,
        )
        ax.set_xlim(0.0, 1.5)
        ax.set_ylim(0.0, 1.5)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(r"$G_1$", fontsize=10)
        ax.set_ylabel(r"$G_2$", fontsize=10)
        ax.set_title(name, fontsize=11, color=color, fontweight="bold")
        panel_label(ax, chr(ord("A") + index))
        ax.text(
            0.97,
            0.04,
            rf"$F^*_{{\max}}={maxima[index]:.5f}$",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=8.5,
            bbox={
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.82,
                "pad": 1.5,
            },
        )

    colorbar = fig.colorbar(mappable, cax=cax, orientation="vertical")
    colorbar.set_ticks([0.0, 0.001, 0.002])
    colorbar.ax.yaxis.set_ticks_position("left")
    colorbar.ax.yaxis.set_major_formatter(
        FuncFormatter(lambda value, position: f"{value:.4g}")
    )
    colorbar.ax.tick_params(labelsize=6, length=2, pad=1)
    colorbar.ax.set_title(r"$F^*$", fontsize=8, pad=3)

    y_positions = np.arange(len(MODELS))[::-1]
    for position, ((name, _, _, _, color), maximum) in zip(
        y_positions,
        zip(MODELS, maxima),
    ):
        summary_ax.hlines(
            position,
            1.0e-4,
            maximum,
            color=color,
            linewidth=1.5,
            alpha=0.75,
        )
        summary_ax.scatter(
            [maximum],
            [position],
            s=58,
            color=color,
            edgecolor="white",
            linewidth=1.0,
            zorder=4,
        )

    summary_ax.vlines(
        [0.25, 0.75],
        ymin=-0.45,
        ymax=2.55,
        colors=["#B2182B", "#2166AC"],
        linestyles=["--", ":"],
        linewidth=1.2,
    )
    summary_ax.text(
        0.25,
        2.66,
        r"low cutoff $0.25$",
        ha="center",
        va="bottom",
        fontsize=6.0,
        color="#B2182B",
        rotation=90,
        clip_on=True,
    )
    summary_ax.text(
        0.75,
        2.66,
        r"high cutoff $0.75$",
        ha="center",
        va="bottom",
        fontsize=6.0,
        color="#2166AC",
        rotation=90,
        clip_on=True,
    )
    summary_ax.set_xscale("log")
    summary_ax.set_xlim(1.0e-4, 1.0)
    summary_ax.set_ylim(-0.6, 4.75)
    summary_ax.set_yticks(
        y_positions,
        ["G2", "G1", "AND", "OR", "BOOST"],
    )
    summary_ax.tick_params(axis="both", labelsize=7.2)
    summary_ax.set_xlabel(r"Maximum steady-state FLI1, $F^*_{\max}$", fontsize=8)
    summary_ax.grid(axis="x", color="#DDDDDD", linewidth=0.5, alpha=0.65)
    summary_ax.set_axisbelow(True)
    for spine in ("top", "right"):
        summary_ax.spines[spine].set_visible(False)
    panel_label(summary_ax, "F")
    summary_ax.text(
        0.025,
        0.97,
        r"$F^*=(A/\mu_F)g_i$"
        "\n"
        + rf"$F^*_{{\max}}<{A_OVER_MU_F:.4f}<0.25$",
        transform=summary_ax.transAxes,
        ha="left",
        va="top",
        fontsize=6.8,
    )

    fig.savefig(OUT_PDF, bbox_inches="tight")
    fig.savefig(OUT_PNG, dpi=190, bbox_inches="tight")
    plt.close(fig)

    print("Maximum F*:", maxima)
    print(f"Saved PDF: {OUT_PDF}")
    print(f"Saved PNG: {OUT_PNG}")


if __name__ == "__main__":
    main()
