"""Three-panel Figure 3.1 with discrete and continuous FLI1 models."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter
import numpy as np
from scipy.ndimage import gaussian_filter1d


BASE_DIR = Path(__file__).resolve().parents[1]
FIG_DIR = BASE_DIR / "figure"
OUT_PDF = BASE_DIR / "HSC_Fig3.1.pdf"
OUT_PNG = FIG_DIR / "HSC_Fig3.1_preview.png"

R_F = 1.0
A_OVER_MU_F = 2.5e-3
K_G2 = 0.30
K_G1 = 0.39
K_F = 0.09

# Okabe-Ito colours, chosen to remain distinguishable for common colour-vision
# deficiencies and to provide enough separation for semi-transparent overlays.
MODELS = (
    ("G2-only", 1.0, 0.0, 0.0, "#0072B2", "-"),
    ("G1-only", 0.0, 1.0, 0.0, "#E69F00", "-"),
    ("AND", 0.0, 0.0, 1.0, "#CC79A7", "-"),
    ("OR", 0.5, 0.5, 0.0, "#009E73", "-"),
    ("BOOST", 0.5, 0.0, 0.5, "#D55E00", "-"),
)


def hill(x, k):
    x = np.asarray(x, dtype=float)
    return x**2 / (k**2 + x**2)


def bistable_mask(g2_grid, g1_grid, beta, gamma, phi):
    g_value = (
        beta * hill(g2_grid, K_G2)
        + gamma * hill(g1_grid, K_G1)
        + phi * hill(g1_grid, K_G1) * hill(g2_grid, K_G2)
    )
    external_drive = A_OVER_MU_F * g_value

    a = 1.0
    b = -(R_F + external_drive)
    c = K_F**2
    d = -external_drive * K_F**2
    discriminant = (
        18.0 * a * b * c * d
        - 4.0 * b**3 * d
        + b**2 * c**2
        - 4.0 * a * c**3
        - 27.0 * a**2 * d**2
    )
    return discriminant > 1.0e-14


def bistable_fraction_for_weights(beta, gamma, phi, h_g2, h_g1):
    g_value = beta * h_g2 + gamma * h_g1 + phi * h_g1 * h_g2
    external_drive = A_OVER_MU_F * g_value

    a = 1.0
    b = -(R_F + external_drive)
    c = K_F**2
    d = -external_drive * K_F**2
    discriminant = (
        18.0 * a * b * c * d
        - 4.0 * b**3 * d
        + b**2 * c**2
        - 4.0 * a * c**3
        - 27.0 * a**2 * d**2
    )
    return float(np.mean(discriminant > 1.0e-14))


def explicit_stable_root_mask(g2_grid, g1_grid, beta, gamma, phi):
    """Return bistability from explicit cubic roots and local stability."""
    g_value = (
        beta * hill(g2_grid, K_G2)
        + gamma * hill(g1_grid, K_G1)
        + phi * hill(g1_grid, K_G1) * hill(g2_grid, K_G2)
    )
    external_drive = A_OVER_MU_F * g_value
    mask = np.zeros(g2_grid.shape, dtype=bool)

    for index in np.ndindex(g2_grid.shape):
        drive = float(external_drive[index])
        roots = np.roots(
            [
                1.0,
                -(R_F + drive),
                K_F**2,
                -drive * K_F**2,
            ]
        )
        nonnegative_roots = np.sort(
            np.real(
                roots[
                    (np.abs(np.imag(roots)) <= 1.0e-9)
                    & (np.real(roots) >= -1.0e-10)
                ]
            )
        )
        unique_roots = []
        for root in nonnegative_roots:
            root = max(float(root), 0.0)
            if not unique_roots or abs(root - unique_roots[-1]) > 1.0e-10:
                unique_roots.append(root)

        stable_count = 0
        for root in unique_roots:
            lambda_f = (
                -R_F
                + R_F
                * 2.0
                * K_F**2
                * root
                / (K_F**2 + root**2) ** 2
            )
            if lambda_f < 0.0:
                stable_count += 1
        mask[index] = stable_count == 2
    return mask


def validate_stability_masks(g2_grid, g1_grid):
    """Compare discriminant and explicit derivative-based bistability masks."""
    total_points = int(g2_grid.size)
    print(f"Stability validation grid: {total_points} points per model")
    mismatch_records = []
    total_mismatches = 0
    total_comparisons = 0
    for name, beta, gamma, phi, _color, _linestyle in MODELS:
        discriminant_mask = bistable_mask(
            g2_grid,
            g1_grid,
            beta,
            gamma,
            phi,
        )
        stable_mask = explicit_stable_root_mask(
            g2_grid,
            g1_grid,
            beta,
            gamma,
            phi,
        )
        mismatch = discriminant_mask != stable_mask
        mismatch_count = int(np.count_nonzero(mismatch))
        mismatch_fraction = mismatch_count / total_points
        total_mismatches += mismatch_count
        total_comparisons += total_points
        mismatch_records.append(
            {
                "model": name,
                "mismatch_count": mismatch_count,
                "mismatch_fraction": mismatch_fraction,
                "mismatch_mask": mismatch,
            }
        )
        print(
            f"{name}: {mismatch_count}/{total_points} mismatches "
            f"({100.0 * mismatch_fraction:.6f}%)"
        )
    print(
        f"All models: {total_mismatches}/{total_comparisons} mismatches "
        f"({100.0 * total_mismatches / total_comparisons:.6f}%)"
    )
    return mismatch_records


def plot_sided_boundary(
    ax,
    g1_grid,
    g2_grid,
    mask,
    beta,
    gamma,
    phi,
    color,
    offset=0.0105,
):
    """Plot solid lines on the bistable side and dashed lines outside."""
    contour = ax.contour(
        g1_grid,
        g2_grid,
        mask.astype(float),
        levels=[0.5],
        linewidths=0.0,
        alpha=0.0,
    )
    for segment in contour.allsegs[0]:
        if len(segment) < 4:
            continue
        points = np.asarray(segment, dtype=float)
        points[:, 0] = gaussian_filter1d(points[:, 0], sigma=1.2, mode="nearest")
        points[:, 1] = gaussian_filter1d(points[:, 1], sigma=1.2, mode="nearest")

        tangent = np.gradient(points, axis=0)
        norm = np.hypot(tangent[:, 0], tangent[:, 1])
        valid = norm > 0.0
        if not np.any(valid):
            continue
        normal = np.zeros_like(points)
        normal[valid, 0] = -tangent[valid, 1] / norm[valid]
        normal[valid, 1] = tangent[valid, 0] / norm[valid]

        plus = points + offset * normal
        minus = points - offset * normal
        plus_score = np.mean(
            bistable_mask(plus[:, 1], plus[:, 0], beta, gamma, phi)
        )
        minus_score = np.mean(
            bistable_mask(minus[:, 1], minus[:, 0], beta, gamma, phi)
        )
        solid, dashed = (plus, minus) if plus_score >= minus_score else (minus, plus)

        ax.plot(
            solid[:, 0],
            solid[:, 1],
            color=color,
            linewidth=2.0,
            linestyle="-",
            alpha=0.80,
            solid_capstyle="round",
            zorder=20,
        )
        ax.plot(
            dashed[:, 0],
            dashed[:, 1],
            color=color,
            linewidth=1.6,
            linestyle=(0, (4.0, 2.6)),
            alpha=0.80,
            dash_capstyle="round",
            zorder=19,
        )
    contour.remove()


def panel_title(fig, ax, letter, title, title_x_fraction=-0.005):
    """Place all panel headings on one shared figure-level baseline."""
    box = ax.get_position()
    title_y = 0.815
    fig.text(
        box.x0 - 0.080 * box.width,
        title_y,
        letter,
        ha="left",
        va="center",
        fontsize=22,
        fontweight="bold",
    )
    fig.text(
        box.x0 + title_x_fraction * box.width,
        title_y,
        title,
        ha="left",
        va="center",
        fontsize=13.0,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()

    FIG_DIR.mkdir(parents=True, exist_ok=True)

    map_n = 241
    g1_values = np.linspace(0.0, 1.5, map_n)
    g2_values = np.linspace(0.0, 1.5, map_n)
    g1_grid, g2_grid = np.meshgrid(g1_values, g2_values, indexing="xy")

    if args.validate_only:
        validate_stability_masks(g2_grid, g1_grid)
        return

    masks = np.asarray(
        [
            bistable_mask(g2_grid, g1_grid, beta, gamma, phi)
            for _, beta, gamma, phi, _, _ in MODELS
        ]
    )
    bistable_fraction = masks.mean(axis=(1, 2))

    disagreement = np.zeros((len(MODELS), len(MODELS)), dtype=float)
    for i in range(len(MODELS)):
        for j in range(i + 1, len(MODELS)):
            value = float(np.mean(masks[i] != masks[j]))
            disagreement[i, j] = value
            disagreement[j, i] = value

    # Explicit axes positions make the three plotting areas the same physical
    # size. Colorbars live in their own axes and therefore cannot shrink B or C.
    fig = plt.figure(figsize=(22.0, 7.8))
    ax_map = fig.add_axes([0.030, 0.180, 0.245, 0.610])
    ax_diff = fig.add_axes([0.300, 0.180, 0.245, 0.610])
    cax_diff = fig.add_axes([0.546, 0.230, 0.011, 0.510])
    ax_tri = fig.add_axes([0.575, 0.140, 0.270, 0.650])
    cax_tri = fig.add_axes([0.852, 0.200, 0.013, 0.530])

    # Panel A: paired solid/dashed contours show which side is bistable.
    ax_map.set_facecolor("white")
    fill_order = np.argsort(bistable_fraction)[::-1]
    for index in fill_order:
        color = MODELS[index][4]
        region = np.ma.masked_where(~masks[index], masks[index].astype(float))
        ax_map.pcolormesh(
            g1_grid,
            g2_grid,
            region,
            shading="auto",
            cmap=ListedColormap([color]),
            vmin=0.0,
            vmax=1.0,
            alpha=0.20,
            rasterized=True,
            zorder=2,
        )
    for index, (_, beta, gamma, phi, color, _) in enumerate(MODELS):
        plot_sided_boundary(
            ax_map,
            g1_grid,
            g2_grid,
            masks[index],
            beta,
            gamma,
            phi,
            color,
        )
    ax_map.set_xlabel(r"$G_1$", fontsize=14)
    ax_map.set_ylabel(r"$G_2$", fontsize=14)
    ax_map.tick_params(axis="both", labelsize=11.5)
    ax_map.set_xlim(0.0, 1.5)
    ax_map.set_ylim(0.0, 1.5)
    ax_map.set_aspect("equal", adjustable="box")
    panel_title(
        fig,
        ax_map,
        "A",
        "FLI1 bistability and M/E marker conditions",
    )
    ax_map.add_patch(
        Rectangle(
            (0.50, 0.0),
            1.0,
            0.25,
            fill=False,
            edgecolor="#666666",
            linewidth=1.5,
            linestyle="--",
            zorder=25,
        )
    )
    ax_map.text(
        1.46,
        0.28,
        "M/E",
        ha="right",
        va="bottom",
        fontsize=9.5,
        color="#555555",
        bbox={
            "facecolor": "white",
            "edgecolor": "none",
            "alpha": 0.86,
            "pad": 1.5,
        },
        zorder=26,
    )

    boundary_labels = (
        (
            f"G2-only\n{100.0 * bistable_fraction[0]:.1f}%",
            0.34,
            0.62,
            MODELS[0][4],
        ),
        (
            f"G1-only\n{100.0 * bistable_fraction[1]:.1f}%",
            0.812,
            1.30,
            MODELS[1][4],
        ),
        (
            f"OR\n{100.0 * bistable_fraction[3]:.1f}%",
            0.56,
            1.34,
            MODELS[3][4],
        ),
        (
            f"AND\n{100.0 * bistable_fraction[2]:.1f}%",
            1.066,
            1.02,
            MODELS[2][4],
        ),
        (
            f"BOOST\n{100.0 * bistable_fraction[4]:.1f}%",
            1.23,
            0.72,
            MODELS[4][4],
        ),
    )
    for label, x_coord, y_coord, color in boundary_labels:
        ax_map.text(
            x_coord,
            y_coord,
            label,
            ha="center",
            va="center",
            fontsize=9.2,
            fontweight="bold",
            color=color,
            bbox={
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.96,
                "pad": 0.45,
            },
            zorder=30,
        )

    # Panel B: pairwise disagreement.
    disagreement_percent = 100.0 * disagreement
    diff_image = ax_diff.imshow(
        disagreement_percent,
        cmap="YlGnBu",
        vmin=0.0,
        vmax=100.0,
    )
    model_labels = ["G2-only", "G1-only", "AND", "OR", "BOOST"]
    ax_diff.set_xticks(np.arange(len(MODELS)), model_labels, rotation=35)
    ax_diff.set_yticks(np.arange(len(MODELS)), model_labels)
    ax_diff.tick_params(axis="both", labelsize=11.5)
    panel_title(
        fig,
        ax_diff,
        "B",
        r"Pairwise differences in FLI1 bistability classification ($D_{ij}$)",
        title_x_fraction=-0.018,
    )
    for i in range(len(MODELS)):
        for j in range(len(MODELS)):
            text_color = "white" if disagreement_percent[i, j] > 62.0 else "black"
            ax_diff.text(
                j,
                i,
                f"{disagreement_percent[i, j]:.1f}",
                ha="center",
                va="center",
                fontsize=11,
                color=text_color,
            )
    diff_bar = fig.colorbar(diff_image, cax=cax_diff)
    diff_bar.set_label(r"$D_{ij}$ (%)", fontsize=12)
    diff_bar.ax.tick_params(labelsize=10)
    diff_bar.set_ticks([0, 20, 40, 60, 80, 100])
    diff_bar.ax.yaxis.set_major_formatter(
        FuncFormatter(lambda value, position: f"{value:.0f}")
    )

    # Panel C: continuous normalized mixture of the three activation terms.
    triangle_n = 121
    x_values = []
    y_values = []
    color_values = []
    h_g2 = hill(g2_grid, K_G2)
    h_g1 = hill(g1_grid, K_G1)

    for beta_index in range(triangle_n):
        beta = beta_index / (triangle_n - 1)
        for gamma_index in range(triangle_n - beta_index):
            gamma = gamma_index / (triangle_n - 1)
            phi = 1.0 - beta - gamma
            x_values.append(gamma + 0.5 * phi)
            y_values.append(np.sqrt(3.0) * 0.5 * phi)
            color_values.append(
                bistable_fraction_for_weights(beta, gamma, phi, h_g2, h_g1)
            )

    x_values = np.asarray(x_values)
    y_values = np.asarray(y_values)
    color_values = 100.0 * np.asarray(color_values)
    triangle_levels = np.linspace(0.0, 100.0, 41)
    triangle_plot = ax_tri.tricontourf(
        x_values,
        y_values,
        color_values,
        levels=triangle_levels,
        cmap="YlGnBu",
        vmin=0.0,
        vmax=100.0,
        rasterized=True,
        zorder=2,
    )
    ax_tri.tricontour(
        x_values,
        y_values,
        color_values,
        levels=[45.0, 55.0, 65.0, 75.0, 85.0],
        colors="#18313a",
        linewidths=0.55,
        alpha=0.55,
        zorder=4,
    )
    ax_tri.plot(
        [0.0, 1.0, 0.5, 0.0],
        [0.0, 0.0, np.sqrt(3.0) * 0.5, 0.0],
        color="#666666",
        lw=1.0,
        zorder=8,
    )
    ax_tri.text(
        0.020,
        0.955,
        "Contours: 45 / 55 / 65 / 75 / 85%",
        transform=ax_tri.transAxes,
        ha="left",
        va="top",
        fontsize=8.2,
        color="#18313a",
    )

    # Include all five named mechanisms, using the same colours as panel A.
    model_colors = {name: color for name, _, _, _, color, _ in MODELS}
    marker_points = (
        (0.0, 0.0, "G2-only", 0.015, -0.050, "left", "top"),
        (1.0, 0.0, "G1-only", -0.015, -0.050, "right", "top"),
        (
            0.5,
            np.sqrt(3.0) * 0.5,
            "AND",
            0.0,
            -0.035,
            "center",
            "top",
        ),
        (0.5, 0.0, "OR", 0.0, -0.055, "center", "top"),
    )
    for x_coord, y_coord, name, dx, dy, horizontal, vertical in marker_points:
        ax_tri.scatter(
            [x_coord],
            [y_coord],
            s=80,
            facecolor=model_colors[name],
            edgecolor="white",
            linewidth=1.6,
            zorder=12,
        )
        ax_tri.text(
            x_coord + dx,
            y_coord + dy,
            name,
            fontsize=11.5,
            ha=horizontal,
            va=vertical,
            color="#111111",
            zorder=13,
        )

    boost_x = 0.25
    boost_y = np.sqrt(3.0) * 0.25
    ax_tri.scatter(
        [boost_x],
        [boost_y],
        s=80,
        facecolor=model_colors["BOOST"],
        edgecolor="white",
        linewidth=1.6,
        zorder=12,
    )
    ax_tri.text(
        0.215,
        boost_y + 0.035,
        "BOOST",
        fontsize=9.5,
        ha="right",
        va="bottom",
        color="#111111",
        zorder=13,
    )

    ax_tri.set_aspect("equal")
    ax_tri.set_xticks([])
    ax_tri.set_yticks([])
    ax_tri.set_xlim(-0.025, 1.025)
    ax_tri.set_ylim(-0.070, 0.915)
    for spine in ax_tri.spines.values():
        spine.set_visible(False)
    panel_title(
        fig,
        ax_tri,
        "C",
        "Bistable area across continuous activation weights",
    )
    triangle_bar = fig.colorbar(triangle_plot, cax=cax_tri)
    triangle_bar.set_label("Bistable area (%)", fontsize=12)
    triangle_bar.ax.tick_params(labelsize=10)
    triangle_bar.set_ticks([0, 20, 40, 60, 80, 100])
    triangle_bar.ax.yaxis.set_major_formatter(
        FuncFormatter(lambda value, position: f"{value:.0f}")
    )

    fig.savefig(OUT_PDF, bbox_inches="tight")
    fig.savefig(OUT_PNG, dpi=190, bbox_inches="tight")
    plt.close(fig)

    print("Bistable fractions:", bistable_fraction)
    print(f"Saved PDF: {OUT_PDF}")
    print(f"Saved preview: {OUT_PNG}")


if __name__ == "__main__":
    main()
