"""Compare two sliding meshes on common physical output regions.

The transferred quantity is:
    normal force / undeformed reference area

A piecewise-linear reconstruction is integrated over each output region.
The transfer preserves the total normal force.

This is a spatial convergence diagnostic, not proof of convergence
of the highest local pressure.
"""

from pathlib import Path
import argparse

import numpy as np
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "phase_5"
OUTPUT_DIR = PROJECT_ROOT / "models" / "phase_5"


def load(path):
    with np.load(path, allow_pickle=False) as saved:
        return {key: saved[key] for key in saved.files}


def surface_triangles(xy):
    """Reconstruct the same structured bottom-surface triangulation."""

    xs = np.unique(xy[:, 0])
    ys = np.unique(xy[:, 1])

    if len(xs) * len(ys) != len(xy):
        raise ValueError("Expected a complete rectangular surface grid.")

    grid = np.full((len(xs), len(ys)), -1, dtype=int)

    for node, (x, y) in enumerate(xy):
        i = np.searchsorted(xs, x)
        j = np.searchsorted(ys, y)

        if grid[i, j] != -1:
            raise ValueError("Duplicated surface coordinates.")

        grid[i, j] = node

    triangles = []

    for i in range(len(xs) - 1):
        for j in range(len(ys) - 1):
            a = grid[i, j]
            b = grid[i + 1, j]
            c = grid[i + 1, j + 1]
            d = grid[i, j + 1]

            triangles.extend([(a, c, b), (a, d, c)])

    return np.asarray(triangles, dtype=int)


def triangle_area(points):
    a, b, c = points
    return 0.5 * abs(
        (b[0] - a[0]) * (c[1] - a[1])
        - (b[1] - a[1]) * (c[0] - a[0])
    )


def clip_polygon(polygon, axis, bound, keep_greater):
    """Clip a polygon against one rectangle boundary.

    Each vertex contains:
        x, y, and three interpolated triangle basis weights.
    """

    if len(polygon) == 0:
        return polygon

    def inside(vertex):
        if keep_greater:
            return vertex[axis] >= bound
        return vertex[axis] <= bound

    result = []
    previous = polygon[-1]
    previous_inside = inside(previous)

    for current in polygon:
        current_inside = inside(current)

        if current_inside != previous_inside:
            fraction = (
                (bound - previous[axis])
                / (current[axis] - previous[axis])
            )

            result.append(
                previous + fraction * (current - previous)
            )

        if current_inside:
            result.append(current)

        previous = current
        previous_inside = current_inside

    return np.asarray(result)


def build_transfer(run, x_edges, y_edges):
    """Build region-by-node integration weights, measured in m²."""

    xy = run["reference_positions_m"][run["surface_ids"], :2]
    triangles = surface_triangles(xy)

    nx = len(x_edges) - 1
    ny = len(y_edges) - 1

    weights = np.zeros((ny * nx, len(xy)))
    reconstructed_nodal_areas = np.zeros(len(xy))

    for nodes in triangles:
        points = xy[nodes]
        area = triangle_area(points)

        reconstructed_nodal_areas[nodes] += area / 3

        # Basis weights identify contributions of the three nodes.
        original_polygon = np.column_stack([points, np.eye(3)])

        for iy in range(ny):
            y0, y1 = y_edges[iy:iy + 2]

            if points[:, 1].max() < y0 or points[:, 1].min() > y1:
                continue

            for ix in range(nx):
                x0, x1 = x_edges[ix:ix + 2]

                if points[:, 0].max() < x0 or points[:, 0].min() > x1:
                    continue

                polygon = original_polygon.copy()

                for axis, bound, keep_greater in (
                    (0, x0, True),
                    (0, x1, False),
                    (1, y0, True),
                    (1, y1, False),
                ):
                    polygon = clip_polygon(
                        polygon, axis, bound, keep_greater
                    )

                    if len(polygon) < 3:
                        break

                if len(polygon) < 3:
                    continue

                # Integrate linear basis functions over the clipped
                # polygon by splitting it into a triangle fan.
                integral = np.zeros(3)

                for k in range(1, len(polygon) - 1):
                    triangle = polygon[[0, k, k + 1]]
                    piece_area = triangle_area(triangle[:, :2])

                    integral += (
                        piece_area * triangle[:, 2:].mean(axis=0)
                    )

                region = iy * nx + ix
                weights[region, nodes] += integral

    stored_areas = run["reference_patch_areas_m2"]

    np.testing.assert_allclose(
        reconstructed_nodal_areas,
        stored_areas,
        rtol=1e-8,
        atol=1e-14,
        err_msg="Reconstructed surface areas differ from saved areas.",
    )

    np.testing.assert_allclose(
        weights.sum(axis=0),
        stored_areas,
        rtol=1e-8,
        atol=1e-14,
        err_msg="Transfer does not preserve nodal force integrals.",
    )

    region_areas = (
        np.diff(y_edges)[:, None] * np.diff(x_edges)[None, :]
    ).ravel()

    np.testing.assert_allclose(
        weights.sum(axis=1),
        region_areas,
        rtol=1e-8,
        atol=1e-14,
        err_msg="Output regions are not completely covered.",
    )

    return weights, region_areas


def regional_pressure(run, weights, region_areas):
    normal_force = run["patch_force_xyz_n"][:, :, 2]

    nodal_traction = (
        normal_force / run["reference_patch_areas_m2"][None, :]
    )

    region_force = nodal_traction @ weights.T

    np.testing.assert_allclose(
        region_force.sum(axis=1),
        normal_force.sum(axis=1),
        rtol=1e-8,
        atol=1e-12,
        err_msg="Regional transfer changed total normal force.",
    )

    return region_force / region_areas[None, :]


def pooled_difference(coarse, fine, areas, selected):
    numerator = np.sum(
        areas[selected] * (fine[:, selected] - coarse[:, selected])**2
    )
    denominator = np.sum(
        areas[selected] * coarse[:, selected]**2
    )

    if denominator <= 0:
        return np.nan

    return 100 * np.sqrt(numerator / denominator)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bins",
        type=int,
        default=6,
        help="Output regions along each axis. Default: 6.",
    )
    args = parser.parse_args()

    if args.bins < 2:
        raise ValueError("Use at least two output regions per axis.")

    coarse = load(DATA_DIR / "sliding_mu_0p400_coarse.npz")
    fine = load(DATA_DIR / "sliding_mu_0p400.npz")

    for key in (
        "time_s",
        "depth_mm",
        "x_offset_mm",
        "mu",
        "normal_penalty_pa_per_m",
        "tangential_penalty_pa_per_m",
    ):
        np.testing.assert_allclose(
            coarse[key],
            fine[key],
            rtol=0,
            atol=1e-10,
            err_msg=f"The runs differ in {key}.",
        )

    coarse_xy = coarse["reference_positions_m"][
        coarse["surface_ids"], :2
    ]
    fine_xy = fine["reference_positions_m"][
        fine["surface_ids"], :2
    ]

    lower = coarse_xy.min(axis=0)
    upper = coarse_xy.max(axis=0)

    np.testing.assert_allclose(
        fine_xy.min(axis=0), lower, atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(
        fine_xy.max(axis=0), upper, atol=1e-12, rtol=0
    )

    x_edges = np.linspace(lower[0], upper[0], args.bins + 1)
    y_edges = np.linspace(lower[1], upper[1], args.bins + 1)

    coarse_weights, areas = build_transfer(
        coarse, x_edges, y_edges
    )
    fine_weights, fine_areas = build_transfer(
        fine, x_edges, y_edges
    )

    np.testing.assert_allclose(areas, fine_areas)

    coarse_map = regional_pressure(coarse, coarse_weights, areas)
    fine_map = regional_pressure(fine, fine_weights, areas)

    # Boundary regions are the outermost ring of output cells.
    boundary = np.zeros((args.bins, args.bins), dtype=bool)
    boundary[[0, -1], :] = True
    boundary[:, [0, -1]] = True
    boundary = boundary.ravel()

    selections = {
        "All regions": np.ones(len(areas), dtype=bool),
        "Interior": ~boundary,
        "Boundary": boundary,
    }

    width_mm = np.diff(x_edges)[0] * 1000
    height_mm = np.diff(y_edges)[0] * 1000

    print(f"Common output grid: {args.bins} × {args.bins}")
    print(f"Region dimensions: {width_mm:.3f} × {height_mm:.3f} mm")
    print("Total normal force preserved on both meshes.")

    print("\nPooled regional normal-traction differences")

    for name, selected in selections.items():
        if not selected.any():
            continue

        error = pooled_difference(
            coarse_map, fine_map, areas, selected
        )
        print(f"{name:14s}: {error:.3f}%")

    total_force = coarse["patch_force_xyz_n"][:, :, 2].sum(axis=1)
    frame = int(np.argmax(total_force))

    print(
        f"\nDisplayed frame: {frame}, "
        f"stage={coarse['stage'][frame]}, "
        f"time={coarse['time_s'][frame]:.3f} s"
    )

    coarse_display = coarse_map[frame].reshape(args.bins, args.bins) / 1000
    fine_display = fine_map[frame].reshape(args.bins, args.bins) / 1000
    difference = fine_display - coarse_display

    limit = max(coarse_display.max(), fine_display.max(), 1e-9)
    difference_limit = max(np.abs(difference).max(), 1e-9)

    fig, axes = plt.subplots(
        1, 3, figsize=(13, 4), layout="constrained"
    )

    for ax, values, title in zip(
        axes,
        [coarse_display, fine_display, difference],
        ["Coarse mesh", "Fine mesh", "Fine minus coarse"],
    ):
        is_difference = title == "Fine minus coarse"

        image = ax.pcolormesh(
            x_edges * 1000,
            y_edges * 1000,
            values,
            shading="flat",
            cmap="coolwarm" if is_difference else "viridis",
            vmin=-difference_limit if is_difference else 0,
            vmax=difference_limit if is_difference else limit,
        )

        ax.set(
            title=title,
            xlabel="Reference x (mm)",
            ylabel="Reference y (mm)",
        )
        ax.set_aspect("equal")

        fig.colorbar(
            image,
            ax=ax,
            label="Normal force / reference area (kPa)",
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        OUTPUT_DIR / f"regional_comparison_{args.bins}x{args.bins}.npz",
        time_s=coarse["time_s"],
        x_edges_m=x_edges,
        y_edges_m=y_edges,
        region_areas_m2=areas,
        coarse_normal_traction_pa=coarse_map,
        fine_normal_traction_pa=fine_map,
    )

    figure_path = (
        OUTPUT_DIR / f"regional_comparison_{args.bins}x{args.bins}.png"
    )
    fig.savefig(figure_path, dpi=160)

    print(f"\nSaved: {figure_path}")
    print(
        "These are differences between two mesh approximations, "
        "not errors against an exact physical solution."
    )

    plt.show()


if __name__ == "__main__":
    main()