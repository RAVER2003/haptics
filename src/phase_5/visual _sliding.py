"""View Phase 5 normal pressure, tangential forces, and friction history."""

from pathlib import Path
import argparse
import csv

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, RadioButtons


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "phase_5"
OUTPUT_DIR = PROJECT_ROOT / "models" / "phase_5"


def load_run(mu):
    suffix = f"mu_{mu:.3f}".replace(".", "p")
    npz_path = DATA_DIR / f"sliding_{suffix}.npz"
    csv_path = DATA_DIR / f"sliding_{suffix}.csv"

    if not npz_path.exists() or not csv_path.exists():
        raise FileNotFoundError(
            f"Missing results for mu={mu}. Run run_sliding_case.py first."
        )

    with np.load(npz_path, allow_pickle=False) as saved:
        data = {key: saved[key] for key in saved.files}

    with csv_path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    forces = data["patch_force_xyz_n"]
    total_force = forces.sum(axis=1)

    csv_force = np.array([
        [
            float(row["force_x_n"]),
            float(row["force_y_n"]),
            float(row["force_z_n"]),
        ]
        for row in rows
    ])

    if len(rows) != len(data["time_s"]):
        raise ValueError(f"CSV and NPZ frame counts differ for mu={mu}.")

    np.testing.assert_allclose(
        total_force,
        csv_force,
        rtol=1e-8,
        atol=1e-12,
        err_msg="CSV forces and summed patch forces disagree.",
    )

    np.testing.assert_allclose(
        data["time_s"],
        [float(row["time_s"]) for row in rows],
        atol=1e-10,
        rtol=0,
    )

    if not np.isfinite(forces).all():
        raise ValueError("Nonfinite force values found.")

    data["total_force_n"] = total_force
    data["mu_value"] = float(mu)

    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Save a figure without opening the interactive viewer.",
    )
    args = parser.parse_args()

    runs = {
        "mu = 0.4": load_run(0.4),
        "mu = 0.0": load_run(0.0),
    }

    reference = runs["mu = 0.4"]

    # A common slider requires matching motion schedules.
    for run in runs.values():
        for key in ("time_s", "depth_mm", "x_offset_mm"):
            np.testing.assert_allclose(
                run[key],
                reference[key],
                rtol=0,
                atol=1e-10,
                err_msg=f"The two runs have different {key}.",
            )

    surface_ids = reference["surface_ids"]
    surface_xy = (
        reference["reference_positions_m"][surface_ids, :2] * 1000
    )

    for run in runs.values():
        np.testing.assert_allclose(
            run["reference_positions_m"][run["surface_ids"], :2] * 1000,
            surface_xy,
        )

    # Shared limits across both runs and all frames.
    pressure_limit = max(
        run["normal_pressure_pa"].max()
        for run in runs.values()
    ) / 1000

    tangential_limit = max(
        np.linalg.norm(
            run["patch_force_xyz_n"][:, :, :2],
            axis=2,
        ).max()
        for run in runs.values()
    ) * 1000

    pressure_limit = max(pressure_limit, 1e-9)
    tangential_limit = max(tangential_limit, 1e-9)

    fig = plt.figure(figsize=(15, 9))
    grid = fig.add_gridspec(
        2, 3,
        left=0.06,
        right=0.95,
        bottom=0.17,
        top=0.88,
        hspace=0.38,
        wspace=0.38,
    )

    pressure_ax = fig.add_subplot(grid[0, 0])
    shear_ax = fig.add_subplot(grid[0, 1])
    slip_ax = fig.add_subplot(grid[0, 2])

    loop_ax = fig.add_subplot(grid[1, 0])
    time_ax = fig.add_subplot(grid[1, 1])
    info_ax = fig.add_subplot(grid[1, 2])
    info_ax.axis("off")

    title = fig.suptitle("", fontsize=15)

    map_axes = [pressure_ax, shear_ax, slip_ax]

    for ax in map_axes:
        ax.set_aspect("equal")
        ax.set_xlabel("Reference x (mm)")
        ax.set_ylabel("Reference y (mm)")
        ax.set_xlim(surface_xy[:, 0].min() - 0.6,
                    surface_xy[:, 0].max() + 0.6)
        ax.set_ylim(surface_xy[:, 1].min() - 0.6,
                    surface_xy[:, 1].max() + 0.6)

    zeros = np.zeros(len(surface_ids))

    pressure_plot = pressure_ax.scatter(
        surface_xy[:, 0],
        surface_xy[:, 1],
        c=zeros,
        marker="s",
        s=100,
        cmap="viridis",
        vmin=0,
        vmax=pressure_limit,
    )
    pressure_ax.set_title("Normal pressure")
    fig.colorbar(
        pressure_plot, ax=pressure_ax,
        label="Pressure (kPa)", shrink=0.85,
    )

    shear_plot = shear_ax.scatter(
        surface_xy[:, 0],
        surface_xy[:, 1],
        c=zeros,
        marker="s",
        s=100,
        cmap="magma",
        vmin=0,
        vmax=tangential_limit,
    )
    shear_ax.set_title("Tangential force magnitude")
    fig.colorbar(
        shear_plot, ax=shear_ax,
        label="Force per patch (mN)", shrink=0.85,
    )

    slip_plot = slip_ax.scatter(
        surface_xy[:, 0],
        surface_xy[:, 1],
        c=zeros,
        marker="s",
        s=100,
        cmap="coolwarm",
        vmin=0,
        vmax=1,
    )
    slip_ax.set_title("Solver slip flag")
    slip_bar = fig.colorbar(
        slip_plot, ax=slip_ax,
        ticks=[0, 1], shrink=0.85,
    )
    slip_bar.ax.set_yticklabels(["Not flagged", "Flagged"])

    markers = {}

    for label, run in runs.items():
        force_mn = run["total_force_n"] * 1000

        line, = loop_ax.plot(
            run["x_offset_mm"],
            force_mn[:, 0],
            label=label,
        )
        marker, = loop_ax.plot(
            [], [], "o",
            color=line.get_color(),
            markersize=7,
        )
        markers[label] = marker

        time_ax.plot(
            run["time_s"],
            force_mn[:, 0],
            label=f"Fx, {label}",
        )
        time_ax.plot(
            run["time_s"],
            force_mn[:, 2],
            "--",
            label=f"Fz, {label}",
        )

    loop_ax.set(
        title="Force–displacement history",
        xlabel="Plate x displacement (mm)",
        ylabel="Force on pad, Fx (mN)",
    )
    loop_ax.axhline(0, color="gray", linewidth=0.7)
    loop_ax.grid(alpha=0.25)
    loop_ax.legend(fontsize=9)

    time_ax.set(
        title="Forces over the motion schedule",
        xlabel="Command time (s)",
        ylabel="Force on pad (mN)",
    )
    time_ax.grid(alpha=0.25)
    time_ax.legend(fontsize=8)

    time_cursor = time_ax.axvline(
        0, color="black", linestyle=":", linewidth=1,
    )

    info_text = info_ax.text(
        0, 1, "",
        transform=info_ax.transAxes,
        va="top",
        fontsize=11,
    )

    # Start at the largest absolute tangential force in the friction run.
    first_frame = int(np.argmax(
        np.abs(reference["total_force_n"][:, 0])
    ))

    slider_ax = fig.add_axes([0.12, 0.075, 0.59, 0.025])
    slider = Slider(
        slider_ax,
        "Frame",
        0,
        len(reference["time_s"]) - 1,
        valinit=first_frame,
        valstep=1,
    )

    radio_ax = fig.add_axes([0.78, 0.045, 0.15, 0.075])
    radio = RadioButtons(
        radio_ax,
        list(runs),
        active=0,
    )

    selected = {"label": "mu = 0.4"}

    def update(_=None):
        frame = int(slider.val)
        label = selected["label"]
        run = runs[label]

        force = run["patch_force_xyz_n"][frame]
        total_mn = run["total_force_n"][frame] * 1000

        pressure_plot.set_array(
            run["normal_pressure_pa"][frame] / 1000
        )
        shear_plot.set_array(
            np.linalg.norm(force[:, :2], axis=1) * 1000
        )
        slip_plot.set_array(
            run["slipping"][frame].astype(float)
        )

        for run_label, other in runs.items():
            markers[run_label].set_data(
                [other["x_offset_mm"][frame]],
                [other["total_force_n"][frame, 0] * 1000],
            )

        time = run["time_s"][frame]
        time_cursor.set_xdata([time, time])

        contact_count = int(np.count_nonzero(force[:, 2] > 0))
        slip_count = int(run["slipping"][frame].sum())

        title.set_text(
            f"Phase 5 — {label} — {run['stage'][frame]} "
            f"— command time {time:.2f} s"
        )

        info_text.set_text(
            f"Frame: {frame}\n"
            f"Pressing depth: {run['depth_mm'][frame]:.3f} mm\n"
            f"Plate x: {run['x_offset_mm'][frame]:.3f} mm\n\n"
            f"Fx: {total_mn[0]:.3f} mN\n"
            f"Fy: {total_mn[1]:.3f} mN\n"
            f"Fz: {total_mn[2]:.3f} mN\n"
            f"μ × Fz: {run['mu_value'] * total_mn[2]:.3f} mN\n\n"
            f"Contact patches: {contact_count}\n"
            f"Slip flags: {slip_count}\n\n"
            "Maps use reference patch positions.\n"
            "Force signs refer to force on the pad.\n"
            "Slip flags do not show slip magnitude."
        )

        fig.canvas.draw_idle()

    def select_run(label):
        selected["label"] = label
        update()

    slider.on_changed(update)
    radio.on_clicked(select_run)

    update()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output = OUTPUT_DIR / "sliding_overview.png"

    fig.savefig(output, dpi=160)
    print(f"Saved: {output}")
    print("Use the slider to move through the motion.")
    print("Use the radio buttons to switch the displayed maps.")

    if args.no_show:
        plt.close(fig)
    else:
        plt.show()


if __name__ == "__main__":
    main()