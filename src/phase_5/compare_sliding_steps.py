"""Compare coarse and fine motion increments for quasistatic friction."""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "phase_5"
OUTPUT_DIR = PROJECT_ROOT / "models" / "phase_5"


def load(path):
    with np.load(path, allow_pickle=False) as saved:
        return {key: saved[key] for key in saved.files}


def main():
    coarse = load(DATA_DIR / "sliding_mu_0p400_coarse.npz")
    fine = load(DATA_DIR / "sliding_mu_0p400.npz")

    # Ensure we changed the motion resolution, not the physical setup.
    for key in (
        "reference_positions_m",
        "tetrahedra",
        "surface_ids",
        "fixed_ids",
        "reference_patch_areas_m2",
        "mu",
        "normal_penalty_pa_per_m",
        "tangential_penalty_pa_per_m",
    ):
        np.testing.assert_allclose(
            coarse[key],
            fine[key],
            rtol=0,
            atol=1e-12,
            err_msg=f"The runs differ in {key}.",
        )

    coarse_time = coarse["time_s"]
    fine_time = fine["time_s"]

    if (
        np.any(np.diff(coarse_time) <= 0)
        or np.any(np.diff(fine_time) <= 0)
    ):
        raise ValueError("Times must increase.")

    if len(fine_time) <= len(coarse_time):
        raise ValueError("The fine run must contain more samples.")

    np.testing.assert_allclose(
        coarse_time[[0, -1]],
        fine_time[[0, -1]],
        rtol=0,
        atol=1e-9,
    )

    # Match each coarse sample to the same command time in the fine run.
    matched = np.abs(
        fine_time[:, None] - coarse_time[None, :]
    ).argmin(axis=0)

    np.testing.assert_allclose(
        fine_time[matched],
        coarse_time,
        rtol=0,
        atol=1e-9,
        err_msg="The fine run does not contain matching command times.",
    )

    for key in ("depth_mm", "x_offset_mm"):
        np.testing.assert_allclose(
            coarse[key],
            fine[key][matched],
            rtol=0,
            atol=1e-9,
            err_msg=f"Motion paths differ: {key}.",
        )

    coarse_force = coarse["patch_force_xyz_n"].sum(axis=1)
    fine_force_all = fine["patch_force_xyz_n"].sum(axis=1)
    fine_force = fine_force_all[matched]

    print(
        f"Coarse: {len(coarse_time)} samples, "
        f"interval {np.median(np.diff(coarse_time)):.4f} s"
    )
    print(
        f"Fine:   {len(fine_time)} samples, "
        f"interval {np.median(np.diff(fine_time)):.4f} s"
    )

    print("\nForce differences at matching command times")

    for axis, name in ((0, "Fx"), (2, "Fz")):
        difference = fine_force[:, axis] - coarse_force[:, axis]
        peak_reference = np.max(np.abs(coarse_force[:, axis]))

        rmse_mn = np.sqrt(np.mean(difference**2)) * 1000
        maximum_mn = np.max(np.abs(difference)) * 1000

        relative_peak = (
            100 * np.max(np.abs(difference)) / peak_reference
            if peak_reference > 1e-12
            else np.nan
        )

        print(
            f"{name}: RMSE = {rmse_mn:.6f} mN; "
            f"max difference = {maximum_mn:.6f} mN; "
            f"max difference / coarse peak = {relative_peak:.3f}%"
        )

    # Compare the entire normal-pressure map, not just total force.
    areas = coarse["reference_patch_areas_m2"]
    coarse_pressure = coarse["normal_pressure_pa"]
    fine_pressure = fine["normal_pressure_pa"][matched]

    numerator = np.sum(
        areas * (fine_pressure - coarse_pressure)**2
    )
    denominator = np.sum(areas * coarse_pressure**2)

    pooled_pressure_difference = (
        100 * np.sqrt(numerator / denominator)
        if denominator > 0
        else np.nan
    )

    print(
        "\nPooled normal-pressure difference:",
        f"{pooled_pressure_difference:.3f}%",
    )

    # Sum ALL increments in each run, not only matched samples.
    coarse_energy = coarse["sliding_dissipation_j"].sum()
    fine_energy = fine["sliding_dissipation_j"].sum()

    print("\nTotal sliding dissipation")
    print(f"Coarse: {coarse_energy * 1e6:.6f} microjoules")
    print(f"Fine:   {fine_energy * 1e6:.6f} microjoules")

    if coarse_energy > 1e-15:
        print(
            "Relative difference:",
            f"{100 * abs(fine_energy - coarse_energy) / coarse_energy:.3f}%",
        )

    print("\nLargest accumulated patch slip during each hold")

    for stage in ("hold", "hold_right", "hold_returned"):
        values = []

        for run in (coarse, fine):
            selected = run["stage"] == stage

            if not selected.any():
                raise ValueError(f"Missing stage: {stage}")

            slip_magnitude = np.linalg.norm(
                run["slip_increment_xy_m"][selected],
                axis=2,
            )

            values.append(
                slip_magnitude.sum(axis=0).max() * 1e6
            )

        print(
            f"{stage:14s}: "
            f"coarse = {values[0]:.8f} um; "
            f"fine = {values[1]:.8f} um"
        )

    fig, axes = plt.subplots(
        1, 3,
        figsize=(14, 4),
        layout="constrained",
    )

    for run, force, label, style in (
        (coarse, coarse_force, "0.010 s commands", "-"),
        (fine, fine_force_all, "0.005 s commands", "--"),
    ):
        axes[0].plot(
            run["x_offset_mm"],
            force[:, 0] * 1000,
            style,
            label=label,
        )
        axes[1].plot(
            run["time_s"],
            force[:, 0] * 1000,
            style,
            label=label,
        )
        axes[2].plot(
            run["time_s"],
            force[:, 2] * 1000,
            style,
            label=label,
        )

    axes[0].set(
        title="Force–displacement loop",
        xlabel="Plate x displacement (mm)",
        ylabel="Fx (mN)",
    )
    axes[1].set(
        title="Tangential force",
        xlabel="Command time (s)",
        ylabel="Fx (mN)",
    )
    axes[2].set(
        title="Normal force",
        xlabel="Command time (s)",
        ylabel="Fz (mN)",
    )

    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output = OUTPUT_DIR / "sliding_step_comparison.png"
    fig.savefig(output, dpi=160)

    print(f"\nSaved: {output}")
    print(
        "This measures sensitivity to motion increments. "
        "It does not establish mesh convergence."
    )

    plt.show()


if __name__ == "__main__":
    main()