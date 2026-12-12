"""Compare forces and sliding dissipation between two Phase 5 meshes."""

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

    # The motion and contact parameters must be identical.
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

    if len(fine["reference_positions_m"]) <= len(
        coarse["reference_positions_m"]
    ):
        raise ValueError("The second run must use a finer mesh.")

    # Confirm that refinement did not change pad dimensions.
    for operation in (np.min, np.max):
        np.testing.assert_allclose(
            operation(coarse["reference_positions_m"], axis=0),
            operation(fine["reference_positions_m"], axis=0),
            rtol=0,
            atol=1e-12,
            err_msg="Pad dimensions changed.",
        )

    coarse_force = coarse["patch_force_xyz_n"].sum(axis=1)
    fine_force = fine["patch_force_xyz_n"].sum(axis=1)

    print("Meshes")

    for name, run in (("Coarse", coarse), ("Fine", fine)):
        print(
            f"{name}: "
            f"{len(run['reference_positions_m'])} vertices, "
            f"{len(run['tetrahedra'])} tetrahedra, "
            f"{len(run['surface_ids'])} surface patches"
        )

    print("\nForce differences")

    for axis, name in ((0, "Fx"), (2, "Fz")):
        difference = fine_force[:, axis] - coarse_force[:, axis]
        peak = np.max(np.abs(coarse_force[:, axis]))

        rmse_mn = np.sqrt(np.mean(difference**2)) * 1000
        maximum_mn = np.max(np.abs(difference)) * 1000

        relative_peak = (
            100 * np.max(np.abs(difference)) / peak
            if peak > 1e-12
            else np.nan
        )

        print(
            f"{name}: RMSE = {rmse_mn:.6f} mN; "
            f"max difference = {maximum_mn:.6f} mN; "
            f"max difference / coarse peak = {relative_peak:.3f}%"
        )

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

    print("\nPeak normal pressure")

    for name, run in (("Coarse", coarse), ("Fine", fine)):
        print(
            f"{name}: "
            f"{run['normal_pressure_pa'].max() / 1000:.6f} kPa"
        )

    print(
        "\nPeak pressure is a diagnostic, not a full map comparison. "
        "The meshes have different patch locations."
    )

    fig, axes = plt.subplots(
        1, 3,
        figsize=(14, 4),
        layout="constrained",
    )

    for label, run, force, style in (
        ("Coarse mesh", coarse, coarse_force, "-"),
        ("Fine mesh", fine, fine_force, "--"),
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
        ax.legend()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output = OUTPUT_DIR / "sliding_mesh_comparison.png"
    fig.savefig(output, dpi=160)

    print(f"\nSaved: {output}")
    plt.show()


if __name__ == "__main__":
    main()