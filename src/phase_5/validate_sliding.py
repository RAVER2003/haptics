"""Check a saved Phase 5 friction run.

These checks do not establish mesh or motion-step convergence.
"""

from pathlib import Path
import argparse
import csv

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "phase_5"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mu", type=float, default=0.4)
    args = parser.parse_args()

    suffix = f"mu_{args.mu:.3f}".replace(".", "p")

    with np.load(
        DATA_DIR / f"sliding_{suffix}.npz",
        allow_pickle=False,
    ) as saved:
        data = {key: saved[key] for key in saved.files}

    with (
        DATA_DIR / f"sliding_{suffix}.csv"
    ).open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    required = (
        "slip_increment_xy_m",
        "elastic_tangential_displacement_xy_m",
        "sliding_dissipation_j",
    )

    for key in required:
        if key not in data:
            raise ValueError(
                f"Missing {key}. Rerun the updated sliding simulation."
            )

    force = data["patch_force_xyz_n"]
    displacement = data["displacement_m"]
    slip = data["slip_increment_xy_m"]
    dissipation = data["sliding_dissipation_j"]
    mu = float(data["mu"])

    if not np.isclose(mu, args.mu):
        raise ValueError("Stored friction coefficient differs.")

    for key in (
        "patch_force_xyz_n",
        "displacement_m",
        "normal_pressure_pa",
        *required,
    ):
        if not np.isfinite(data[key]).all():
            raise ValueError(f"Nonfinite values in {key}.")

    if len(rows) != len(force):
        raise ValueError("CSV and NPZ frame counts differ.")

    # 1. Stored total forces must equal summed patch forces.
    total_force = force.sum(axis=1)

    csv_force = np.array([
        [
            float(row["force_x_n"]),
            float(row["force_y_n"]),
            float(row["force_z_n"]),
        ]
        for row in rows
    ])

    np.testing.assert_allclose(
        total_force,
        csv_force,
        rtol=1e-8,
        atol=1e-12,
    )

    # 2. No tensile normal contact in this nonadhesive model.
    normal = force[:, :, 2]
    tangential = np.linalg.norm(force[:, :, :2], axis=2)

    if normal.min() < -1e-12:
        raise ValueError("Tensile normal force found.")

    if data["normal_pressure_pa"].min() < -1e-12:
        raise ValueError("Negative normal pressure found.")

    # 3. Every patch must obey the Coulomb bound.
    violation = tangential - mu * normal

    if violation.max() > 1e-10:
        raise ValueError(
            f"Coulomb-bound violation: {violation.max():.3e} N"
        )

    # 4. Fixed backing must remain fixed.
    backing_motion = np.linalg.norm(
        displacement[:, data["fixed_ids"], :],
        axis=2,
    ).max()

    if backing_motion > 1e-12:
        raise ValueError("Fixed backing moved.")

    # 5. Sliding dissipation must be nonnegative.
    if dissipation.min() < -1e-12:
        raise ValueError("Negative sliding dissipation found.")

    calculated_dissipation = -np.sum(
        force[:, :, :2] * slip,
        axis=2,
    )

    np.testing.assert_allclose(
        dissipation,
        calculated_dissipation,
        rtol=1e-8,
        atol=1e-12,
    )

    # 6. Check the mechanical-audit values saved by the solver.
    residual = np.array([
        float(row["free_residual_n"]) for row in rows
    ])
    balance = np.array([
        float(row["balance_error_n"]) for row in rows
    ])
    minimum_j = np.array([
        float(row["minimum_j"]) for row in rows
    ])

    if not (
        np.isfinite(residual).all()
        and np.isfinite(balance).all()
        and np.isfinite(minimum_j).all()
    ):
        raise ValueError("Nonfinite mechanical-audit values.")

    tolerance = np.maximum(
        1e-7,
        np.linalg.norm(total_force, axis=1) * 1e-5,
    )

    if np.any(residual > tolerance) or np.any(balance > tolerance):
        raise ValueError("Saved mechanical residual exceeds tolerance.")

    if np.any(minimum_j <= 0):
        raise ValueError("Invalid tetrahedral deformation.")

    # 7. Complete release must remove force and deformation.
    if np.linalg.norm(force[-1]) > 1e-7:
        raise ValueError("Contact force remains after release.")

    release_motion = np.linalg.norm(
        displacement[-1],
        axis=1,
    ).max()

    if release_motion > 1e-7:
        raise ValueError("Pad did not recover after release.")

    print("Saved-run consistency checks passed.")
    print(f"Frames: {len(force)}")
    print(f"Minimum deformation determinant: {minimum_j.min():.6f}")
    print(f"Maximum free residual: {residual.max():.3e} N")
    print(f"Maximum backing motion: {backing_motion:.3e} m")
    print(f"Total sliding dissipation: {dissipation.sum():.6e} J")

    # Hold slip is reported, not automatically declared acceptable.
    print("\nHold-slip measurements")

    slip_magnitude = np.linalg.norm(slip, axis=2)
    stages = data["stage"]

    for stage in ("hold", "hold_right", "hold_returned"):
        selected = stages == stage

        if not selected.any():
            continue

        maximum_increment_um = (
            slip_magnitude[selected].max() * 1e6
        )

        # Largest accumulated slip path among individual patches.
        maximum_accumulated_um = (
            slip_magnitude[selected].sum(axis=0).max() * 1e6
        )

        print(
            f"{stage:14s} "
            f"max increment = {maximum_increment_um:.8f} um; "
            f"max accumulated path = {maximum_accumulated_um:.8f} um"
        )

    print(
        "\nPassing these checks does not prove physical accuracy. "
        "Motion-step and mesh convergence are still required."
    )


if __name__ == "__main__":
    main()