from pathlib import Path
import sys

import h5py
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar


PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models" / "phase_2"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

training_path = DATA_DIR / "force_dataset" / "train.csv"
output_path = MODELS_DIR / "radius_training.csv"

training = pd.read_csv(training_path)

if training.empty:
    raise ValueError("The training table is empty.")


# Convert a candidate radius and SOFA's force into a trial pressure map.
def pressure_from_radius(
    contact_radius_m,
    distance_from_center_m,
    patch_area_m2,
    reference_force_n,
):
    weights = np.sqrt(np.maximum(
        0.0,
        1.0 - (distance_from_center_m / contact_radius_m) ** 2,
    ))

    weighted_area = np.sum(weights * patch_area_m2)

    if weighted_area <= 0:
        raise ValueError(
            "Candidate radius contains no weighted surface area."
        )

    center_pressure = reference_force_n / weighted_area

    return center_pressure * weights


results = []


# Open each simulation once.
for source_file, group in training.groupby("source_file", sort=False):
    simulation_path = PROJECT_ROOT / source_file

    with h5py.File(simulation_path, "r") as file:
        surface_ids = file["mesh/surface_ids"][:]
        vertices = file["mesh/reference_positions_m"][:]
        patch_area = file["mesh/patch_areas_m2"][:]

        all_pressure = file["trajectory/pressure_pa"][:]
        all_forces = file["trajectory/normal_force_n"][:]
        plate_heights = file["trajectory/plate_height_m"][:]
        statuses = file["trajectory/solver_status"].asstr()[:]

    surface_xy = vertices[surface_ids, :2]

    # Our circular pad is centered at x=0, y=0.
    distance = np.linalg.norm(surface_xy, axis=1)

    if (
        not np.isfinite(patch_area).all()
        or np.any(patch_area <= 0)
        or not np.isfinite(distance).all()
    ):
        raise ValueError(f"Invalid surface geometry in {source_file}")

    for row in group.itertuples(index=False):
        frame = int(row.frame)

        if not 0 <= frame < len(plate_heights):
            raise ValueError(f"Invalid frame index in {source_file}")

        if not np.isclose(
            plate_heights[frame] * 1000,
            row.depth_mm,
        ):
            raise ValueError(f"Frame depth mismatch in {source_file}")

        if row.depth_mm <= 0 or row.radius_mm <= 0:
            raise ValueError("Depth and curvature radius must be positive.")

        status = statuses[frame].lower()

        if "converged" not in status or "diverged" in status:
            raise ValueError(
                f"Unconverged frame {frame} in {source_file}"
            )

        # Both reference quantities come directly from the saved simulation.
        reference_pressure = all_pressure[frame]
        reference_force = float(all_forces[frame])

        if (
            not np.isfinite(reference_pressure).all()
            or np.any(reference_pressure < 0)
            or not np.isfinite(reference_force)
            or reference_force <= 0
        ):
            raise ValueError(
                f"Invalid pressure or force in {source_file}"
            )

        integrated_force = np.sum(
            reference_pressure * patch_area
        )

        if not np.isclose(
            integrated_force,
            reference_force,
            rtol=1e-8,
            atol=1e-12,
        ):
            raise ValueError(
                f"Pressure and force are inconsistent in {source_file}"
            )

        reference_squared_pressure = np.sum(
            patch_area * reference_pressure**2
        )

        if reference_squared_pressure <= 0:
            raise ValueError("The reference pressure map is empty.")

        # Compare each trial pressure map with SOFA's pressure map.
        def squared_relative_error(candidate_radius):
            trial_pressure = pressure_from_radius(
                candidate_radius,
                distance,
                patch_area,
                reference_force,
            )

            difference = trial_pressure - reference_pressure

            return (
                np.sum(patch_area * difference**2)
                / reference_squared_pressure
            )

        # Broad search around the geometric scale sqrt(d*R).
        depth_m = row.depth_mm / 1000
        curvature_radius_m = row.radius_mm / 1000
        base_radius = np.sqrt(depth_m * curvature_radius_m)

        lower_radius = 0.1 * base_radius
        upper_radius = max(
            3.0 * base_radius,
            float(distance.max()),
        )

        candidates = np.geomspace(
            lower_radius,
            upper_radius,
            100,
        )

        errors = np.array([
            squared_relative_error(radius)
            for radius in candidates
        ])

        best_index = int(np.argmin(errors))
        best_radius = float(candidates[best_index])
        best_error = float(errors[best_index])

        # Refine the search near the best sampled radius.
        left = candidates[max(0, best_index - 1)]
        right = candidates[min(len(candidates) - 1, best_index + 1)]

        fitted = minimize_scalar(
            squared_relative_error,
            bounds=(left, right),
            method="bounded",
            options={"xatol": 1e-9},
        )

        if fitted.success and fitted.fun < best_error:
            best_radius = float(fitted.x)
            best_error = float(fitted.fun)

        if (
            best_radius <= lower_radius * 1.01
            or best_radius >= upper_radius * 0.99
        ):
            raise RuntimeError(
                f"Radius reached its search boundary for "
                f"{row.case_id}, frame {frame}. "
                "Inspect this case before training the radius model."
            )

        # Separate diagnostic based on SOFA's active patch area.
        active_area = np.sum(
            patch_area[reference_pressure > 0]
        )

        area_equivalent_radius = np.sqrt(active_area / np.pi)

        results.append({
            "case_id": row.case_id,
            "depth_mm": row.depth_mm,
            "stiffness_kpa": row.stiffness_kpa,
            "curvature_radius_mm": row.radius_mm,
            "reference_force_n": reference_force,
            "target_contact_radius_mm": best_radius * 1000,
            "best_profile_error_pct": 100 * np.sqrt(best_error),
            "sofa_area_equivalent_radius_mm": (
                area_equivalent_radius * 1000
            ),
            "source_file": source_file,
            "frame": frame,
        })

    print(
        f"Processed {len(results)}/{len(training)} training frames",
        flush=True,
    )


# Save the fitted radius targets.
radius_table = pd.DataFrame(results)
radius_table.to_csv(output_path, index=False)

print("\nSaved:", output_path)
print("Radius targets:", len(radius_table))

print("\nPressure-profile fitting error")
print(
    "Mean:",
    f"{radius_table['best_profile_error_pct'].mean():.2f}%",
)
print(
    "Worst:",
    f"{radius_table['best_profile_error_pct'].max():.2f}%",
)

print("\nFirst five targets")
print(
    radius_table[
        [
            "depth_mm",
            "stiffness_kpa",
            "curvature_radius_mm",
            "target_contact_radius_mm",
            "best_profile_error_pct",
        ]
    ].head().to_string(index=False)
)