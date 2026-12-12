from itertools import product
from pathlib import Path
import sys
import json

import h5py
import numpy as np
import pandas as pd
from scipy.optimize import least_squares


PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

DATASET_DIR = PROJECT_ROOT / "data" / "oval_dataset"
MODELS_DIR = PROJECT_ROOT / "models" / "phase_3"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

training = pd.read_csv(DATASET_DIR / "train.csv")

if training.empty:
    raise ValueError("The oval training table is empty.")

results = []


# Open each trajectory once.
for source_file, group in training.groupby("source_file", sort=False):
    with h5py.File(PROJECT_ROOT / source_file, "r") as file:
        vertices = file["mesh/reference_positions_m"][:]
        surface_ids = file["mesh/surface_ids"][:]
        areas = file["mesh/patch_areas_m2"][:]

        pressures = file["trajectory/pressure_pa"][:]
        forces = file["trajectory/normal_force_n"][:]
        heights = file["trajectory/plate_height_m"][:]
        statuses = file["trajectory/solver_status"].asstr()[:]

        config = json.loads(file.attrs["input_config_json"])

    xy = vertices[surface_ids, :2]

    if (
        not np.isfinite(xy).all()
        or not np.isfinite(areas).all()
        or np.any(areas <= 0)
    ):
        raise ValueError(f"Invalid surface geometry in {source_file}")

    for row in group.itertuples(index=False):
        frame = int(row.frame)

        if not 0 <= frame < len(heights):
            raise ValueError("Invalid frame index.")

        if not np.isclose(heights[frame] * 1000, row.depth_mm):
            raise ValueError("Frame depth does not match the table.")

        for key in [
            "young_modulus_kpa",
            "curvature_radius_u_mm",
            "curvature_radius_v_mm",
            "rotation_deg",
        ]:
            table_value = (
                row.stiffness_kpa
                if key == "young_modulus_kpa"
                else getattr(row, key)
            )

            if not np.isclose(config[key], table_value):
                raise ValueError(f"Configuration mismatch for {key}")

        status = statuses[frame].lower()

        if "converged" not in status or "diverged" in status:
            raise ValueError(f"Unconverged frame in {source_file}")

        reference = pressures[frame]
        reference_force = float(forces[frame])

        if (
            not np.isfinite(reference).all()
            or np.any(reference < 0)
            or not np.isfinite(reference_force)
            or reference_force <= 0
        ):
            raise ValueError("Invalid reference pressure or force.")

        if not np.isclose(
            np.sum(reference * areas),
            reference_force,
            rtol=1e-8,
            atol=1e-12,
        ):
            raise ValueError("Reference force and pressure disagree.")

        # Rotate coordinates into the pad's curvature directions.
        angle = np.deg2rad(row.rotation_deg)

        u = xy[:, 0] * np.cos(angle) + xy[:, 1] * np.sin(angle)
        v = -xy[:, 0] * np.sin(angle) + xy[:, 1] * np.cos(angle)

        reference_squared = np.sum(areas * reference**2)

        if reference_squared <= 0:
            raise ValueError("Empty reference pressure map.")

        residual_weights = np.sqrt(areas / reference_squared)

        # Geometric scales used only to initialize and bound the search.
        depth_m = row.depth_mm / 1000

        base_radii = np.sqrt(depth_m * np.array([
            row.curvature_radius_u_mm / 1000,
            row.curvature_radius_v_mm / 1000,
        ]))

        if not np.isfinite(base_radii).all() or np.any(base_radii <= 0):
            raise ValueError("Depth and curvature radii must be positive.")

        lower = 0.2 * base_radii
        upper = 3.0 * base_radii

        # Optimize logarithms so candidate radii remain positive.
        def pressure_for_log_radii(log_radii):
            radius_u, radius_v = np.exp(log_radii)

            weights = np.sqrt(np.maximum(
                0.0,
                1.0 - (u / radius_u)**2 - (v / radius_v)**2,
            ))

            weighted_area = np.sum(weights * areas)

            if weighted_area <= 0:
                raise ValueError("Candidate ellipse misses the surface grid.")

            return reference_force * weights / weighted_area

        def residual(log_radii):
            trial = pressure_for_log_radii(log_radii)
            return residual_weights * (trial - reference)

        # Several initial guesses reduce dependence on one starting point.
        best_fit = None
        best_error = np.inf

        for scale_u, scale_v in product(
            [0.85, 1.05, 1.30],
            repeat=2,
        ):
            initial = base_radii * [scale_u, scale_v]

            fitted = least_squares(
                residual,
                x0=np.log(initial),
                bounds=(np.log(lower), np.log(upper)),
                max_nfev=300,
                ftol=1e-10,
                xtol=1e-10,
                gtol=1e-10,
            )

            error = float(np.sum(fitted.fun**2))

            if fitted.success and error < best_error:
                best_fit = fitted
                best_error = error

        if best_fit is None:
            raise RuntimeError(
                f"Radius fitting failed for {row.case_id}, frame {frame}"
            )

        fitted_radii = np.exp(best_fit.x)

        if (
            np.any(fitted_radii <= lower * 1.01)
            or np.any(fitted_radii >= upper * 0.99)
        ):
            raise RuntimeError(
                f"Fitted radius reached a search boundary: "
                f"{row.case_id}, frame {frame}"
            )

        # Check whether the two radii are locally distinguishable.
        # Sparse contact can make a radius target poorly determined.
        sensitivity_rank = np.linalg.matrix_rank(best_fit.jac)

        results.append({
            "case_id": row.case_id,
            "depth_mm": row.depth_mm,
            "stiffness_kpa": row.stiffness_kpa,
            "curvature_radius_u_mm": row.curvature_radius_u_mm,
            "curvature_radius_v_mm": row.curvature_radius_v_mm,
            "rotation_deg": row.rotation_deg,
            "reference_force_n": reference_force,
            "target_contact_radius_u_mm": fitted_radii[0] * 1000,
            "target_contact_radius_v_mm": fitted_radii[1] * 1000,
            "best_profile_error_pct": 100 * np.sqrt(best_error),
            "radius_sensitivity_rank": int(sensitivity_rank),
            "source_file": source_file,
            "frame": frame,
        })

    print(
        f"Processed {len(results)}/{len(training)} frames",
        flush=True,
    )


targets = pd.DataFrame(results)
output_path = MODELS_DIR / "oval_training_targets.csv"
targets.to_csv(output_path, index=False)

print("\nSaved:", output_path)
print("Training targets:", len(targets))

print(
    "Mean fitted-profile error:",
    f"{targets['best_profile_error_pct'].mean():.2f}%",
)
print(
    "Worst fitted-profile error:",
    f"{targets['best_profile_error_pct'].max():.2f}%",
)

print(
    "Frames with poorly determined radius directions:",
    int((targets["radius_sensitivity_rank"] < 2).sum()),
)

print("\nFive largest fitted-profile errors")
print(
    targets.nlargest(5, "best_profile_error_pct")[
        [
            "depth_mm",
            "curvature_radius_u_mm",
            "curvature_radius_v_mm",
            "rotation_deg",
            "target_contact_radius_u_mm",
            "target_contact_radius_v_mm",
            "best_profile_error_pct",
        ]
    ].to_string(index=False)
)