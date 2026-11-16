from pathlib import Path
import sys

import h5py
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar


PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from phase_2.predict_pressure_map import predict_pressure_map


MODELS_DIR = PROJECT_ROOT / "models" / "phase_2"

test_results = pd.read_csv(
    MODELS_DIR / "pressure_test_predictions.csv"
)

worst_cases = test_results


def make_pressure(radius_m, distance_m, areas_m2, force_n):
    weights = np.sqrt(np.maximum(
        0.0,
        1.0 - (distance_m / radius_m) ** 2,
    ))

    weighted_area = np.sum(weights * areas_m2)

    if weighted_area <= 0:
        raise ValueError("No surface points inside the candidate radius.")

    return force_n * weights / weighted_area


diagnostics = []

for row in worst_cases.itertuples(index=False):
    with h5py.File(PROJECT_ROOT / row.source_file, "r") as file:
        vertices = file["mesh/reference_positions_m"][:]
        surface_ids = file["mesh/surface_ids"][:]
        areas = file["mesh/patch_areas_m2"][:]

        frame = int(row.frame)
        reference = file["trajectory/pressure_pa"][frame]
        reference_force = float(
            file["trajectory/normal_force_n"][frame]
        )

    xy = vertices[surface_ids, :2]
    distance = np.linalg.norm(xy, axis=1)

    denominator = np.sum(areas * reference**2)

    if denominator <= 0:
        raise ValueError("Reference pressure map is empty.")

    def squared_error(pressure):
        return np.sum(areas * (pressure - reference)**2) / denominator

    # C. The complete predictor already used for testing.
    predicted_force, predicted_radius_mm, complete_map = (
        predict_pressure_map(
            row.depth_mm,
            row.stiffness_kpa,
            row.curvature_radius_mm,
            xy,
            areas,
        )
    )

    # B. Keep predicted radius, substitute SOFA's total force.
    reference_force_map = make_pressure(
        predicted_radius_mm / 1000,
        distance,
        areas,
        reference_force,
    )

    # A. Use SOFA's force and fit a radius to this reference map.
    # This is a diagnostic fit, not a prediction for an unseen press.
    base_radius_m = np.sqrt(
        (row.depth_mm / 1000)
        * (row.curvature_radius_mm / 1000)
    )

    lower = 0.1 * base_radius_m
    upper = max(3.0 * base_radius_m, float(distance.max()))

    def radius_objective(radius_m):
        trial = make_pressure(
            radius_m,
            distance,
            areas,
            reference_force,
        )
        return squared_error(trial)

    candidates = np.geomspace(lower, upper, 200)
    errors = np.array([
        radius_objective(radius)
        for radius in candidates
    ])

    best_index = int(np.argmin(errors))
    best_radius = float(candidates[best_index])
    best_error = float(errors[best_index])

    left = candidates[max(0, best_index - 1)]
    right = candidates[min(len(candidates) - 1, best_index + 1)]

    fitted = minimize_scalar(
        radius_objective,
        bounds=(left, right),
        method="bounded",
        options={"xatol": 1e-9},
    )

    if fitted.success and fitted.fun < best_error:
        best_radius = float(fitted.x)
        best_error = float(fitted.fun)

    if best_radius <= lower * 1.01 or best_radius >= upper * 0.99:
        raise RuntimeError("Diagnostic radius reached a search boundary.")

    diagnostics.append({
        "depth_mm": row.depth_mm,
        "stiffness_kpa": row.stiffness_kpa,
        "curvature_radius_mm": row.curvature_radius_mm,
        "predicted_radius_mm": predicted_radius_mm,
        "diagnostic_radius_mm": best_radius * 1000,
        "A_profile_error_pct": 100 * np.sqrt(best_error),
        "B_with_predicted_radius_pct": (
            100 * np.sqrt(squared_error(reference_force_map))
        ),
        "C_complete_prediction_pct": (
            100 * np.sqrt(squared_error(complete_map))
        ),
        "source_file": row.source_file,
        "frame": frame,
    })


table = pd.DataFrame(diagnostics)

table.to_csv(
    MODELS_DIR / "pressure_error_diagnostics.csv",
    index=False,
)

print(
    table[
        [
            "depth_mm",
            "stiffness_kpa",
            "curvature_radius_mm",
            "predicted_radius_mm",
            "diagnostic_radius_mm",
            "A_profile_error_pct",
            "B_with_predicted_radius_pct",
            "C_complete_prediction_pct",
        ]
    ].to_string(index=False, float_format=lambda value: f"{value:.3f}")
)                   

error_columns = [
    "A_profile_error_pct",
    "B_with_predicted_radius_pct",
    "C_complete_prediction_pct",
]

print("\nMean frame errors across all test cases:")
print(table[error_columns].mean().round(3).to_string())

print("\nWorst frame errors:")
print(table[error_columns].max().round(3).to_string())