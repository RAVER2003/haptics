from pathlib import Path
import sys
import json

import h5py
import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

MODELS_DIR = PROJECT_ROOT / "models" / "phase_2"

table = pd.read_csv(MODELS_DIR / "radius_training.csv")

with (
    PROJECT_ROOT / "models" / "phase_1" / "force_model.json"
).open(encoding="utf-8") as file:
    force_model = json.load(file)


# 1. Prepare the same correction targets as before.
depth = table["depth_mm"].to_numpy()
stiffness = table["stiffness_kpa"].to_numpy()
curvature = table["curvature_radius_mm"].to_numpy()
target_radius = table["target_contact_radius_mm"].to_numpy()

values = np.column_stack([
    depth, stiffness, curvature, target_radius,
])

if not np.isfinite(values).all() or np.any(values <= 0):
    raise ValueError("Training values must be positive and finite.")

base_radius = np.sqrt(depth * curvature)

features = np.column_stack([
    np.log(depth / 0.25),
    np.log(stiffness / 40.0),
    np.log(curvature / 15.0),
])

target = np.log(target_radius / base_radius)

# Group by source trajectory, keeping all its frames together.
groups = table["source_file"].to_numpy()

if len(np.unique(groups)) < 5:
    raise ValueError("Five-fold validation needs at least five trajectories.")


# 2. Load the reference maps once.
references = {}

for source_file, group in table.groupby("source_file"):
    with h5py.File(PROJECT_ROOT / source_file, "r") as file:
        surface_ids = file["mesh/surface_ids"][:]
        xy = file["mesh/reference_positions_m"][:][surface_ids, :2]
        areas = file["mesh/patch_areas_m2"][:]
        pressures = file["trajectory/pressure_pa"][:]

    distance = np.linalg.norm(xy, axis=1)

    for index, row in group.iterrows():
        references[index] = (
            distance,
            areas,
            pressures[int(row["frame"])],
        )


# 3. Define the candidate models.
def make_model(name):
    if name == "Current linear correction":
        return LinearRegression()

    # Adds squares and pairwise interactions of the three log inputs.
    # Ridge regularization discourages excessively large coefficients.
    return make_pipeline(
        PolynomialFeatures(degree=2, include_bias=False),
        StandardScaler(),
        Ridge(alpha=0.1),
    )


candidate_names = [
    "Current linear correction",
    "Quadratic correction",
]

splitter = GroupKFold(n_splits=5)
splits = list(splitter.split(features, target, groups))

summary = []
prediction_tables = []


# 4. Validate both candidates using identical trajectory splits.
for name in candidate_names:
    predicted_correction = np.empty(len(table))

    for fold, (fit_indices, validation_indices) in enumerate(
        splits, start=1
    ):
        model = make_model(name)

        model.fit(
            features[fit_indices],
            target[fit_indices],
        )

        predicted_correction[validation_indices] = model.predict(
            features[validation_indices]
        )

        print(f"{name}: fold {fold}/5 completed", flush=True)

    predicted_radius = base_radius * np.exp(predicted_correction)

    if (
        not np.isfinite(predicted_radius).all()
        or np.any(predicted_radius <= 0)
    ):
        raise ValueError(f"{name} produced invalid radii.")

    radius_error = (
        100 * np.abs(predicted_radius - target_radius) / target_radius
    )

    frame_errors = []
    total_squared_error = 0.0
    total_squared_reference = 0.0

    for index, row in table.iterrows():
        distance, areas, reference = references[index]

        # Use SOFA force to isolate radius/profile performance.
        force = float(row["reference_force_n"])
        radius_m = predicted_radius[index] / 1000

        weights = np.sqrt(np.maximum(
            0.0,
            1.0 - (distance / radius_m) ** 2,
        ))

        weighted_area = np.sum(weights * areas)

        if weighted_area <= 0:
            raise ValueError("Predicted footprint misses all surface points.")

        pressure = force * weights / weighted_area

        squared_error = np.sum(areas * (pressure - reference)**2)
        squared_reference = np.sum(areas * reference**2)

        if squared_reference <= 0:
            raise ValueError("Empty reference map.")

        frame_errors.append(
            100 * np.sqrt(squared_error / squared_reference)
        )

        total_squared_error += squared_error
        total_squared_reference += squared_reference

    summary.append({
        "model": name,
        "mean_radius_error_pct": radius_error.mean(),
        "mean_pressure_error_pct": np.mean(frame_errors),
        "worst_pressure_error_pct": np.max(frame_errors),
        "pooled_pressure_error_pct": (
            100 * np.sqrt(
                total_squared_error / total_squared_reference
            )
        ),
    })

    details = table[
        ["source_file", "frame", "depth_mm", "stiffness_kpa",
         "curvature_radius_mm"]
    ].copy()

    details["model"] = name
    details["predicted_radius_mm"] = predicted_radius
    details["pressure_error_pct"] = frame_errors

    prediction_tables.append(details)


# 5. Save the comparison.
summary_table = pd.DataFrame(summary)

print("\nValidation results on held-out training trajectories")
print(
    summary_table.to_string(
        index=False,
        float_format=lambda value: f"{value:.3f}",
    )
)

summary_table.to_csv(
    MODELS_DIR / "radius_model_comparison.csv",
    index=False,
)

pd.concat(prediction_tables, ignore_index=True).to_csv(
    MODELS_DIR / "radius_validation_predictions.csv",
    index=False,
)