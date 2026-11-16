from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models" / "phase_2"

table = pd.read_csv(MODELS_DIR / "radius_training.csv")

columns = [
    "depth_mm",
    "stiffness_kpa",
    "curvature_radius_mm",
    "target_contact_radius_mm",
]

values = table[columns].to_numpy(dtype=float)

if table.empty or not np.isfinite(values).all() or np.any(values <= 0):
    raise ValueError("Training values must be positive and finite.")

depth = table["depth_mm"].to_numpy()
stiffness = table["stiffness_kpa"].to_numpy()
curvature = table["curvature_radius_mm"].to_numpy()
target_radius = table["target_contact_radius_mm"].to_numpy()

base_radius = np.sqrt(depth * curvature)

features = np.column_stack([
    np.log(depth / 0.25),
    np.log(stiffness / 40.0),
    np.log(curvature / 15.0),
])

target = np.log(target_radius / base_radius)


# Use exactly the candidate evaluated in the comparison.
pipeline = make_pipeline(
    PolynomialFeatures(degree=2, include_bias=False),
    StandardScaler(),
    Ridge(alpha=0.1),
)

# Fit the chosen model using all training frames.
pipeline.fit(features, target)

predicted_radius = base_radius * np.exp(pipeline.predict(features))

if not np.isfinite(predicted_radius).all():
    raise ValueError("Model produced nonfinite radii.")

relative_error = (
    100 * np.abs(predicted_radius - target_radius) / target_radius
)

metadata = {
    "model_type": "quadratic_log_radius_correction",
    "reference_depth_mm": 0.25,
    "reference_stiffness_kpa": 40.0,
    "reference_curvature_radius_mm": 15.0,
    "training_rows": len(table),
    "ridge_alpha": 0.1,
    "training_domain": {
        name: [float(table[name].min()), float(table[name].max())]
        for name in [
            "depth_mm",
            "stiffness_kpa",
            "curvature_radius_mm",
        ]
    },
    "mean_training_radius_error_pct": float(relative_error.mean()),
}

# Save preprocessing and regression together.
joblib.dump(
    {"pipeline": pipeline, "metadata": metadata},
    MODELS_DIR / "radius_quadratic.joblib",
)

(MODELS_DIR / "radius_quadratic_metadata.json").write_text(
    json.dumps(metadata, indent=2),
    encoding="utf-8",
)

print("Training rows:", len(table))
print(f"Mean training radius error: {relative_error.mean():.3f}%")
print("Saved:", MODELS_DIR / "radius_quadratic.joblib")