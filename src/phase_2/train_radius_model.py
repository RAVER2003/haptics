from pathlib import Path
import sys
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression


PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

MODELS_DIR = PROJECT_ROOT / "models" / "phase_2"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

training_path = MODELS_DIR / "radius_training.csv"


# 1. Read the SOFA-derived radius targets.
table = pd.read_csv(training_path)

columns = [
    "depth_mm",
    "stiffness_kpa",
    "curvature_radius_mm",
    "target_contact_radius_mm",
]

values = table[columns].to_numpy(dtype=float)

if (
    table.empty
    or not np.isfinite(values).all()
    or np.any(values <= 0)
):
    raise ValueError("Radius training values must be positive and finite.")


# 2. Prepare the geometric starting radius and correction target.
depth = table["depth_mm"].to_numpy()
stiffness = table["stiffness_kpa"].to_numpy()
curvature = table["curvature_radius_mm"].to_numpy()
target_radius = table["target_contact_radius_mm"].to_numpy()

base_radius = np.sqrt(depth * curvature)

# The model learns the logarithm of the required multiplier.
target_correction = np.log(target_radius / base_radius)

features = pd.DataFrame({
    "log_depth": np.log(depth / 0.25),
    "log_stiffness": np.log(stiffness / 40.0),
    "log_curvature": np.log(curvature / 15.0),
})

design = np.column_stack([
    np.ones(len(table)),
    features.to_numpy(),
])

if np.linalg.matrix_rank(design) != 4:
    raise ValueError("Training inputs cannot determine all four coefficients.")


# 3. Fit the correction using training targets only.
regression = LinearRegression()
regression.fit(features, target_correction)

b0 = float(regression.intercept_)
bd, be, br = map(float, regression.coef_)

# sqrt(d*R) already contributes a depth exponent of 0.5.
effective_depth_exponent = 0.5 + bd

if effective_depth_exponent <= 0:
    raise ValueError(
        "The fitted radius does not increase with depth. "
        "Inspect the targets before using this model."
    )


# 4. Inspect agreement with the training radius targets.
predicted_correction = regression.predict(features)
predicted_radius = base_radius * np.exp(predicted_correction)

error = predicted_radius - target_radius
relative_error = 100 * np.abs(error) / target_radius

rmse_mm = float(np.sqrt(np.mean(error**2)))

print("Training rows:", len(table))

print("\nLearned correction coefficients")
print(f"b0 = {b0:.8f}")
print(f"bd = {bd:.8f}")
print(f"bE = {be:.8f}")
print(f"bR = {br:.8f}")

print("\nEffective power-law exponents")
print(f"Depth:     {0.5 + bd:.6f}")
print(f"Stiffness: {be:.6f}")
print(f"Curvature: {0.5 + br:.6f}")

print("\nTraining radius errors")
print(f"RMSE: {rmse_mm:.6f} mm")
print(f"Mean relative error: {relative_error.mean():.2f}%")
print(f"Worst relative error: {relative_error.max():.2f}%")


# 5. Save the model.
model = {
    "model_type": "geometric_radius_with_log_linear_correction",
    "coefficients": {
        "intercept": b0,
        "log_depth": bd,
        "log_stiffness": be,
        "log_curvature": br,
    },
    "reference_depth_mm": 0.25,
    "reference_stiffness_kpa": 40.0,
    "reference_curvature_radius_mm": 15.0,
    "output_unit": "mm",
    "pressure_profile": "sqrt(max(0, 1 - (rho/a)^2))",
    "target_source": "radius fitted using SOFA force and pressure",
    "training_rows": len(table),
    "training_domain": {
        name: [
            float(table[name].min()),
            float(table[name].max()),
        ]
        for name in [
            "depth_mm",
            "stiffness_kpa",
            "curvature_radius_mm",
        ]
    },
    "training_metrics": {
        "rmse_mm": rmse_mm,
        "mean_relative_error_pct": float(relative_error.mean()),
        "worst_relative_error_pct": float(relative_error.max()),
    },
}

model_path = MODELS_DIR / "radius_model.json"

model_path.write_text(
    json.dumps(model, indent=2),
    encoding="utf-8",
)

table["predicted_contact_radius_mm"] = predicted_radius
table["radius_relative_error_pct"] = relative_error

table.to_csv(
    MODELS_DIR / "radius_training_predictions.csv",
    index=False,
)

print("\nSaved:", model_path)


# 6. Plot training agreement and error versus depth.
figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))

upper = max(target_radius.max(), predicted_radius.max()) * 1.05

axes[0].scatter(
    target_radius,
    predicted_radius,
    s=20,
    alpha=0.7,
)

axes[0].plot([0, upper], [0, upper], "k--")
axes[0].set_xlim(0, upper)
axes[0].set_ylim(0, upper)
axes[0].set_aspect("equal")
axes[0].set_xlabel("SOFA-derived fitted radius (mm)")
axes[0].set_ylabel("Predicted radius (mm)")
axes[0].set_title("Training radius agreement")

axes[1].scatter(
    depth,
    relative_error,
    s=20,
    alpha=0.7,
)

axes[1].set_xlabel("Depth (mm)")
axes[1].set_ylabel("Absolute relative radius error (%)")
axes[1].set_title("Training error versus depth")

for axis in axes:
    axis.grid(alpha=0.25)

figure.tight_layout()
figure.savefig(MODELS_DIR / "radius_fit.png", dpi=160)
plt.show()