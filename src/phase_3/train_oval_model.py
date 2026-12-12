from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models" / "phase_3"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

table = pd.read_csv(MODELS_DIR / "oval_training_targets.csv")

input_columns = [
    "depth_mm",
    "stiffness_kpa",
    "curvature_radius_u_mm",
    "curvature_radius_v_mm",
]
target_columns = [
    "reference_force_n",
    "target_contact_radius_u_mm",
    "target_contact_radius_v_mm",
]
output_names = ["force", "radius_u", "radius_v"]

values = table[input_columns + target_columns].to_numpy(float)

if (
    table.empty
    or not np.isfinite(values).all()
    or np.any(values <= 0)
):
    raise ValueError("Inputs and targets must be positive and finite.")

angles = table["rotation_deg"].to_numpy(float)
if not np.isfinite(angles).all():
    raise ValueError("Angles must be finite.")

depth = table["depth_mm"].to_numpy(float)
stiffness = table["stiffness_kpa"].to_numpy(float)
ru = table["curvature_radius_u_mm"].to_numpy(float)
rv = table["curvature_radius_v_mm"].to_numpy(float)

# Same five input features as the existing predictor.
features = np.column_stack([
    np.log(depth / 0.25),
    np.log(stiffness / 40.0),
    np.log(ru / 15.0),
    np.log(rv / 15.0),
    np.log(ru / rv) * np.cos(4 * np.deg2rad(angles)),
])

targets = table[target_columns].to_numpy(float)
output_scales = np.array([0.04, 2.0, 2.0])

# Force's E/40 factor is supplied explicitly.
# Radius stiffness dependence is still learned.
log_targets = np.log(targets / output_scales)
log_targets[:, 0] -= np.log(stiffness / 40.0)

feature_indices = {
    "force": [0, 2, 3, 4],
    "radius_u": [0, 1, 2, 3, 4],
    "radius_v": [0, 1, 2, 3, 4],
}

template = make_pipeline(
    StandardScaler(),
    Ridge(alpha=0.1),
)


def fit_models(indices):
    models = {}

    for column, name in enumerate(output_names):
        selected = feature_indices[name]
        model = clone(template)
        model.fit(
            features[indices][:, selected],
            log_targets[indices, column],
        )
        models[name] = model

    return models


def predict_rows(models, indices):
    predictions = np.empty((len(indices), 3))

    for column, name in enumerate(output_names):
        selected = feature_indices[name]
        predicted_log = models[name].predict(
            features[indices][:, selected]
        )
        predictions[:, column] = (
            output_scales[column] * np.exp(predicted_log)
        )

    predictions[:, 0] *= stiffness[indices] / 40.0

    if (
        not np.isfinite(predictions).all()
        or np.any(predictions <= 0)
    ):
        raise ValueError("Invalid predictions.")

    return predictions


trajectory_groups = table["source_file"].astype(str).to_numpy()

# All trajectories with the same curvature pair share one group.
shape_groups = (
    table.groupby(
        ["curvature_radius_u_mm", "curvature_radius_v_mm"],
        sort=True,
    )
    .ngroup()
    .to_numpy()
)

stiffness_groups = stiffness.copy()

if len(np.unique(trajectory_groups)) < 5:
    raise ValueError("At least five trajectories are required.")

validation_schemes = [
    (
        "trajectory",
        GroupKFold(n_splits=5),
        trajectory_groups,
    ),
    (
        "curvature_pair",
        LeaveOneGroupOut(),
        shape_groups,
    ),
    (
        "stiffness",
        LeaveOneGroupOut(),
        stiffness_groups,
    ),
]

print("Training frames:", len(table))
print("Training trajectories:", len(np.unique(trajectory_groups)))
print("Curvature pairs:", len(np.unique(shape_groups)))
print("Stiffness levels:", len(np.unique(stiffness_groups)))

summary_rows = []

for scheme_name, splitter, groups in validation_schemes:
    if len(np.unique(groups)) < 2:
        raise ValueError(f"Insufficient groups for {scheme_name}.")

    predictions = np.full_like(targets, np.nan)
    fold_ids = np.zeros(len(table), dtype=int)

    for fold, (fit_ids, validation_ids) in enumerate(
        splitter.split(features, groups=groups),
        start=1,
    ):
        models = fit_models(fit_ids)
        predictions[validation_ids] = predict_rows(
            models, validation_ids
        )
        fold_ids[validation_ids] = fold

    if not np.isfinite(predictions).all():
        raise ValueError("Some validation rows were not predicted.")

    errors = 100 * np.abs(predictions - targets) / targets

    print(f"\nHeld-out {scheme_name} validation")
    print("Output       Mean error %    Worst error %")

    details = table.copy()
    details["validation_fold"] = fold_ids

    for column, name in enumerate(output_names):
        mean_error = float(errors[:, column].mean())
        worst_error = float(errors[:, column].max())

        print(
            f"{name:12s} {mean_error:12.3f} "
            f"{worst_error:16.3f}"
        )

        details[f"predicted_{name}"] = predictions[:, column]
        details[f"{name}_error_pct"] = errors[:, column]

        summary_rows.append({
            "validation_scheme": scheme_name,
            "output": name,
            "mean_error_pct": mean_error,
            "worst_error_pct": worst_error,
        })

    details.to_csv(
        MODELS_DIR / f"oval_validation_{scheme_name}.csv",
        index=False,
    )

pd.DataFrame(summary_rows).to_csv(
    MODELS_DIR / "oval_validation_summary.csv",
    index=False,
)

# Fit the final candidate using all training rows.
final_models = fit_models(np.arange(len(table)))

joblib.dump(
    {
        "models": final_models,
        "feature_indices": feature_indices,
        "metadata": {
            "model_type": "linear_log_oval_stiffness_scaled",
            "output_scales": output_scales.tolist(),
            "force_stiffness_reference_kpa": 40.0,
            "ridge_alpha": 0.1,
            "training_rows": len(table),
            "training_trajectories": len(
                np.unique(trajectory_groups)
            ),
        },
    },
    MODELS_DIR / "oval_model.joblib",
)

print("\nSaved:", MODELS_DIR / "oval_model.joblib")