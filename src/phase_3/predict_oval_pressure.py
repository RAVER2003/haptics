from pathlib import Path

import joblib
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]

artifact = joblib.load(
    PROJECT_ROOT / "models" / "phase_3" / "oval_model.joblib"
)

if (
    artifact["metadata"]["model_type"]
    != "linear_log_oval_stiffness_scaled"
):
    raise ValueError("Run the updated train_oval_model.py first.")

MODELS = artifact["models"]
FEATURE_INDICES = artifact["feature_indices"]
OUTPUT_SCALES = np.array(
    artifact["metadata"]["output_scales"],
    dtype=float,
)


def predict_oval_pressure(
    depth_mm,
    stiffness_kpa,
    radius_u_mm,
    radius_v_mm,
    rotation_deg,
    surface_xy_m,
    patch_areas_m2,
):
    """Return force in N, contact radii in mm, and pressure in Pa."""

    inputs = [
        depth_mm, stiffness_kpa,
        radius_u_mm, radius_v_mm, rotation_deg,
    ]

    if not np.isfinite(inputs).all():
        raise ValueError("Inputs must be finite.")

    if min(stiffness_kpa, radius_u_mm, radius_v_mm) <= 0:
        raise ValueError("Stiffness and curvature radii must be positive.")

    xy = np.asarray(surface_xy_m, dtype=float)
    areas = np.asarray(patch_areas_m2, dtype=float)

    if (
        areas.ndim != 1
        or xy.shape != (len(areas), 2)
        or not np.isfinite(xy).all()
        or not np.isfinite(areas).all()
        or np.any(areas <= 0)
    ):
        raise ValueError("Invalid surface coordinates or areas.")

    if depth_mm <= 0:
        return 0.0, 0.0, 0.0, np.zeros_like(areas)

    angle = np.deg2rad(rotation_deg)
    anisotropy = np.log(radius_u_mm / radius_v_mm)

    # Must match the feature order used during training.
    features = np.array([[
        np.log(depth_mm / 0.25),
        np.log(stiffness_kpa / 40.0),
        np.log(radius_u_mm / 15.0),
        np.log(radius_v_mm / 15.0),
        anisotropy * np.cos(4 * angle),
    ]])

    predicted_values = []

    for index, name in enumerate(["force", "radius_u", "radius_v"]):
        selected = FEATURE_INDICES[name]
        predicted_log = MODELS[name].predict(
            features[:, selected]
        )[0]

        predicted_values.append(
            OUTPUT_SCALES[index] * np.exp(predicted_log)
        )

    force, contact_u_mm, contact_v_mm = predicted_values

    force *= (
        stiffness_kpa
        / artifact["metadata"]["force_stiffness_reference_kpa"]
    )

    if (
        not np.isfinite([force, contact_u_mm, contact_v_mm]).all()
        or min(force, contact_u_mm, contact_v_mm) <= 0
    ):
        raise ValueError("Invalid model prediction.")

    # Express surface positions along the rotated contact directions.
    u = xy[:, 0] * np.cos(angle) + xy[:, 1] * np.sin(angle)
    v = -xy[:, 0] * np.sin(angle) + xy[:, 1] * np.cos(angle)

    weights = np.sqrt(np.maximum(
        0.0,
        1.0
        - (u / (contact_u_mm / 1000)) ** 2
        - (v / (contact_v_mm / 1000)) ** 2,
    ))

    weighted_area = np.sum(weights * areas)

    if weighted_area <= 0:
        raise ValueError("The surface grid misses the predicted footprint.")

    pressure = force * weights / weighted_area

    return (
        float(force),
        float(contact_u_mm),
        float(contact_v_mm),
        pressure,
    )