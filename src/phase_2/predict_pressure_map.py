from pathlib import Path
import json

import joblib
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]

with (
    PROJECT_ROOT / "models" / "phase_1" / "force_model.json"
).open(encoding="utf-8") as file:
    FORCE_MODEL = json.load(file)

# Load the model artifact created by our training script.
radius_artifact = joblib.load(
    PROJECT_ROOT / "models" / "phase_2" / "radius_quadratic.joblib"
)

RADIUS_PIPELINE = radius_artifact["pipeline"]
RADIUS_METADATA = radius_artifact["metadata"]


def predict_pressure_map(
    depth_mm,
    stiffness_kpa,
    curvature_radius_mm,
    surface_xy_m,
    patch_areas_m2,
):
    """Return force in N, contact radius in mm, and pressure in Pa."""

    inputs = [depth_mm, stiffness_kpa, curvature_radius_mm]

    if not np.isfinite(inputs).all():
        raise ValueError("Inputs must be finite.")

    if stiffness_kpa <= 0 or curvature_radius_mm <= 0:
        raise ValueError("Stiffness and curvature radius must be positive.")

    xy = np.asarray(surface_xy_m, dtype=float)
    areas = np.asarray(patch_areas_m2, dtype=float)

    if (
        areas.ndim != 1
        or xy.shape != (len(areas), 2)
        or not np.isfinite(xy).all()
        or not np.isfinite(areas).all()
        or np.any(areas <= 0)
    ):
        raise ValueError("Invalid surface positions or patch areas.")

    if depth_mm <= 0:
        return 0.0, 0.0, np.zeros_like(areas)

    # Phase 1 force prediction.
    force = (
        FORCE_MODEL["c_n"]
        * (stiffness_kpa / FORCE_MODEL["reference_stiffness_kpa"])
        * (
            depth_mm / FORCE_MODEL["reference_depth_mm"]
        ) ** FORCE_MODEL["alpha"]
        * (
            curvature_radius_mm / FORCE_MODEL["reference_radius_mm"]
        ) ** FORCE_MODEL["beta"]
    )

    # Quadratic radius correction.
    features = np.array([[
        np.log(depth_mm / RADIUS_METADATA["reference_depth_mm"]),
        np.log(
            stiffness_kpa
            / RADIUS_METADATA["reference_stiffness_kpa"]
        ),
        np.log(
            curvature_radius_mm
            / RADIUS_METADATA["reference_curvature_radius_mm"]
        ),
    ]])

    correction = float(RADIUS_PIPELINE.predict(features)[0])

    radius_mm = (
        np.sqrt(depth_mm * curvature_radius_mm)
        * np.exp(correction)
    )

    if not np.isfinite([force, radius_mm]).all() or radius_mm <= 0:
        raise ValueError("Invalid force or radius prediction.")

    # Generate and normalize the pressure map.
    distance = np.linalg.norm(xy, axis=1)
    radius_m = radius_mm / 1000

    weights = np.sqrt(np.maximum(
        0.0,
        1.0 - (distance / radius_m) ** 2,
    ))

    weighted_area = np.sum(weights * areas)

    if weighted_area <= 0:
        raise ValueError(
            "Surface sampling misses the predicted contact region."
        )

    pressure = force * weights / weighted_area

    return float(force), float(radius_mm), pressure