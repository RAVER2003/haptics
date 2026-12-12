from pathlib import Path
import sys

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from phase_2.predict_pressure_map import predict_pressure_map
from phase_3.predict_oval_pressure import predict_oval_pressure


MODELS_DIR = PROJECT_ROOT / "models" / "phase_3"
test = pd.read_csv(
    PROJECT_ROOT / "data" / "oval_dataset" / "test.csv"
)

if test.empty:
    raise ValueError("The oval test table is empty.")

results = []
worst_learned_error = -1.0
worst_case = None


for source_file, group in test.groupby("source_file", sort=False):
    with h5py.File(PROJECT_ROOT / source_file, "r") as file:
        vertices = file["mesh/reference_positions_m"][:]
        surface_ids = file["mesh/surface_ids"][:]
        areas = file["mesh/patch_areas_m2"][:]
        reference_maps = file["trajectory/pressure_pa"][:]
        reference_forces = file["trajectory/normal_force_n"][:]
        heights = file["trajectory/plate_height_m"][:]

    xy = vertices[surface_ids, :2]

    for row in group.itertuples(index=False):
        frame = int(row.frame)

        if not np.isclose(heights[frame] * 1000, row.depth_mm):
            raise ValueError("Test frame depth mismatch.")

        reference = reference_maps[frame]
        reference_force = float(reference_forces[frame])

        if (
            not np.isfinite(reference).all()
            or np.any(reference < 0)
            or not np.isfinite(reference_force)
            or reference_force <= 0
        ):
            raise ValueError("Invalid reference data.")

        reference_squared = np.sum(areas * reference**2)

        if reference_squared <= 0:
            raise ValueError("Empty reference pressure map.")

        # 1. Fully learned force and contact radii.
        force, au, av, learned_map = predict_oval_pressure(
            row.depth_mm,
            row.stiffness_kpa,
            row.curvature_radius_u_mm,
            row.curvature_radius_v_mm,
            row.rotation_deg,
            xy,
            areas,
        )

        # 2. Earlier geometric extension of the circular models.
        ru = row.curvature_radius_u_mm
        rv = row.curvature_radius_v_mm
        representative_radius = np.sqrt(ru * rv)

        angle = np.deg2rad(row.rotation_deg)

        u = xy[:, 0] * np.cos(angle) + xy[:, 1] * np.sin(angle)
        v = -xy[:, 0] * np.sin(angle) + xy[:, 1] * np.cos(angle)

        scale_u = np.sqrt(ru / representative_radius)
        scale_v = np.sqrt(rv / representative_radius)

        equivalent_xy = np.column_stack([
            u / scale_u,
            v / scale_v,
        ])

        baseline_force, base_radius, baseline_map = predict_pressure_map(
            row.depth_mm,
            row.stiffness_kpa,
            representative_radius,
            equivalent_xy,
            areas,
        )

        predictions = [
            (
                "Learned oval",
                force, au, av, learned_map,
            ),
            (
                "Geometric oval",
                baseline_force,
                base_radius * scale_u,
                base_radius * scale_v,
                baseline_map,
            ),
        ]

        for name, predicted_force, radius_u, radius_v, pressure in predictions:
            integrated_force = np.sum(areas * pressure)

            if not np.isclose(
                integrated_force,
                predicted_force,
                rtol=1e-10,
                atol=1e-12,
            ):
                raise ValueError("Pressure normalization failed.")

            squared_error = np.sum(areas * (pressure - reference)**2)
            pressure_error = 100 * np.sqrt(
                squared_error / reference_squared
            )

            predicted_contact = pressure > 0
            reference_contact = reference > 0

            intersection = np.sum(
                areas[predicted_contact & reference_contact]
            )
            union = np.sum(
                areas[predicted_contact | reference_contact]
            )

            results.append({
                "model": name,
                "case_id": row.case_id,
                "depth_mm": row.depth_mm,
                "stiffness_kpa": row.stiffness_kpa,
                "curvature_radius_u_mm": ru,
                "curvature_radius_v_mm": rv,
                "rotation_deg": row.rotation_deg,
                "predicted_force_n": predicted_force,
                "reference_force_n": reference_force,
                "predicted_contact_u_mm": radius_u,
                "predicted_contact_v_mm": radius_v,
                "pressure_error_pct": pressure_error,
                "force_error_pct": (
                    100 * abs(predicted_force - reference_force)
                    / reference_force
                ),
                "footprint_iou_pct": 100 * intersection / union,
                "squared_pressure_error": squared_error,
                "squared_reference_pressure": reference_squared,
                "source_file": source_file,
                "frame": frame,
            })

            if name == "Learned oval" and pressure_error > worst_learned_error:
                worst_learned_error = pressure_error
                worst_case = {
                    "xy": xy.copy(),
                    "reference": reference.copy(),
                    "learned": learned_map.copy(),
                    "baseline": baseline_map.copy(),
                    "label": (
                        f"d={row.depth_mm:.2f} mm, "
                        f"E={row.stiffness_kpa:g} kPa, "
                        f"Ru={ru:g}, Rv={rv:g} mm, "
                        f"angle={row.rotation_deg:g}°"
                    ),
                }


# Save all predictions and calculate summary metrics.
table = pd.DataFrame(results)
table.to_csv(MODELS_DIR / "oval_test_predictions.csv", index=False)

summaries = []

for name, group in table.groupby("model", sort=False):
    force_difference = (
        group["predicted_force_n"] - group["reference_force_n"]
    )

    summaries.append({
        "model": name,
        "frames": len(group),
        "pooled_pressure_error_pct": 100 * np.sqrt(
            group["squared_pressure_error"].sum()
            / group["squared_reference_pressure"].sum()
        ),
        "mean_pressure_error_pct": group["pressure_error_pct"].mean(),
        "worst_pressure_error_pct": group["pressure_error_pct"].max(),
        "force_rmse_mn": 1000 * np.sqrt(np.mean(force_difference**2)),
        "mean_force_error_pct": group["force_error_pct"].mean(),
        "mean_footprint_iou_pct": group["footprint_iou_pct"].mean(),
    })

summary = pd.DataFrame(summaries)
summary.to_csv(MODELS_DIR / "oval_test_summary.csv", index=False)

print("\nHeld-out oval results")
print(
    summary.to_string(
        index=False,
        float_format=lambda value: f"{value:.3f}",
    )
)


# Plot the worst frame of the learned model.
case = worst_case
xy_mm = case["xy"] * 1000

maps = [
    ("SOFA", case["reference"]),
    ("Geometric oval", case["baseline"]),
    ("Learned oval", case["learned"]),
]

maximum = max(values.max() for _, values in maps) / 1000

figure, axes = plt.subplots(
    1, 3, figsize=(14, 4.5), layout="constrained"
)

for axis, (title, values) in zip(axes, maps):
    points = axis.scatter(
        xy_mm[:, 0],
        xy_mm[:, 1],
        c=values / 1000,
        cmap="inferno",
        vmin=0,
        vmax=maximum,
        s=25,
    )

    axis.set_title(title)
    axis.set_aspect("equal")
    axis.set_xlabel("Original x (mm)")
    axis.set_ylabel("Original y (mm)")

figure.colorbar(
    points,
    ax=axes.tolist(),
    label="Pressure (kPa)",
)

figure.suptitle("Worst learned-model frame\n" + case["label"])

figure.savefig(
    MODELS_DIR / "oval_worst_test_frame.png",
    dpi=160,
)

plt.show()