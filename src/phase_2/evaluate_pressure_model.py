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


DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models" / "phase_2"

test = pd.read_csv(DATA_DIR / "force_dataset" / "test.csv")

if test.empty:
    raise ValueError("The test table is empty.")

results = []
total_squared_error = 0.0
total_squared_reference = 0.0
worst_error = -1.0
worst_case = None


# Open each test simulation once.
for source_file, group in test.groupby("source_file", sort=False):
    with h5py.File(PROJECT_ROOT / source_file, "r") as file:
        vertices = file["mesh/reference_positions_m"][:]
        surface_ids = file["mesh/surface_ids"][:]
        areas = file["mesh/patch_areas_m2"][:]
        reference_maps = file["trajectory/pressure_pa"][:]
        reference_forces = file["trajectory/normal_force_n"][:]
        plate_heights = file["trajectory/plate_height_m"][:]

    xy = vertices[surface_ids, :2]

    for row in group.itertuples(index=False):
        frame = int(row.frame)

        if not np.isclose(
            plate_heights[frame] * 1000,
            row.depth_mm,
        ):
            raise ValueError("Test frame depth mismatch.")

        reference = reference_maps[frame]
        reference_force = float(reference_forces[frame])

        if (
            not np.isfinite(reference).all()
            or np.any(reference < 0)
            or reference_force <= 0
        ):
            raise ValueError("Invalid test reference.")

        force, radius, predicted = predict_pressure_map(
            row.depth_mm,
            row.stiffness_kpa,
            row.radius_mm,
            xy,
            areas,
        )

        difference = predicted - reference

        squared_error = np.sum(areas * difference**2)
        squared_reference = np.sum(areas * reference**2)

        if squared_reference <= 0:
            raise ValueError("Empty reference pressure map.")

        relative_error = np.sqrt(squared_error / squared_reference)

        total_squared_error += squared_error
        total_squared_reference += squared_reference

        # Check that the constructed map preserves predicted force.
        integrated_force = np.sum(predicted * areas)

        if not np.isclose(
            integrated_force, force, rtol=1e-10, atol=1e-12
        ):
            raise ValueError("Predicted map failed force normalization.")

        # Compare active footprints using projected patch areas.
        predicted_contact = predicted > 0
        reference_contact = reference > 0

        intersection = np.sum(
            areas[predicted_contact & reference_contact]
        )
        union = np.sum(
            areas[predicted_contact | reference_contact]
        )

        footprint_iou = intersection / union

        results.append({
            "case_id": row.case_id,
            "depth_mm": row.depth_mm,
            "stiffness_kpa": row.stiffness_kpa,
            "curvature_radius_mm": row.radius_mm,
            "predicted_radius_mm": radius,
            "predicted_force_n": force,
            "reference_force_n": reference_force,
            "pressure_error_pct": 100 * relative_error,
            "force_error_pct": (
                100 * abs(force - reference_force) / reference_force
            ),
            "footprint_iou_pct": 100 * footprint_iou,
            "source_file": source_file,
            "frame": frame,
        })

        if relative_error > worst_error:
            worst_error = relative_error
            worst_case = {
                "xy": xy.copy(),
                "reference": reference.copy(),
                "predicted": predicted.copy(),
                "depth": row.depth_mm,
                "stiffness": row.stiffness_kpa,
                "curvature": row.radius_mm,
            }


# Report and save test metrics.
table = pd.DataFrame(results)

table.to_csv(
    MODELS_DIR / "pressure_test_predictions_quadratic.csv",
    index=False,
)

pooled_error = 100 * np.sqrt(
    total_squared_error / total_squared_reference
)

print("Test frames:", len(table))
print(f"Pooled pressure error: {pooled_error:.2f}%")
print(f"Mean frame pressure error: {table['pressure_error_pct'].mean():.2f}%")
print(f"Worst frame pressure error: {table['pressure_error_pct'].max():.2f}%")
print(f"Mean force error: {table['force_error_pct'].mean():.2f}%")
print(f"Mean footprint IoU: {table['footprint_iou_pct'].mean():.2f}%")

print("\nFive largest pressure errors")
print(
    table.nlargest(5, "pressure_error_pct")[
        [
            "depth_mm",
            "stiffness_kpa",
            "curvature_radius_mm",
            "pressure_error_pct",
        ]
    ].to_string(index=False)
)


# Plot the worst test frame.
case = worst_case
xy_mm = case["xy"] * 1000
reference_kpa = case["reference"] / 1000
predicted_kpa = case["predicted"] / 1000
difference_kpa = predicted_kpa - reference_kpa

pressure_max = max(reference_kpa.max(), predicted_kpa.max())
error_max = max(float(np.abs(difference_kpa).max()), 1e-12)

figure, axes = plt.subplots(
    1, 3, figsize=(14, 4.5), layout="constrained"
)

for axis, values, title in [
    (axes[0], reference_kpa, "SOFA pressure"),
    (axes[1], predicted_kpa, "Predicted pressure"),
]:
    pressure_plot = axis.scatter(
        xy_mm[:, 0],
        xy_mm[:, 1],
        c=values,
        cmap="inferno",
        vmin=0,
        vmax=pressure_max,
        s=25,
    )
    axis.set_title(title)

figure.colorbar(
    pressure_plot,
    ax=axes[:2].tolist(),
    label="Pressure (kPa)",
)

error_plot = axes[2].scatter(
    xy_mm[:, 0],
    xy_mm[:, 1],
    c=difference_kpa,
    cmap="coolwarm",
    vmin=-error_max,
    vmax=error_max,
    s=25,
)

axes[2].set_title("Predicted − SOFA")

figure.colorbar(
    error_plot,
    ax=axes[2],
    label="Pressure difference (kPa)",
)

for axis in axes:
    axis.set_aspect("equal")
    axis.set_xlabel("Original x (mm)")
    axis.set_ylabel("Original y (mm)")

figure.suptitle(
    f"Worst test frame: d={case['depth']:.2f} mm, "
    f"E={case['stiffness']:.0f} kPa, "
    f"R={case['curvature']:.2f} mm"
)

figure.savefig(
    MODELS_DIR / "pressure_worst_test_case_quadratic.png",
    dpi=160,
)

plt.show()