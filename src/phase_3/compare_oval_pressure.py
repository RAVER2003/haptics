from pathlib import Path
import sys
import json

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from phase_2.predict_pressure_map import predict_pressure_map


OUTPUT_DIR = PROJECT_ROOT / "models" / "phase_3"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

with (PROJECT_ROOT / "config_oval.json").open(
    encoding="utf-8"
) as file:
    requested_config = json.load(file)


# Find the newest run matching the oval configuration.
files = sorted(
    (PROJECT_ROOT / "data").glob("press_*.h5"),
    key=lambda path: path.stat().st_mtime,
    reverse=True,
)

source_path = None

for path in files:
    with h5py.File(path, "r") as file:
        saved_config = json.loads(
            file.attrs.get("input_config_json", "{}")
        )

    if saved_config == requested_config:
        source_path = path
        break

if source_path is None:
    raise FileNotFoundError(
        "Run run_oval_case.py with the current config_oval.json first."
    )


# Load the maximum-depth frame.
with h5py.File(source_path, "r") as file:
    surface_ids = file["mesh/surface_ids"][:]
    vertices = file["mesh/reference_positions_m"][:]
    areas = file["mesh/patch_areas_m2"][:]
    heights = file["trajectory/plate_height_m"][:]

    frame = int(np.argmax(heights))

    reference = file["trajectory/pressure_pa"][frame]
    reference_force = float(
        file["trajectory/normal_force_n"][frame]
    )

xy = vertices[surface_ids, :2]
depth_mm = float(heights[frame] * 1000)

stiffness = requested_config["young_modulus_kpa"]
radius_u = requested_config["curvature_radius_u_mm"]
radius_v = requested_config["curvature_radius_v_mm"]
angle_deg = requested_config.get("rotation_deg", 0.0)

representative_radius = np.sqrt(radius_u * radius_v)


# 1. Circular baseline using the representative curvature.
force, circle_radius, circular_pressure = predict_pressure_map(
    depth_mm,
    stiffness,
    representative_radius,
    xy,
    areas,
)


# 2. Express coordinates along the rotated oval directions.
angle = np.deg2rad(angle_deg)
cos_angle = np.cos(angle)
sin_angle = np.sin(angle)

u = xy[:, 0] * cos_angle + xy[:, 1] * sin_angle
v = -xy[:, 0] * sin_angle + xy[:, 1] * cos_angle

scale_u = np.sqrt(radius_u / representative_radius)
scale_v = np.sqrt(radius_v / representative_radius)

# Transform the ellipse into a circle for the existing predictor.
equivalent_xy = np.column_stack([
    u / scale_u,
    v / scale_v,
])

oval_force, starting_radius, oval_pressure = predict_pressure_map(
    depth_mm,
    stiffness,
    representative_radius,
    equivalent_xy,
    areas,
)

contact_radius_u = starting_radius * scale_u
contact_radius_v = starting_radius * scale_v


# 3. Compare both pressure maps with SOFA.
reference_squared = np.sum(areas * reference**2)

if reference_squared <= 0 or reference_force <= 0:
    raise ValueError("The selected reference frame has no contact.")

rows = []

for name, pressure in [
    ("Circular baseline", circular_pressure),
    ("Rotated oval", oval_pressure),
]:
    pressure_error = 100 * np.sqrt(
        np.sum(areas * (pressure - reference)**2)
        / reference_squared
    )

    integrated_force = np.sum(pressure * areas)

    predicted_contact = pressure > 0
    reference_contact = reference > 0

    intersection = np.sum(
        areas[predicted_contact & reference_contact]
    )
    union = np.sum(
        areas[predicted_contact | reference_contact]
    )

    rows.append({
        "model": name,
        "pressure_error_pct": pressure_error,
        "force_error_pct": (
            100 * abs(integrated_force - reference_force)
            / reference_force
        ),
        "footprint_iou_pct": 100 * intersection / union,
    })

metrics = pd.DataFrame(rows)

print("Reference:", source_path.name)
print(f"Depth: {depth_mm:.3f} mm")
print(f"Representative ROC: {representative_radius:.3f} mm")
print(f"Predicted contact radius along u: {contact_radius_u:.3f} mm")
print(f"Predicted contact radius along v: {contact_radius_v:.3f} mm")
print(f"SOFA force: {reference_force * 1000:.3f} mN")
print(f"Predicted force: {force * 1000:.3f} mN")

print("\nComparison")
print(metrics.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

metrics.to_csv(OUTPUT_DIR / "oval_comparison.csv", index=False)


# 4. Plot the three maps using a shared pressure scale.
xy_mm = xy * 1000

maps = [
    ("SOFA", reference),
    ("Circular baseline", circular_pressure),
    ("Rotated oval", oval_pressure),
]

maximum = max(pressure.max() for _, pressure in maps) / 1000

figure, axes = plt.subplots(
    1, 3, figsize=(13, 4.5), layout="constrained"
)

for axis, (title, pressure) in zip(axes, maps):
    points = axis.scatter(
        xy_mm[:, 0],
        xy_mm[:, 1],
        c=pressure / 1000,
        cmap="inferno",
        vmin=0,
        vmax=maximum,
        s=28,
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

figure.suptitle(
    f"Ru={radius_u:g} mm, Rv={radius_v:g} mm, "
    f"angle={angle_deg:g}°, depth={depth_mm:g} mm"
)

figure.savefig(OUTPUT_DIR / "oval_comparison.png", dpi=160)
plt.show()