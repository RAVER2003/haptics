from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np


# 1. Find the newest saved simulation.
project_folder = Path(__file__).resolve().parents[2]
data_folder = project_folder / "data"

files = list(data_folder.glob("press_*.h5"))

if not files:
    raise FileNotFoundError(
        "Run learn_sofa.py first to create a simulation file."
    )

file_path = max(files, key=lambda path: path.stat().st_mtime)


# 2. Read the arrays into memory.
with h5py.File(file_path, "r") as file:
    vertices = file["mesh/reference_positions_m"][:]
    surface_ids = file["mesh/surface_ids"][:]
    fixed_ids = file["mesh/fixed_ids"][:]
    patch_areas = file["mesh/patch_areas_m2"][:]

    plate_heights = file["trajectory/plate_height_m"][:]
    displacement = file["trajectory/displacement_m"][:]
    pressure = file["trajectory/pressure_pa"][:]
    recorded_force = file["trajectory/normal_force_n"][:]

    solver_status = (
        file["trajectory/solver_status"].asstr()[:]
    )

print("Opened:", file_path.name)


# 3. Check pressure-to-force consistency at every frame.
calculated_force = np.sum(
    pressure * patch_areas[None, :],
    axis=1,
)

largest_force_difference = np.max(
    np.abs(calculated_force - recorded_force)
)

print(
    "Largest pressure-integral difference:",
    largest_force_difference,
    "N",
)

if not np.allclose(
    calculated_force,
    recorded_force,
    rtol=1e-10,
    atol=1e-12,
):
    raise ValueError(
        "Saved pressures and recorded forces are inconsistent."
    )


# 4. Check that the fixed backing stayed in place.
backing_displacement = displacement[:, fixed_ids, :]

largest_backing_movement = np.linalg.norm(
    backing_displacement,
    axis=2,
).max()

print("Largest backing movement:", largest_backing_movement, "m")

if largest_backing_movement > 1e-12:
    raise ValueError("The fixed backing moved unexpectedly.")


# 5. Inspect the frame with the deepest press.
frame = int(np.argmax(plate_heights))

print("\nMaximum-depth frame:", frame)
print("Solver status:", solver_status[frame])
print("Plate height:", plate_heights[frame] * 1000, "mm")
print("Normal force:", recorded_force[frame] * 1000, "mN")
print("Peak pressure:", pressure[frame].max() / 1000, "kPa")


# Inspect the surface patch carrying the highest pressure.
patch_index = int(np.argmax(pressure[frame]))
vertex_id = int(surface_ids[patch_index])

original_position = vertices[vertex_id]
movement = displacement[frame, vertex_id]
current_position = original_position + movement

print("\nHighest-pressure patch")
print("Patch index:", patch_index)
print("Global vertex ID:", vertex_id)
print("Original position:", original_position * 1000, "mm")
print("Displacement:", movement * 1000, "mm")
print("Current position:", current_position * 1000, "mm")
print("Patch area:", patch_areas[patch_index] * 1e6, "mm²")
print(
    "Patch force:",
    pressure[frame, patch_index]
    * patch_areas[patch_index]
    * 1000,
    "mN",
)


# 6. Plot the force curve and surface pressures.
surface_positions = vertices[surface_ids]

figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))

frame_numbers = np.arange(len(recorded_force))

axes[0].plot(
    frame_numbers,
    recorded_force * 1000,
    marker="o",
)

axes[0].set_xlabel("Recorded frame")
axes[0].set_ylabel("Normal force (mN)")
axes[0].set_title("Loading, hold, and release")
axes[0].set_xticks(frame_numbers)
axes[0].grid(alpha=0.3)

points = axes[1].scatter(
    surface_positions[:, 0] * 1000,
    surface_positions[:, 1] * 1000,
    c=pressure[frame] / 1000,
    cmap="inferno",
    vmin=0,
    s=65,
)

axes[1].set_aspect("equal")
axes[1].set_xlabel("Original x (mm)")
axes[1].set_ylabel("Original y (mm)")
axes[1].set_title("Surface pressure at maximum depth")

figure.colorbar(
    points,
    ax=axes[1],
    label="Pressure (kPa)",
)

figure.tight_layout()
plt.show()