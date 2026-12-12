from pathlib import Path
import argparse

import h5py
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Slider

parser = argparse.ArgumentParser(description="Inspect saved SOFA contact and displacement fields.")
parser.add_argument("file", nargs="?", type=Path, help="H5 file; defaults to the newest run")
parser.add_argument("--frame", type=int, help="Initial frame; defaults to first maximum depth")
parser.add_argument("--save", type=Path, help="Save the initial view as an image")
parser.add_argument("--no-show", action="store_true", help="Skip the interactive window")
args = parser.parse_args()


# 1. Find the newest saved simulation.
project_folder = Path(__file__).resolve().parents[2]
data_folder = project_folder / "data"

files = list(data_folder.glob("press_*.h5"))

if not files and args.file is None:
    raise FileNotFoundError(
        "Run learn_sofa.py first to create a simulation file."
    )

file_path = args.file if args.file is not None else max(files, key=lambda path: path.stat().st_mtime)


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
frame = int(np.argmax(plate_heights)) if args.frame is None else args.frame
if not 0 <= frame < len(plate_heights):
    raise ValueError(f"Frame must be between 0 and {len(plate_heights) - 1}.")

print("\nSelected frame:", frame)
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
surface_motion_mm = np.linalg.norm(displacement[:, surface_ids, :], axis=2) * 1000
surface_gaps_m = (
    vertices[surface_ids, 2][None, :]
    + displacement[:, surface_ids, 2]
    - plate_heights[:, None]
)

# Positive gap plus zero contact pressure identifies an untouched patch.
# This diagnostic applies to the existing flat plate, with its normal along +z.
free_patches = np.flatnonzero(
    (surface_gaps_m[frame] > 1e-9) & (pressure[frame] == 0)
)
if len(free_patches):
    candidate = int(free_patches[np.argmax(surface_motion_mm[frame, free_patches])])
    print("\nMost displaced noncontact patch (flat-plate scene)")
    print("Vertex ID:", int(surface_ids[candidate]))
    print("Displacement magnitude:", surface_motion_mm[frame, candidate], "mm")
    print("Gap:", surface_gaps_m[frame, candidate] * 1000, "mm")
    print("Contact pressure:", pressure[frame, candidate], "Pa")
    print("Contact force:", pressure[frame, candidate] * patch_areas[candidate], "N")
else:
    print("\nNo separated zero-pressure surface patch in this frame.")

figure, axes = plt.subplots(1, 3, figsize=(15, 5.4))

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
selection = axes[0].axvline(frame, color="tab:red", alpha=0.6)

points = axes[1].scatter(
    surface_positions[:, 0] * 1000,
    surface_positions[:, 1] * 1000,
    c=pressure[frame] / 1000,
    cmap="inferno",
    vmin=0,
    vmax=max(float(pressure.max() / 1000), 1e-9),
    s=65,
)

axes[1].set_aspect("equal")
axes[1].set_xlabel("Original x (mm)")
axes[1].set_ylabel("Original y (mm)")
axes[1].set_title("Contact pressure")

figure.colorbar(
    points,
    ax=axes[1],
    label="Pressure (kPa)",
)

motion_points = axes[2].scatter(
    surface_positions[:, 0] * 1000,
    surface_positions[:, 1] * 1000,
    c=surface_motion_mm[frame],
    cmap="viridis",
    vmin=0,
    vmax=max(float(surface_motion_mm.max()), 1e-9),
    s=65,
)
axes[2].set_aspect("equal")
axes[2].set_xlabel("Original x (mm)")
axes[2].set_ylabel("Original y (mm)")
axes[2].set_title("Displacement magnitude (not stress)")
figure.colorbar(motion_points, ax=axes[2], label="Displacement (mm)")

# Ring the same untouched moving patch in both maps. Fixed color scales
# across the entire trajectory allow direct comparison between frames.
markers = [
    axis.scatter([], [], s=135, facecolors="none", edgecolors="cyan", linewidths=1.7)
    for axis in axes[1:]
]
status_text = figure.text(0.5, 0.14, "", ha="center", fontsize=9)


def update(selected_frame):
    index = int(selected_frame)
    points.set_array(pressure[index] / 1000)
    motion_points.set_array(surface_motion_mm[index])
    selection.set_xdata([index, index])
    separated = np.flatnonzero(
        (surface_gaps_m[index] > 1e-9) & (pressure[index] == 0)
    )
    coordinates = np.empty((0, 2))
    note = "No separated zero-pressure patch."
    if len(separated):
        patch = int(separated[np.argmax(surface_motion_mm[index, separated])])
        coordinates = surface_positions[[patch], :2] * 1000
        note = (
            f"Cyan ring: vertex {surface_ids[patch]}, zero contact pressure, "
            f"movement {surface_motion_mm[index, patch]:.4f} mm, "
            f"gap {surface_gaps_m[index, patch] * 1000:.4f} mm"
        )
    for marker in markers:
        marker.set_offsets(coordinates)
    status_text.set_text(note)
    figure.suptitle(
        f"Frame {index} | plate {plate_heights[index] * 1000:.3f} mm | "
        f"force {recorded_force[index] * 1000:.3f} mN\n"
        "Settled frames, not physical time; maps use reference surface coordinates"
    )
    figure.canvas.draw_idle()


figure.tight_layout(rect=(0, 0.21, 1, 0.88))
slider_axis = figure.add_axes([0.18, 0.055, 0.66, 0.035])
slider = Slider(slider_axis, "Frame", 0, len(plate_heights) - 1, valinit=frame, valstep=1)
slider.on_changed(update)
update(frame)

if args.save is not None:
    args.save.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.save, dpi=150)
    print("Saved view:", args.save)
if not args.no_show:
    plt.show()
else:
    plt.close(figure)
