from pathlib import Path

import h5py
import numpy as np
from scipy.interpolate import LinearNDInterpolator


project_root = Path(__file__).resolve().parents[2]
data_folder = project_root / "data"


def load_peak(path):
    with h5py.File(path, "r") as file:
        surface_ids = file["mesh/surface_ids"][:]
        vertices = file["mesh/reference_positions_m"][:]

        heights = file["trajectory/plate_height_m"][:]
        frame = int(np.argmax(heights))

        return {
            "path": path,
            "surface_count": len(surface_ids),
            "xy": vertices[surface_ids, :2],
            "area": file["mesh/patch_areas_m2"][:],
            "pressure": file["trajectory/pressure_pa"][frame],
            "force": float(
                file["trajectory/normal_force_n"][frame]
            ),
            "depth": float(heights[frame]),
            "parameters": file.attrs["parameters_json"],
        }


# Find the newest saved file for each resolution.
runs = {}

files = sorted(
    data_folder.glob("press_*.h5"),
    key=lambda path: path.stat().st_mtime,
)

for path in files:
    run = load_peak(path)
    runs[run["surface_count"]] = run

if 225 not in runs or 361 not in runs:
    raise FileNotFoundError(
        "Save both the 15×15 and 19×19 surface runs first."
    )

coarse = runs[225]
fine = runs[361]

if (
    not np.isclose(coarse["depth"], fine["depth"])
    or coarse["parameters"] != fine["parameters"]
):
    raise ValueError(
        "Use matching material, contact, and loading settings."
    )


# Compare total normal force.
force_difference = abs(fine["force"] - coarse["force"])
force_relative = force_difference / abs(fine["force"])

print("Coarse file:", coarse["path"].name)
print("Fine file:", fine["path"].name)

print("\nAt maximum depth")
print("Coarse force:", coarse["force"] * 1000, "mN")
print("Fine force:", fine["force"] * 1000, "mN")
print("Relative force difference:", force_relative * 100, "%")


# Compare pressures at the fine mesh's surface locations.
# Interpolate the coarse field onto those same coordinates.
interpolator = LinearNDInterpolator(
    coarse["xy"],
    coarse["pressure"],
)

coarse_on_fine = interpolator(fine["xy"])

if not np.isfinite(coarse_on_fine).all():
    raise ValueError(
        "The two meshes do not cover matching surface coordinates."
    )

pressure_difference = coarse_on_fine - fine["pressure"]

squared_error = np.sum(
    fine["area"] * pressure_difference**2
)

squared_reference = np.sum(
    fine["area"] * fine["pressure"]**2
)

pressure_relative = np.sqrt(
    squared_error / squared_reference
)

print(
    "Area-weighted pressure difference:",
    pressure_relative * 100,
    "%",
)

print(
    "Coarse peak pressure:",
    coarse["pressure"].max() / 1000,
    "kPa",
)

print(
    "Fine peak pressure:",
    fine["pressure"].max() / 1000,
    "kPa",
)