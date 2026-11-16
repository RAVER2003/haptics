from pathlib import Path
import json

import h5py
import numpy as np


# 1. Load the newest simulation.
project_root = Path(__file__).resolve().parents[2]
data_folder = project_root / "data"
files = list(data_folder.glob("press_*.h5"))

if not files:
    raise FileNotFoundError("Run learn_sofa.py first.")

file_path = max(files, key=lambda path: path.stat().st_mtime)

with h5py.File(file_path, "r") as file:
    vertices = file["mesh/reference_positions_m"][:]
    tetrahedra = file["mesh/tetrahedra"][:]
    fixed_ids = file["mesh/fixed_ids"][:]
    surface_ids = file["mesh/surface_ids"][:]
    patch_areas = file["mesh/patch_areas_m2"][:]

    displacements = file["trajectory/displacement_m"][:]
    pressures = file["trajectory/pressure_pa"][:]

    parameters = json.loads(file.attrs["parameters_json"])


# 2. Recover the material constants.
young_modulus = parameters["young_modulus_pa"]
poisson_ratio = parameters["poisson_ratio"]

mu = young_modulus / (2 * (1 + poisson_ratio))

lame_lambda = (
    young_modulus * poisson_ratio
    / ((1 + poisson_ratio) * (1 - 2 * poisson_ratio))
)


# 3. Describe each tetrahedron's undeformed geometry.
rest_positions = vertices[tetrahedra]

# Each matrix has the three edge vectors as its columns.
rest_edges = np.transpose(
    rest_positions[:, 1:] - rest_positions[:, :1],
    (0, 2, 1),
)

rest_volumes = np.linalg.det(rest_edges) / 6

if np.any(rest_volumes <= 0):
    raise ValueError("Invalid undeformed tetrahedron.")

inverse_rest_edges = np.linalg.inv(rest_edges)
inverse_rest_edges_transposed = np.transpose(
    inverse_rest_edges,
    (0, 2, 1),
)

free_vertices = np.ones(len(vertices), dtype=bool)
free_vertices[fixed_ids] = False


# 4. Validate every saved frame.
print("File:", file_path.name)
print("Frame | Minimum J | Free residual N | Balance error N")

for frame, displacement in enumerate(displacements):
    current_positions = vertices + displacement
    element_positions = current_positions[tetrahedra]

    current_edges = np.transpose(
        element_positions[:, 1:] - element_positions[:, :1],
        (0, 2, 1),
    )

    # F maps the original edge vectors to their current values.
    deformation = current_edges @ inverse_rest_edges

    # J is current volume divided by original volume.
    jacobian = np.linalg.det(deformation)

    if (
        not np.isfinite(jacobian).all()
        or np.any(jacobian <= 0)
    ):
        raise ValueError(
            f"Frame {frame}: collapsed or inverted tetrahedron."
        )

    # First Piola stress: derivative of W with respect to F.
    inverse_deformation_transposed = np.transpose(
        np.linalg.inv(deformation),
        (0, 2, 1),
    )

    volume_term = lame_lambda * np.log(jacobian) - mu

    stress = (
        mu * deformation
        + volume_term[:, None, None]
        * inverse_deformation_transposed
    )

    # Derivatives of element energy with respect to corners 1–3.
    corner_gradients = (
        rest_volumes[:, None, None]
        * (stress @ inverse_rest_edges_transposed)
    )

    # Assemble contributions at shared vertices.
    energy_gradient = np.zeros_like(vertices)

    np.add.at(
        energy_gradient,
        tetrahedra[:, 0],
        -corner_gradients.sum(axis=2),
    )

    for corner in range(3):
        np.add.at(
            energy_gradient,
            tetrahedra[:, corner + 1],
            corner_gradients[:, :, corner],
        )

    # Plate forces act upward on the surface vertices.
    external_force = np.zeros_like(vertices)

    external_force[surface_ids, 2] = (
        pressures[frame] * patch_areas
    )

    # Internal elastic force is minus the energy gradient.
    # At free vertices, energy_gradient - external_force = 0.
    residual = energy_gradient - external_force

    free_residual = np.linalg.norm(
        residual[free_vertices]
    )

    # At fixed vertices, the residual is the required support force.
    backing_reaction = residual[fixed_ids].sum(axis=0)
    total_plate_force = external_force.sum(axis=0)

    balance_error = np.linalg.norm(
        backing_reaction + total_plate_force
    )

    print(
        f"{frame:5d} | "
        f"{jacobian.min():9.5f} | "
        f"{free_residual:15.3e} | "
        f"{balance_error:15.3e}"
    )

    # Tutorial acceptance threshold.
    tolerance = max(
        1e-7,
        np.linalg.norm(total_plate_force) * 1e-5,
    )

    if free_residual > tolerance:
        raise ValueError(
            f"Frame {frame}: free-vertex forces do not balance."
        )

    if balance_error > tolerance:
        raise ValueError(
            f"Frame {frame}: support and plate forces do not balance."
        )

print("\nAll frames passed these mechanical checks.")