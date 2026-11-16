from pathlib import Path
import os
import sys
from datetime import datetime
import json

import h5py

# 1. Locate your existing SOFA installation.
sofa_folder = Path(
    r"D:\2026\hand new\.tools\SOFA_v26.06.00_Win64"
)

if not (sofa_folder / "bin").is_dir():
    raise FileNotFoundError(
        f"Check your SOFA installation path: {sofa_folder}"
    )


# 2. Configure SOFA's locations for this Python process.
os.environ["SOFA_ROOT"] = str(sofa_folder)
os.environ["SOFAPYTHON3_ROOT"] = str(
    sofa_folder / "plugins" / "SofaPython3"
)

dll_folders = [
    sofa_folder / "bin",
    *sofa_folder.glob("plugins/*/bin"),
    *sofa_folder.glob("collections/*/bin"),
]

dll_handles = []

for folder in dll_folders:
    if folder.is_dir():
        dll_handles.append(
            os.add_dll_directory(str(folder))
        )

for folder in sofa_folder.glob(
    "plugins/*/lib/python3/site-packages"
):
    sys.path.insert(0, str(folder))


# 3. Import SOFA.
import Sofa
import Sofa.Core
import Sofa.Simulation
import SofaRuntime

import numpy as np

project_root = Path(__file__).resolve().parents[2]
src_folder = project_root / "src"
core_folder = src_folder / "core"

for path in [str(project_root), str(src_folder), str(core_folder)]:
    if path not in sys.path:
        sys.path.insert(0, path)

from build_mesh import (
    config,
    vertices,
    tetrahedra,
    fixed_ids,
    surface_ids,
    points_per_side,
)


# 1. Load the SOFA components we will use.
plugins = [
    "Sofa.Component.AnimationLoop",
    "Sofa.Component.StateContainer",
    "Sofa.Component.Topology.Container.Dynamic",
    "Sofa.Component.SolidMechanics.FEM.HyperElastic",
    "Sofa.Component.Constraint.Projective",
    "Sofa.Component.ODESolver.Backward",
    "Sofa.Component.LinearSolver.Direct",
    "Sofa.Component.MechanicalLoad",
]

for plugin in plugins:
    SofaRuntime.importPlugin(plugin)


# 2. Define the material, using pascals.
young_modulus = config["young_modulus_kpa"] * 1000
poisson_ratio = config["poisson_ratio"]

shear_modulus = young_modulus / (2 * (1 + poisson_ratio))

lame_lambda = (
    young_modulus * poisson_ratio
    / ((1 + poisson_ratio) * (1 - 2 * poisson_ratio))
)


# 3. Create the scene.
root = Sofa.Core.Node("pad_press")
root.gravity = [0.0, 0.0, 0.0]
root.dt = 0.1
root.addObject("DefaultAnimationLoop")

pad = root.addChild("pad")


# 4. Configure the equilibrium solvers.
pad.addObject(
    "NewtonRaphsonSolver",
    name="newton",
    maxNbIterationsNewton=60,
    absoluteResidualStoppingThreshold=1e-9,
    relativeSuccessiveStoppingThreshold=0.0,
    relativeInitialStoppingThreshold=0.0,
    maxNbIterationsLineSearch=12,
    updateStateWhenDiverged=False,
)

pad.addObject(
    "StaticSolver",
    newtonSolver="@newton",
)

pad.addObject(
    "SparseLDLSolver",
    template="CompressedRowSparseMatrixMat3x3d",
)


# 5. Supply the mesh connectivity and initial positions.
pad.addObject(
    "TetrahedronSetTopologyContainer",
    name="topology",
    position=vertices.tolist(),
    tetrahedra=tetrahedra.tolist(),
)

pad.addObject(
    "TetrahedronSetGeometryAlgorithms",
    template="Vec3d",
)

dofs = pad.addObject(
    "MechanicalObject",
    name="dofs",
    template="Vec3d",
    position=vertices.tolist(),
)


# 6. Assign the Neo-Hookean elastic material.
pad.addObject(
    "TetrahedronHyperelasticityFEMForceField",
    name="material",
    materialName="NeoHookean",
    ParameterSet=[shear_modulus, lame_lambda],
)


# 7. Hold the backing vertices fixed.
pad.addObject(
    "FixedProjectiveConstraint",
    indices=fixed_ids.tolist(),
)


# 8. Build triangles on the pad's contact surface.
surface_grid = surface_ids.reshape(
    points_per_side,
    points_per_side,
)

surface_triangles = []

for i in range(points_per_side - 1):
    for j in range(points_per_side - 1):
        a = surface_grid[i, j]
        b = surface_grid[i + 1, j]
        c = surface_grid[i + 1, j + 1]
        d = surface_grid[i, j + 1]

        surface_triangles.extend([
            [a, c, b],
            [a, d, c],
        ])

surface_triangles = np.array(surface_triangles, dtype=int)


# 9. Assign a projected patch area to each surface vertex.
nodal_areas = np.zeros(len(vertices))

for triangle in surface_triangles:
    xy = vertices[triangle, :2]

    first_edge = xy[1] - xy[0]
    second_edge = xy[2] - xy[0]

    area = abs(
        first_edge[0] * second_edge[1]
        - first_edge[1] * second_edge[0]
    ) / 2

    # Each corner represents one third of this triangle.
    nodal_areas[triangle] += area / 3

patch_areas = nodal_areas[surface_ids]


# 10. Create area-scaled contact forces.
penalty = 1e9  # Pa per metre of overlap
contacts = []

for node_id, area in zip(surface_ids, patch_areas):
    contact = pad.addObject(
        "PlaneForceField",
        name=f"contact_{node_id}",
        normal=[0.0, 0.0, 1.0],
        d=-0.0001,
        stiffness=float(penalty * area),
        damping=0.0,
        bilateral=False,
        localRange=[int(node_id), int(node_id)],
    )

    contacts.append(contact)

# Store one entry for every solved plate position.
records = {
    "plate_height_m": [],
    "displacement_m": [],
    "pressure_pa": [],
    "normal_force_n": [],
    "solver_status": [],
}
# 11. Raise the plate and solve at each position.
try:
    Sofa.Simulation.init(root)

    print(
        "\nDepth mm | Force mN | Max pressure kPa | Contact vertices"
    )
    peak_depth_mm = config["peak_depth_mm"]

    if peak_depth_mm <= 0:
        raise ValueError("peak_depth_mm must be positive.")

    loading = np.linspace(0.0, peak_depth_mm, 11)

    plate_heights_mm = [
        -0.10,
        *loading,
        peak_depth_mm,
        peak_depth_mm,
        *loading[-2::-1],
        -0.05,
        -0.10,
    ]
    # plate_heights_mm = [
    #     # Start below the pad.
    #     -0.10,
    #     0.00,

    #     # Loading.
    #     0.05,
    #     0.10,
    #     0.15,
    #     0.20,
    #     0.25,

    #     # Hold at the same depth.
    #     0.25,
    #     0.25,

    #     # Release.
    #     0.20,
    #     0.15,
    #     0.10,
    #     0.05,
    #     0.00,

    #     # Withdraw completely.
    #     -0.05,
    #     -0.10,
    # ]

    for height_mm in plate_heights_mm:
        plate_height = height_mm / 1000

        # All contact components describe the same plate.
        for contact in contacts:
            contact.d = plate_height

        # Find equilibrium at this plate position.
        Sofa.Simulation.animate(root, root.dt.value)

        status = str(pad.newton.status.value)

        if (
            "converged" not in status.lower()
            or "diverged" in status.lower()
        ):
            raise RuntimeError(
                f"Solver did not converge: {status}"
            )

        # Read the solved vertex positions.
        current_positions = dofs.position.array().copy()
        displacement = current_positions - vertices

        # Calculate pressure and force at each surface patch.
        gap = (
            current_positions[surface_ids, 2]
            - plate_height
        )

        penetration = np.maximum(0.0, -gap)
        pressure = penalty * penetration
        patch_forces = pressure * patch_areas

        force = patch_forces.sum()
        contacting_vertices = np.count_nonzero(pressure)
        records["plate_height_m"].append(plate_height)
        records["displacement_m"].append(displacement.copy())
        records["pressure_pa"].append(pressure.copy())
        records["normal_force_n"].append(float(force))
        records["solver_status"].append(status)
        print(
            f"{height_mm:8.2f} | "
            f"{force * 1000:8.3f} | "
            f"{pressure.max() / 1000:16.3f} | "
            f"{contacting_vertices:5d}"
        )
    
    # Check the final state after the plate has withdrawn.
    final_pressure = records["pressure_pa"][-1]
    final_displacement = records["displacement_m"][-1]
    final_force = records["normal_force_n"][-1]

    largest_remaining_movement = np.linalg.norm(
        final_displacement,
        axis=1,
    ).max()

    print("\nRelease checks")
    print("Final force:", final_force, "N")
    print("Final peak pressure:", final_pressure.max(), "Pa")
    print(
        "Largest remaining displacement:",
        largest_remaining_movement,
        "m",
    )

    # Numerical tolerances for this tutorial.
    force_tolerance = 1e-7          # N
    displacement_tolerance = 1e-7  # m, equivalent to 0.1 micrometres

    if abs(final_force) > force_tolerance:
        raise RuntimeError(
            "Contact force remains after plate withdrawal."
        )

    if largest_remaining_movement > displacement_tolerance:
        raise RuntimeError(
            "The pad has not returned sufficiently close "
            "to its undeformed shape."
        )


    # Save only after the loading sequence completes successfully.
    output_folder = project_root / "data"
    output_folder.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_path = output_folder / f"press_{timestamp}.h5"

    with h5py.File(output_path, "w") as file:
        file.attrs["schema_version"] = "tutorial_1"
        file.attrs["input_config_json"] = json.dumps(config)
        file.attrs["description"] = (
            "Quasistatic frictionless loading of a Neo-Hookean pad"
        )

        file.attrs["parameters_json"] = json.dumps({
            "young_modulus_pa": young_modulus,
            "poisson_ratio": poisson_ratio,
            "penalty_pa_per_m": penalty,
            "scene_dt_s": float(root.dt.value),
            "sofa_release": "26.06.00",
        })

        # The mesh is shared by every frame.
        mesh_group = file.create_group("mesh")

        mesh_group.create_dataset(
            "reference_positions_m",
            data=vertices,
        )
        mesh_group.create_dataset(
            "tetrahedra",
            data=tetrahedra,
        )
        mesh_group.create_dataset(
            "surface_triangles",
            data=surface_triangles,
        )
        mesh_group.create_dataset(
            "surface_ids",
            data=surface_ids,
        )
        mesh_group.create_dataset(
            "fixed_ids",
            data=fixed_ids,
        )
        mesh_group.create_dataset(
            "patch_areas_m2",
            data=patch_areas,
        )

        # These arrays contain one row per loading frame.
        trajectory = file.create_group("trajectory")

        for name in [
            "plate_height_m",
            "displacement_m",
            "pressure_pa",
            "normal_force_n",
        ]:
            trajectory.create_dataset(
                name,
                data=np.asarray(records[name]),
                compression="gzip",
            )

        trajectory.create_dataset(
            "solver_status",
            data=records["solver_status"],
            dtype=h5py.string_dtype(encoding="utf-8"),
        )

    print("\nSaved simulation:", output_path)
finally:
    Sofa.Simulation.unload(root)