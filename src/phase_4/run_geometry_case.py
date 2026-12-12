"""SOFA references with the shape on either the rigid object or the soft pad.

Uses nodal, frictionless signed-distance penalty contact. Normal directions come
from the actual rigid triangles, not from a collection of horizontal plates.
This is a reference implementation for incremental normal pressing, not a
general collision engine. Output schema deliberately differs from flat-plate
press_*.h5: normal pressure and vertical nominal traction are distinct fields.
"""
from pathlib import Path
from itertools import permutations
import argparse
import hashlib
import json
import os
import sys
import time

import h5py
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from phase_4.triangle_contact import RigidTriangleSurface, contact_response
from phase_4.build_geometry_inputs import sample_geometry, prepare_setup


def import_sofa(folder):
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError("Use the project's Python 3.12 virtual environment.")
    folder = Path(folder)
    if not (folder / "bin").is_dir():
        raise FileNotFoundError(f"SOFA installation not found: {folder}")
    os.environ["SOFA_ROOT"] = str(folder)
    os.environ["SOFAPYTHON3_ROOT"] = str(folder / "plugins" / "SofaPython3")
    handles = [os.add_dll_directory(str(p)) for p in
               [folder / "bin", *folder.glob("plugins/*/bin"), *folder.glob("collections/*/bin")]
               if p.is_dir()]
    for p in folder.glob("plugins/*/lib/python3/site-packages"):
        sys.path.insert(0, str(p))
    import Sofa
    import Sofa.Core
    import Sofa.Simulation
    import SofaRuntime
    for plugin in ["Sofa.Component.AnimationLoop", "Sofa.Component.StateContainer",
                   "Sofa.Component.Topology.Container.Dynamic", "Sofa.Component.SolidMechanics.FEM.HyperElastic",
                   "Sofa.Component.Constraint.Projective", "Sofa.Component.ODESolver.Backward",
                   "Sofa.Component.LinearSolver.Direct"]:
        SofaRuntime.importPlugin(plugin)
    return Sofa, handles


def make_pad(xy, bottom, thickness, layers):
    n, m = xy.shape[:2]
    fraction = np.linspace(0, 1, layers)
    positions = np.empty((n, m, layers, 3))
    positions[..., :2] = xy[:, :, None, :]
    positions[..., 2] = bottom[:, :, None] + thickness[:, :, None]*fraction
    positions = positions.reshape(-1, 3)
    grid = np.arange(len(positions)).reshape(n, m, layers)
    i, j, k = np.indices((n-1, m-1, layers-1)).reshape(3, -1)
    starts = np.column_stack([i, j, k])
    tetrahedra = []
    for order in permutations(range(3)):
        corners = [starts.copy()]
        for axis in order:
            nxt = corners[-1].copy()
            nxt[:, axis] += 1
            corners.append(nxt)
        tetrahedra.append(np.column_stack([grid[tuple(c.T)] for c in corners]))
    tetrahedra = np.vstack(tetrahedra)
    edges = (positions[tetrahedra[:, 1:]]-positions[tetrahedra[:, :1]]).transpose(0, 2, 1)
    negative = np.linalg.det(edges) < 0
    tetrahedra[negative] = tetrahedra[negative][:, [0, 2, 1, 3]]
    surface = grid[:, :, 0].ravel()
    fixed = grid[:, :, -1].ravel()
    a, b = grid[:-1, :-1, 0].ravel(), grid[1:, :-1, 0].ravel()
    c, d = grid[1:, 1:, 0].ravel(), grid[:-1, 1:, 0].ravel()
    triangles = np.vstack([np.column_stack([a, c, b]), np.column_stack([a, d, c])])
    return positions, tetrahedra, surface, fixed, triangles


def nodal_areas(positions, triangles, surface):
    t = positions[triangles]
    area = np.linalg.norm(np.cross(t[:, 1]-t[:, 0], t[:, 2]-t[:, 0]), axis=1)/2
    result = np.zeros(len(positions))
    for j in range(3):
        np.add.at(result, triangles[:, j], area/3)
    return result[surface]


class MechanicsAudit:
    def __init__(self, rest, tetrahedra, fixed, young, poisson):
        self.tets = tetrahedra
        edges = (rest[tetrahedra[:, 1:]]-rest[tetrahedra[:, :1]]).transpose(0, 2, 1)
        self.volume = np.linalg.det(edges)/6
        if np.any(self.volume <= 0):
            raise ValueError("Invalid pad tetrahedra.")
        self.inv = np.linalg.inv(edges)
        self.free = np.ones(len(rest), bool)
        self.free[fixed] = False
        self.mu = young/(2*(1+poisson))
        self.lam = young*poisson/((1+poisson)*(1-2*poisson))

    def check(self, current, external):
        t = self.tets
        edges = (current[t[:, 1:]]-current[t[:, :1]]).transpose(0, 2, 1)
        F = edges @ self.inv
        J = np.linalg.det(F)
        if not np.isfinite(J).all() or np.any(J <= 0):
            raise RuntimeError("Collapsed or inverted tetrahedron.")
        P = self.mu*F + (self.lam*np.log(J)-self.mu)[:, None, None]*np.linalg.inv(F).transpose(0, 2, 1)
        corner = self.volume[:, None, None]*(P @ self.inv.transpose(0, 2, 1))
        gradient = np.zeros_like(current)
        np.add.at(gradient, t[:, 0], -corner.sum(axis=2))
        for j in range(3):
            np.add.at(gradient, t[:, j+1], corner[:, :, j])
        residual = gradient-external
        support = residual[~self.free].sum(axis=0)
        free_error = np.linalg.norm(residual[self.free])
        balance = np.linalg.norm(support+external.sum(axis=0))
        tolerance = max(1e-7, np.linalg.norm(external.sum(axis=0))*1e-5)
        if max(free_error, balance) > tolerance:
            raise RuntimeError(f"Force audit failed: residual {free_error:.3g}, balance {balance:.3g}, tolerance {tolerance:.3g} N")
        sigma = (P @ F.transpose(0, 2, 1))/J[:, None, None]
        deviator = sigma-np.trace(sigma, axis1=1, axis2=2)[:, None, None]*np.eye(3)/3
        von_mises = np.sqrt(1.5*np.sum(deviator**2, axis=(1, 2)))
        return J.min(), free_error, balance, support, von_mises


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, default=PROJECT_ROOT/"data/geometry_dataset/geometry_inputs.npz")
    parser.add_argument("--setup", choices=["shaped-rigid", "shaped-soft"], default="shaped-rigid")
    parser.add_argument("--sofa-root", type=Path, default=Path(r"D:\2026\hand new\.tools\SOFA_v26.06.00_Win64"))
    parser.add_argument("--layers", type=int, default=9)
    parser.add_argument("--stiffness-kpa", type=float, default=40)
    parser.add_argument("--poisson", type=float, default=0.35)
    parser.add_argument("--penalty", type=float, default=1e9, help="Penalty stiffness per reference area, Pa/m")
    parser.add_argument("--peak-depth-mm", type=float, default=0.25)
    parser.add_argument("--loading-steps", type=int, default=11)
    parser.add_argument("--output", type=Path, help="Default filename depends on --setup")
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--show-mesh", action="store_true", help="Show saved 3D meshes, deformation and frame slider")
    parser.add_argument("--view-only", action="store_true", help="Read and plot --output without running SOFA")
    args = parser.parse_args()
    if args.output is None:
        filename = "shaped_press.h5" if args.setup == "shaped-rigid" else "soft_shaped_press.h5"
        args.output = PROJECT_ROOT/"data/geometry_dataset"/filename
    if args.view_only:
        if not args.show_mesh or args.show:
            plot_result(args.output, args.show)
        if args.show_mesh:
            plot_mesh(args.output)
        return
    if (args.layers < 2 or args.loading_steps < 2 or
            not np.isfinite([args.stiffness_kpa, args.poisson, args.penalty, args.peak_depth_mm]).all()
            or min(args.stiffness_kpa, args.penalty, args.peak_depth_mm) <= 0
            or not -1 < args.poisson < 0.5):
        parser.error("Invalid mesh, material or loading parameters.")
    if not args.geometry.is_file():
        raise FileNotFoundError("Run build_geometry_inputs.py first.")
    with np.load(args.geometry, allow_pickle=False) as saved:
        xy = saved["pad_xy_m"].copy()
        bottom = saved["soft_surface_z_m"].copy()
        thickness = saved["soft_thickness_m"].copy()
        rigid_vertices = saved["rigid_vertices_m"].copy()
        rigid_faces = saved["rigid_triangles"].copy()
        metadata = json.loads(str(saved["metadata_json"]))
    if metadata.get("schema") != "contact_geometry_v1":
        raise ValueError("Unsupported geometry schema.")
    rigid_vertices[:, 2] -= metadata["depth_mm"]/1000  # back to sampled first contact
    if metadata.get("setup") == "shaped_soft_pad_flat_rigid_object":
        if args.setup != "shaped-soft":
            raise ValueError("This geometry file is already shaped-soft; use --setup shaped-soft.")
        geometry_inputs = sample_geometry(rigid_vertices, rigid_faces, xy, bottom, bottom+thickness)
    else:
        if not np.allclose(bottom, 0, rtol=0, atol=1e-12):
            raise ValueError("The source shaped-rigid geometry must have a flat pad at z=0.")
        bottom, thickness, rigid_vertices, rigid_faces, geometry_inputs = prepare_setup(
            xy, bottom, thickness, rigid_vertices, rigid_faces, args.setup)
    rigid = RigidTriangleSurface(rigid_vertices, rigid_faces)
    rest, tetrahedra, surface, fixed, triangles = make_pad(xy, bottom, thickness, args.layers)
    projected_rest = rest.copy()
    projected_rest[:, 2] = 0
    areas = nodal_areas(projected_rest, triangles, surface)
    audit = MechanicsAudit(rest, tetrahedra, fixed, args.stiffness_kpa*1000, args.poisson)
    Sofa, dll_handles = import_sofa(args.sofa_root)  # handles live through scene teardown

    class MeshPenalty(Sofa.Core.ForceFieldVec3d):
        def __init__(self, dofs):
            super().__init__(name="rigid_triangle_contact", mstate=dofs)
            self.z_shift = -0.0001
            self.blocks = np.zeros((len(surface), 3, 3))
            self.weights = args.penalty*areas

        def evaluate(self, positions):
            return contact_response(rigid, positions[surface], self.weights, self.z_shift)

        def addForce(self, mparams, forces, positions, velocity):
            f, self.blocks, _, _ = self.evaluate(positions.array())
            with forces.writeable() as array:
                array[surface] += f

        def addDForce(self, mparams, dforce, dx):
            with dforce.writeable() as array:
                array[surface] += mparams["kFactor"]*np.einsum('nij,nj->ni', self.blocks, dx.array()[surface])

        def addKToMatrix(self, mparams, nNodes, nDofs):
            indices = 3*surface[:, None]+np.arange(3)
            rows = np.broadcast_to(indices[:, :, None], self.blocks.shape).ravel()
            cols = np.broadcast_to(indices[:, None, :], self.blocks.shape).ravel()
            return np.column_stack([rows, cols, (mparams["kFactor"]*self.blocks).ravel()])

    root = Sofa.Core.Node("shaped_press")
    root.gravity = [0, 0, 0]
    root.dt = 0.1  # a solver trigger, not elapsed physical time
    root.addObject("DefaultAnimationLoop")
    pad = root.addChild("pad")
    solver = pad.addObject("NewtonRaphsonSolver", name="newton", maxNbIterationsNewton=80,
        absoluteResidualStoppingThreshold=1e-9, relativeSuccessiveStoppingThreshold=0,
        relativeInitialStoppingThreshold=0, maxNbIterationsLineSearch=20, updateStateWhenDiverged=False)
    pad.addObject("StaticSolver", newtonSolver="@newton")
    pad.addObject("SparseLDLSolver", template="CompressedRowSparseMatrixMat3x3d")
    pad.addObject("TetrahedronSetTopologyContainer", position=rest.tolist(), tetrahedra=tetrahedra.tolist())
    pad.addObject("TetrahedronSetGeometryAlgorithms", template="Vec3d")
    dofs = pad.addObject("MechanicalObject", name="dofs", template="Vec3d", position=rest.tolist())
    pad.addObject("TetrahedronHyperelasticityFEMForceField", materialName="NeoHookean",
                  ParameterSet=[audit.mu, audit.lam])
    pad.addObject("FixedProjectiveConstraint", indices=fixed.tolist())
    contact = MeshPenalty(dofs)
    pad.addObject(contact)
    loading = np.linspace(0, args.peak_depth_mm, args.loading_steps)
    depths = np.r_[-0.1, loading, args.peak_depth_mm, args.peak_depth_mm, loading[-2::-1], -0.05, -0.1]
    records = []
    print("Setup:", args.setup, flush=True)
    print(f"Pad: {len(rest)} vertices, {len(tetrahedra)} tetrahedra; rigid object: {len(rigid.faces)} triangles", flush=True)
    print("Frame | Depth mm | Vertical force mN | Peak pressure kPa | Max overlap um | Residual N", flush=True)
    try:
        Sofa.Simulation.init(root)
        for frame, depth in enumerate(depths):
            contact.z_shift = float(depth)/1000
            start = time.perf_counter()
            Sofa.Simulation.animate(root, root.dt.value)
            duration = time.perf_counter()-start
            status = str(solver.status.value)
            if "converged" not in status.lower() or "diverged" in status.lower():
                raise RuntimeError(f"Frame {frame}, depth {depth}: {status}. No output dataset written.")
            current = dofs.position.array().copy()
            forces, _, distance, normals = contact.evaluate(current)
            external = np.zeros_like(rest)
            external[surface] = forces
            minimum_j, residual, balance, support, stress = audit.check(current, external)
            current_areas = nodal_areas(current, triangles, surface)
            pressure = np.linalg.norm(forces, axis=1)/current_areas
            vertical_traction = forces[:, 2]/areas
            total = forces.sum(axis=0)
            if not np.allclose(np.sum(pressure[:, None]*current_areas[:, None]*normals, axis=0), total, rtol=1e-10, atol=1e-12):
                raise RuntimeError("Pressure-vector integration failed.")
            if np.max(np.abs(current[fixed]-rest[fixed])) > 1e-12:
                raise RuntimeError("Fixed backing moved.")
            records.append(dict(
                depth_mm=float(depth), displacement_m=current-rest, pressure_pa=pressure,
                vertical_traction_reference_pa=vertical_traction, patch_force_xyz_n=forces,
                contact_normal_xyz=normals, signed_distance_m=distance,
                deformed_patch_areas_m2=current_areas, total_force_xyz_n=total,
                backing_reaction_xyz_n=support, von_mises_stress_pa=stress,
                minimum_j=minimum_j, free_residual_n=residual, balance_error_n=balance,
                solve_seconds=duration, solver_status=status,
            ))
            print(f"{frame:5d} | {depth:8.3f} | {total[2]*1000:17.5f} | {pressure.max()/1000:17.5f} | "
                  f"{max(0, -distance.min())*1e6:14.5f} | {residual:.2e}", flush=True)
        if np.linalg.norm(records[-1]["total_force_xyz_n"]) > 1e-7 or np.linalg.norm(records[-1]["displacement_m"], axis=1).max() > 1e-7:
            raise RuntimeError("Release check failed.")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix(".pending.h5")
        with h5py.File(temporary, "w") as out:
            out.attrs["schema_version"] = "shaped_contact_v1"
            out.attrs["description"] = "Quasistatic frictionless nodal triangle-distance penalty contact"
            out.attrs["parameters_json"] = json.dumps({
                "young_modulus_pa": args.stiffness_kpa*1000, "poisson_ratio": args.poisson,
                "penalty_pa_per_m": args.penalty, "source_geometry": str(args.geometry.resolve()),
                "setup": args.setup, "layers": args.layers,
                "source_geometry_sha256": hashlib.sha256(args.geometry.read_bytes()).hexdigest(),
                "penalty_area_definition": "Reference XY-projected tributary area in both setups",
                "pairing": "Same sampled initial vertical gaps within rectangular footprint, same backing; soft thickness changes",
                "pressure_definition": "Contact force magnitude / deformed tributary surface area; nodal estimate",
                "vertical_traction_definition": "Contact force z / reference projected tributary area",
                "mesh_limitations": "Nodal contact; closed oriented non-self-intersecting rigid mesh required. No continuous collision detection.",
            })
            mesh = out.create_group("mesh")
            for key, value in dict(reference_positions_m=rest, tetrahedra=tetrahedra, surface_ids=surface,
                fixed_ids=fixed, surface_triangles=triangles, reference_patch_areas_m2=areas,
                rigid_vertices_at_first_contact_m=rigid.vertices, rigid_triangles=rigid.faces).items():
                mesh.create_dataset(key, data=value)
            inputs = out.create_group("geometry_inputs_at_first_contact")
            for key, value in geometry_inputs.items():
                if key == "channel_names":
                    inputs.create_dataset(key, data=value.tolist(), dtype=h5py.string_dtype())
                else:
                    inputs.create_dataset(key, data=value)
            trajectory = out.create_group("trajectory")
            for key in records[0]:
                if key == "solver_status":
                    trajectory.create_dataset(key, data=[r[key] for r in records], dtype=h5py.string_dtype())
                else:
                    trajectory.create_dataset(key, data=np.asarray([r[key] for r in records]), compression="gzip")
        temporary.replace(args.output)
        print("Saved validated simulation:", args.output, flush=True)
        plot_result(args.output, args.show)
        if args.show_mesh:
            plot_mesh(args.output)
    finally:
        Sofa.Simulation.unload(root)


def plot_mesh(path, show=True):
    """Inspect reference and solved meshes. No SOFA import or simulation needed."""
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Slider
    from matplotlib.patches import Patch
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    with h5py.File(path, "r") as data:
        setup = json.loads(data.attrs["parameters_json"]).get("setup", "shaped-rigid")
        mesh, trajectory = data["mesh"], data["trajectory"]
        rest = mesh["reference_positions_m"][:]*1000
        ids = mesh["surface_ids"][:]
        fixed = mesh["fixed_ids"][:]
        triangles = mesh["surface_triangles"][:]
        rigid = mesh["rigid_vertices_at_first_contact_m"][:]*1000
        rigid_faces = mesh["rigid_triangles"][:]
        displacement = trajectory["displacement_m"][:]*1000
        depth = trajectory["depth_mm"][:]
        forces = trajectory["total_force_xyz_n"][:, 2]*1000
    nx = len(np.unique(rest[ids, 0]))
    ny = len(np.unique(rest[ids, 1]))
    grid = ids.reshape(nx, ny)
    column = int(np.argmin(np.abs(rest[grid[0], 1])))
    row = grid[:, column]
    xy = rest[ids, :2].reshape(nx, ny, 2)/1000
    sampled = sample_geometry(rigid/1000, rigid_faces, xy,
        rest[ids, 2].reshape(nx, ny)/1000,
        np.full((nx, ny), rest[fixed, 2].max()/1000))
    rigid_row = sampled["rigid_surface_z_m"][:, column]*1000
    peak = int(np.argmax(depth))
    fig = plt.figure(figsize=(16, 6))
    reference = fig.add_subplot(131, projection="3d")
    deformed = fig.add_subplot(132, projection="3d")
    section = fig.add_subplot(133)
    xlim = (min(rest[:, 0].min(), rigid[:, 0].min()), max(rest[:, 0].max(), rigid[:, 0].max()))
    ylim = (min(rest[:, 1].min(), rigid[:, 1].min()), max(rest[:, 1].max(), rigid[:, 1].max()))
    low = min(rigid[:, 2].min()+depth.min(), rest[ids, 2].min())-0.15
    high = max(rest[ids, 2].max()+np.max(np.abs(displacement[:, ids, 2])),
               rigid[:, 2].max()+depth.max())+0.25

    def triangle_artist(axis, coordinates, faces, color, alpha=0.7):
        artist = Poly3DCollection(coordinates[faces], facecolor=color,
            edgecolor="#333333", linewidth=0.15, alpha=alpha)
        axis.add_collection3d(artist)
        return artist

    reference.scatter(*rest.T, s=1, color="grey", alpha=0.12, depthshade=False)
    triangle_artist(reference, rest, triangles, "#68b6e2", 0.65)
    triangle_artist(reference, rigid, rigid_faces, "#e9aa50", 0.9)
    fixed_positions = rest[fixed].reshape(nx, ny, 3)
    reference.plot_surface(fixed_positions[..., 0], fixed_positions[..., 1], fixed_positions[..., 2],
                           color="#666666", alpha=0.3)
    reference.set(title="Reference mesh at first contact\nGrey dots: pad volume vertices",
                  xlim=xlim, ylim=ylim, zlim=(low, rest[fixed, 2].max()+0.2),
                  xlabel="x (mm)", ylabel="y (mm)", zlabel="z (mm)")
    reference.set_box_aspect((np.ptp(rest[:, 0]), np.ptp(rest[:, 1]), rest[fixed, 2].max()-low))
    reference.legend(handles=[Patch(facecolor="#68b6e2", label="Soft surface"),
        Patch(facecolor="#e9aa50", label="Rigid object"), Patch(facecolor="#666666", label="Fixed backing")],
        fontsize=8, loc="upper left")

    solved_mesh = triangle_artist(deformed, rest+displacement[peak], triangles, "#68b6e2", 0.65)
    shifted_rigid = rigid.copy()
    shifted_rigid[:, 2] += depth[peak]
    rigid_mesh = triangle_artist(deformed, shifted_rigid, rigid_faces, "#e9aa50", 0.8)
    deformed.set(title="Solved contact region (zoom)\nBacking is above this view",
                 xlim=xlim, ylim=ylim, zlim=(low, high), xlabel="x (mm)", ylabel="y (mm)", zlabel="z (mm)")
    deformed.set_box_aspect((np.ptp(rest[:, 0]), np.ptp(rest[:, 1]), high-low))
    for axis in [reference, deformed]:
        axis.view_init(elev=23, azim=-65)

    section.plot(rest[row, 0], rest[row, 2], '--', color="#777777", label="Original soft surface")
    soft_line, = section.plot([], [], 'o-', color="#267ea8", markersize=3, label="Deformed soft surface")
    rigid_line, = section.plot(rest[row, 0], rigid_row+depth[peak], color="#b57418", label="Rigid surface samples")
    section.set(title="Center material row\nVertical scale magnified", xlabel="x (mm)", ylabel="z (mm)",
                xlim=xlim, ylim=(low, high))
    section.grid(alpha=0.2)
    section.legend(loc="lower left", fontsize=8)

    def update(value):
        frame = int(value)
        current = rest+displacement[frame]
        rigid_positions = rigid.copy()
        rigid_positions[:, 2] += depth[frame]
        solved_mesh.set_verts(current[triangles])
        rigid_mesh.set_verts(rigid_positions[rigid_faces])
        soft_line.set_data(current[row, 0], current[row, 2])
        rigid_line.set_ydata(rigid_row+depth[frame])
        fig.suptitle(f"{setup} | SOFA frame {frame} | depth {depth[frame]:.3f} mm | "
                     f"vertical force {forces[frame]:.3f} mN\n"
                     "Saved equilibrium states; small contact overlap is permitted by the penalty model")
        fig.canvas.draw_idle()

    fig.subplots_adjust(left=.04, right=.98, bottom=.19, top=.80, wspace=.28)
    slider = Slider(fig.add_axes([.22, .06, .56, .035]), "Frame", 0, len(depth)-1, valinit=peak, valstep=1)
    slider.on_changed(update)
    update(peak)
    fig.savefig(Path(path).with_name(Path(path).stem+"_mesh.png"), dpi=150)
    # Retain the widget and callback when callers use this function non-interactively.
    fig._mesh_slider = slider
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_result(path, show):
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Slider
    with h5py.File(path, "r") as data:
        setup = json.loads(data.attrs["parameters_json"]).get("setup", "shaped-rigid")
        rest = data["mesh/reference_positions_m"][:]
        ids = data["mesh/surface_ids"][:]
        depth = data["trajectory/depth_mm"][:]
        pressure = data["trajectory/pressure_pa"][:]/1000
        movement = np.linalg.norm(data["trajectory/displacement_m"][:, ids, :], axis=2)*1000
        force = data["trajectory/total_force_xyz_n"][:, 2]*1000
    selected = int(np.argmax(depth))
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    axes[0].plot(np.arange(len(depth)), force, 'o-')
    indicator = axes[0].axvline(selected, color='red', alpha=0.5)
    axes[0].set(xlabel="Settled frame", ylabel="Vertical reaction force (mN)", title="Loading and release")
    artists = []
    for ax, values, title, label in zip(axes[1:], [pressure, movement],
            ["Contact pressure", "Displacement magnitude"], ["kPa", "mm"]):
        artist = ax.scatter(rest[ids, 0]*1000, rest[ids, 1]*1000, c=values[selected],
                            vmin=0, vmax=max(values.max(), 1e-12), s=50, cmap='viridis')
        ax.set(title=title, xlabel="Reference x (mm)", ylabel="Reference y (mm)", aspect='equal')
        fig.colorbar(artist, ax=ax, label=label)
        artists.append(artist)
    def update(value):
        i = int(value)
        artists[0].set_array(pressure[i])
        artists[1].set_array(movement[i])
        indicator.set_xdata([i, i])
        fig.suptitle(f"SOFA {setup} | depth {depth[i]:.3f} mm | frame {i} | force {force[i]:.3f} mN")
        fig.canvas.draw_idle()
    fig.tight_layout(rect=(0, .12, 1, .9))
    slider = Slider(fig.add_axes([.2, .04, .6, .035]), "Frame", 0, len(depth)-1, valinit=selected, valstep=1)
    slider.on_changed(update)
    update(selected)
    fig.savefig(Path(path).with_suffix('.png'), dpi=150)
    if show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()
