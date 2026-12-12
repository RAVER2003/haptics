"""Phase 5: quasistatic flat-plate pressing and sliding.

Uses:
- NeoHookean soft pad with fixed backing.
- Normal penalty contact.
- Tangential spring with Coulomb sliding.
- Committed friction history updated only after force balance passes.

This is an initial verification scene, not yet a production dataset generator.
"""

from pathlib import Path
import argparse
import csv
import json
import sys
import hashlib
import os
import time

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from phase_4.run_geometry_case import (
    import_sofa,
    make_pad,
    nodal_areas,
    MechanicsAudit,
)
from phase_5.friction_contact import TangentialFriction


DATA_DIR = PROJECT_ROOT / "data" / "phase_5"

SOFA_ROOT = Path(
    r"D:\2026\hand new\.tools\SOFA_v26.06.00_Win64"
)

# First verification mesh. Refine before treating results as training labels.
POINTS = 15
LAYERS = 7
WIDTH_M = 0.012
THICKNESS_M = 0.008

# Numerical contact parameters, not material Young's modulus.
NORMAL_PENALTY_PA_PER_M = 1e9
TANGENTIAL_PENALTY_PA_PER_M = 1e8

# Use one Coulomb coefficient for this first version.
MU = 0.4

MAX_CONTACT_ITERATIONS = 30


def read_protocol(path):
    path = Path(path)

    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    if not rows:
        raise ValueError("Motion protocol is empty.")

    for row in rows:
        row.setdefault("y_offset_mm", 0.0)
        row.setdefault("y_velocity_mm_s", 0.0)
        for key in (
            "time_s",
            "depth_mm",
            "x_offset_mm",
            "depth_rate_mm_s",
            "x_velocity_mm_s",
            "y_offset_mm",
            "y_velocity_mm_s",
        ):
            row[key] = float(row[key])

    times = np.array([row["time_s"] for row in rows])

    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Protocol times must increase.")
    if not np.isfinite([[r[k] for k in ("depth_mm", "x_offset_mm", "y_offset_mm")]
                        for r in rows]).all():
        raise ValueError("Protocol contains nonfinite positions.")

    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mu",
        type=float,
        default=MU,
        help="Single Coulomb friction coefficient.",
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=DATA_DIR / "sliding_protocol.csv",
    )

    parser.add_argument(
        "--settings",
        type=Path,
        default=DATA_DIR / "sliding_settings.json",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DATA_DIR,
    )

    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
    )
    parser.add_argument("--startup-check", action="store_true",
                        help="Initialize SOFA, then exit without solving any frames.")
    parser.add_argument("--checkpoint-every", type=int, default=50)
    args = parser.parse_args()
    if args.checkpoint_every < 1:
        parser.error("--checkpoint-every must be positive")
    if args.run_name is not None and Path(args.run_name).name != args.run_name:
        parser.error("--run-name must be a filename stem")

    if not np.isfinite(args.mu) or args.mu < 0:
        raise ValueError("mu must be finite and nonnegative.")

    protocol = read_protocol(args.protocol)

    settings = json.loads(
        args.settings.read_text(encoding="utf-8")
    )

    young = float(settings["young_modulus_pa"])
    poisson = float(settings["poisson_ratio"])
    if not np.isfinite([young, poisson]).all() or young <= 0 or not -1 < poisson < .5:
        raise ValueError("Invalid material parameters")
    signature = hashlib.sha256()
    for source in (Path(__file__), args.protocol, args.settings,
                   Path(__file__).with_name("friction_contact.py"),
                   PROJECT_ROOT / "src/phase_4/run_geometry_case.py"):
        signature.update(source.read_bytes())
    signature.update(str(args.mu).encode())
    fingerprint = signature.hexdigest()
    checkpoint_tag = args.run_name or f"mu_{args.mu:.3f}".replace(".", "p")
    checkpoint = args.output_dir / f"checkpoint_{checkpoint_tag}.npz"

    axis = np.linspace(-WIDTH_M / 2, WIDTH_M / 2, POINTS)
    x, y = np.meshgrid(axis, axis, indexing="ij")
    xy = np.stack([x, y], axis=-1)

    bottom = np.zeros((POINTS, POINTS))
    thickness = np.full_like(bottom, THICKNESS_M)

    rest, tets, surface, fixed, triangles = make_pad(
        xy,
        bottom,
        thickness,
        LAYERS,
    )

    reference_areas = nodal_areas(rest, triangles, surface)

    audit = MechanicsAudit(
        rest,
        tets,
        fixed,
        young,
        poisson,
    )

    Sofa, dll_handles = import_sofa(SOFA_ROOT)

    class SlidingContact(Sofa.Core.ForceFieldVec3d):
        def __init__(self, dofs):
            super().__init__(
                name="sliding_contact",
                mstate=dofs,
            )

            self.depth_m = 0.0
            self.plate_x_m = 0.0
            self.plate_y_m = 0.0

            self.normal_stiffness = (
                NORMAL_PENALTY_PA_PER_M * reference_areas
            )

            self.friction = TangentialFriction(
                number_of_patches=len(surface),
                stiffness_n_per_m=(
                    TANGENTIAL_PENALTY_PA_PER_M
                    * reference_areas
                ),
                mu=args.mu,
            )

            self.previous_xy = rest[surface, :2].copy()
            self.previous_plate_x_m = 0.0
            self.previous_plate_y_m = 0.0

            # Held fixed during an inner Newton solve.
            self.lagged_normal_force = np.zeros(len(surface))

            self.blocks = np.zeros((len(surface), 3, 3))

        def normal_force(self, positions):
            overlap = self.depth_m - positions[surface, 2]
            return self.normal_stiffness * np.maximum(overlap, 0.0)

        def relative_increment(self, positions):
            increment = (
                positions[surface, :2] - self.previous_xy
            )

            increment[:, 0] -= (
                self.plate_x_m - self.previous_plate_x_m
            )
            increment[:, 1] -= self.plate_y_m - self.previous_plate_y_m

            return increment

        def evaluate(self, positions, normal_for_friction=None):
            normal = self.normal_force(positions)

            if normal_for_friction is None:
                normal_for_friction = self.lagged_normal_force

            result = self.friction.trial(
                normal_for_friction,
                self.relative_increment(positions),
            )

            force = np.zeros((len(surface), 3))
            force[:, :2] = result["force_xy_n"]
            force[:, 2] = normal

            return force, result

        def update_tangent(self, positions):
            """Jacobian with normal friction limits held fixed."""

            self.blocks.fill(0.0)

            normal_active = (
                self.depth_m > positions[surface, 2]
            )

            self.blocks[normal_active, 2, 2] = (
                -self.normal_stiffness[normal_active]
            )

            continuing = (
                (self.lagged_normal_force > 0)
                & self.friction.was_contacting
            )

            elastic_trial = (
                self.friction.elastic_displacement
                + self.relative_increment(positions)
            )

            length = np.linalg.norm(elastic_trial, axis=1)
            stiffness = self.friction.stiffness

            limit = (
                self.friction.mu * self.lagged_normal_force
            )

            slipping = (
                continuing
                & (stiffness * length > limit)
            )

            sticking = continuing & ~slipping

            self.blocks[sticking, 0, 0] = -stiffness[sticking]
            self.blocks[sticking, 1, 1] = -stiffness[sticking]

            indices = np.flatnonzero(slipping)

            if len(indices):
                direction = (
                    elastic_trial[indices]
                    / length[indices, None]
                )

                projection = (
                    np.eye(2)[None, :, :]
                    - direction[:, :, None]
                    * direction[:, None, :]
                )

                self.blocks[indices, :2, :2] = (
                    -(limit[indices] / length[indices])[:, None, None]
                    * projection
                )

        def addForce(self, mparams, forces, positions, velocity):
            current = positions.array()

            force, _ = self.evaluate(current)
            self.update_tangent(current)

            with forces.writeable() as array:
                array[surface] += force

        def addDForce(self, mparams, dforce, dx):
            contribution = np.einsum(
                "nij,nj->ni",
                self.blocks,
                dx.array()[surface],
            )

            with dforce.writeable() as array:
                array[surface] += (
                    mparams["kFactor"] * contribution
                )

        def addKToMatrix(self, mparams, nNodes, nDofs):
            indices = 3 * surface[:, None] + np.arange(3)

            rows = np.broadcast_to(
                indices[:, :, None],
                self.blocks.shape,
            ).ravel()

            columns = np.broadcast_to(
                indices[:, None, :],
                self.blocks.shape,
            ).ravel()

            values = (
                mparams["kFactor"] * self.blocks
            ).ravel()

            return np.column_stack([rows, columns, values])

    root = Sofa.Core.Node("phase_5_sliding")
    root.gravity = [0, 0, 0]

    # Static-solver trigger, not the physical integration timestep.
    root.dt = 0.1

    root.addObject("DefaultAnimationLoop")

    pad = root.addChild("pad")

    solver = pad.addObject(
        "NewtonRaphsonSolver",
        name="newton",
        maxNbIterationsNewton=100,
        absoluteResidualStoppingThreshold=1e-9,
        relativeSuccessiveStoppingThreshold=0,
        relativeInitialStoppingThreshold=0,
        maxNbIterationsLineSearch=20,
        updateStateWhenDiverged=False,
    )

    pad.addObject("StaticSolver", newtonSolver="@newton")

    pad.addObject(
        "SparseLDLSolver",
        template="CompressedRowSparseMatrixMat3x3d",
    )

    pad.addObject(
        "TetrahedronSetTopologyContainer",
        position=rest.tolist(),
        tetrahedra=tets.tolist(),
    )

    pad.addObject(
        "TetrahedronSetGeometryAlgorithms",
        template="Vec3d",
    )

    dofs = pad.addObject(
        "MechanicalObject",
        name="dofs",
        template="Vec3d",
        position=rest.tolist(),
    )

    pad.addObject(
        "TetrahedronHyperelasticityFEMForceField",
        materialName="NeoHookean",
        ParameterSet=[audit.mu, audit.lam],
    )

    pad.addObject(
        "FixedProjectiveConstraint",
        indices=fixed.tolist(),
    )

    contact = SlidingContact(dofs)
    pad.addObject(contact)

    summaries = []
    patch_forces = []
    displacements = []
    pressures = []
    slip_states = []
    slip_increments = []
    elastic_tangential_displacements = []
    friction_dissipation = []
    frame_times = []
    completed_frames = 0
    if checkpoint.exists() and not args.startup_check:
        with np.load(checkpoint, allow_pickle=False) as saved:
            if str(saved["fingerprint"]) != fingerprint:
                raise RuntimeError("Checkpoint inputs/source differ; use a new case folder.")
            summaries = json.loads(str(saved["summaries_json"]))
            for target, name in (
                (patch_forces, "force"), (displacements, "displacement"),
                (pressures, "pressure"), (slip_states, "slipping"),
                (slip_increments, "slip"),
                (elastic_tangential_displacements, "elastic"),
                (friction_dissipation, "dissipation"), (frame_times, "frame_times"),
            ):
                target.extend(saved[name].copy())
        completed_frames = len(summaries)
        if not 0 < completed_frames <= len(protocol):
            raise RuntimeError("Invalid checkpoint frame count")
        print(f"Resuming after {completed_frames} accepted frames", flush=True)

    def save_checkpoint():
        args.output_dir.mkdir(parents=True, exist_ok=True)
        temporary = checkpoint.with_suffix(".pending.npz")
        np.savez_compressed(temporary, fingerprint=fingerprint,
            summaries_json=json.dumps(summaries), force=np.asarray(patch_forces),
            displacement=np.asarray(displacements), pressure=np.asarray(pressures),
            slipping=np.asarray(slip_states), slip=np.asarray(slip_increments),
            elastic=np.asarray(elastic_tangential_displacements),
            dissipation=np.asarray(friction_dissipation), frame_times=np.asarray(frame_times))
        os.replace(temporary, checkpoint)
    print(
        f"Pad: {len(rest)} vertices, {len(tets)} tetrahedra",
        flush=True,
    )
    print(f"Coulomb coefficient: {args.mu}", flush=True)
    print("The separate static/dynamic settings are not used.")
    print("Solving quasistatic commands...", flush=True)

    try:
        Sofa.Simulation.init(root)
        if args.startup_check:
            print("STARTUP_READY: SOFA scene initialized; zero frames solved.", flush=True)
            return
        if completed_frames:
            with dofs.position.writeable() as positions:
                positions[:] = rest + displacements[-1]
            contact.friction.elastic_displacement[:] = elastic_tangential_displacements[-1]
            contact.friction.was_contacting[:] = patch_forces[-1][:, 2] > 0
            contact.previous_xy[:] = (rest + displacements[-1])[surface, :2]
            contact.previous_plate_x_m = protocol[completed_frames - 1]["x_offset_mm"] / 1000
            contact.previous_plate_y_m = protocol[completed_frames - 1]["y_offset_mm"] / 1000

        for frame, command in enumerate(protocol):
            if frame < completed_frames:
                continue
            frame_start = time.perf_counter()
            contact.depth_m = command["depth_mm"] / 1000
            contact.plate_x_m = command["x_offset_mm"] / 1000
            contact.plate_y_m = command["y_offset_mm"] / 1000

            # Start with the normal force at the current configuration.
            contact.lagged_normal_force[:] = contact.normal_force(
                dofs.position.array()
            )

            accepted = False

            # Outer iteration updates the normal-force-dependent
            # friction limit. History stays fixed throughout.
            for iteration in range(MAX_CONTACT_ITERATIONS):
                Sofa.Simulation.animate(root, root.dt.value)

                status = str(solver.status.value).lower()

                if "converged" not in status or "diverged" in status:
                    raise RuntimeError(
                        f"Frame {frame}: Newton solver failed: {status}"
                    )

                current = dofs.position.array().copy()
                actual_normal = contact.normal_force(current)

                # Audit the actual coupled contact law, not merely
                # the lagged approximation used inside Newton.
                force, friction_result = contact.evaluate(
                    current,
                    normal_for_friction=actual_normal,
                )

                external = np.zeros_like(rest)
                external[surface] = force

                try:
                    audit_values = audit.check(current, external)
                except RuntimeError as error:
                    if not str(error).startswith("Force audit failed"):
                        raise

                    contact.lagged_normal_force[:] = (
                        0.5 * contact.lagged_normal_force
                        + 0.5 * actual_normal
                    )
                    continue

                accepted = True
                break

            if not accepted:
                raise RuntimeError(
                    f"Frame {frame}: coupled friction did not converge. "
                    "No result dataset written."
                )

            minimum_j, residual, balance, support, stress = audit_values

            if np.max(np.abs(current[fixed] - rest[fixed])) > 1e-12:
                raise RuntimeError("Fixed backing moved.")

            tangential_magnitude = np.linalg.norm(
                force[:, :2],
                axis=1,
            )

            if np.any(
                tangential_magnitude
                > args.mu * actual_normal + 1e-10
            ):
                raise RuntimeError("Coulomb force limit violated.")

            current_areas = nodal_areas(
                current,
                triangles,
                surface,
            )

            # Normal pressure excludes the tangential force.
            normal_pressure = actual_normal / current_areas
            total_force = force.sum(axis=0)
            slip_increment = friction_result["slip_increment_m"].copy()
            slip_magnitude = np.linalg.norm(slip_increment, axis=1)

            dissipation = friction_result["dissipated_energy_j"].copy()

            if np.any(dissipation < -1e-12):
                raise RuntimeError("Negative frictional sliding dissipation.")

            # Diagnostic threshold only: 0.001 micrometres per accepted step.
            # This is not a calibrated physical stick/slip threshold.
            slip_reporting_threshold_m = 1e-9

            meaningful_slip_count = int(
                np.count_nonzero(slip_magnitude > slip_reporting_threshold_m)
            )
            summaries.append({
                "time_s": command["time_s"],
                "stage": command["stage"],
                "depth_mm": command["depth_mm"],
                "x_offset_mm": command["x_offset_mm"],
                "y_offset_mm": command["y_offset_mm"],
                "force_x_n": total_force[0],
                "force_y_n": total_force[1],
                "force_z_n": total_force[2],
                "slipping_patches": int(
                    friction_result["slipping"].sum()
                ),
                "contacting_patches": int(
                    friction_result["contacting"].sum()
                ),
                "minimum_j": minimum_j,
                "free_residual_n": residual,
                "balance_error_n": balance,
                "contact_iterations": iteration + 1,
                "max_slip_increment_um": float(slip_magnitude.max() * 1e6),
                "patches_slipping_above_1nm": meaningful_slip_count,
                "sliding_dissipation_j": float(dissipation.sum()),
            })

            patch_forces.append(force.copy())
            displacements.append(current - rest)
            pressures.append(normal_pressure)
            slip_states.append(
                friction_result["slipping"].copy()
            )
            slip_increments.append(slip_increment)

            elastic_tangential_displacements.append(
                friction_result["elastic_displacement_m"].copy()
            )

            friction_dissipation.append(dissipation)
            # Commit only AFTER all checks have passed.
            contact.friction.commit(friction_result)
            contact.previous_xy[:] = current[surface, :2]
            contact.previous_plate_x_m = contact.plate_x_m
            contact.previous_plate_y_m = contact.plate_y_m
            contact.lagged_normal_force[:] = actual_normal
            frame_times.append(time.perf_counter() - frame_start)
            if (frame + 1) % args.checkpoint_every == 0 or frame == len(protocol) - 1:
                save_checkpoint()

            if frame % 25 == 0 or frame == len(protocol) - 1:
                remaining_minutes = (len(protocol)-frame-1) * float(np.mean(frame_times[-25:])) / 60
                print(
                    f"{frame:4d}/{len(protocol)-1} "
                    f"{command['stage']:14s} "
                    f"Fx={total_force[0]*1000:9.3f} mN "
                    f"Fy={total_force[1]*1000:9.3f} mN "
                    f"Fz={total_force[2]*1000:9.3f} mN "
                    f"slip={friction_result['slipping'].sum():3d} "
                    f"estimated remaining={remaining_minutes:.1f} min",
                    flush=True,
                )

        if np.linalg.norm(patch_forces[-1]) > 1e-7:
            raise RuntimeError("Contact force remains after release.")

        if (
            np.linalg.norm(displacements[-1], axis=1).max()
            > 1e-7
        ):
            raise RuntimeError("Pad did not recover after release.")

        args.output_dir.mkdir(parents=True, exist_ok=True)

        suffix = (
            args.run_name
            if args.run_name is not None
            else f"mu_{args.mu:.3f}".replace(".", "p")
        )

        csv_path = args.output_dir / f"sliding_{suffix}.csv"
        npz_path = args.output_dir / f"sliding_{suffix}.npz"

        pending_csv = csv_path.with_suffix(".pending.csv")
        pending_npz = npz_path.with_suffix(".pending.npz")
        with pending_csv.open(
            "w", newline="", encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=list(summaries[0]),
            )
            writer.writeheader()
            writer.writerows(summaries)

        np.savez_compressed(
            pending_npz,
            schema_version="phase5_sliding_v2",
            fingerprint=fingerprint,
            young_modulus_pa=young,
            poisson_ratio=poisson,
            frame_solve_seconds=np.asarray(frame_times),
            time_s=np.array([r["time_s"] for r in summaries]),
            depth_mm=np.array([r["depth_mm"] for r in summaries]),
            x_offset_mm=np.array(
                [r["x_offset_mm"] for r in summaries]
            ),
            stage=np.array([r["stage"] for r in summaries]),
            y_offset_mm=np.array([r["y_offset_mm"] for r in summaries]),
            depth_rate_mm_s=np.array([r["depth_rate_mm_s"] for r in protocol]),
            x_velocity_mm_s=np.array([r["x_velocity_mm_s"] for r in protocol]),
            y_velocity_mm_s=np.array([r["y_velocity_mm_s"] for r in protocol]),
            reference_positions_m=rest,
            tetrahedra=tets,
            surface_ids=surface,
            surface_triangles=triangles,
            fixed_ids=fixed,
            reference_patch_areas_m2=reference_areas,
            displacement_m=np.asarray(displacements),
            patch_force_xyz_n=np.asarray(patch_forces),
            normal_pressure_pa=np.asarray(pressures),
            slipping=np.asarray(slip_states),
            mu=args.mu,
            normal_penalty_pa_per_m=NORMAL_PENALTY_PA_PER_M,
            tangential_penalty_pa_per_m=TANGENTIAL_PENALTY_PA_PER_M,
            slip_increment_xy_m=np.asarray(slip_increments),
            elastic_tangential_displacement_xy_m=np.asarray(
                elastic_tangential_displacements
            ),
            sliding_dissipation_j=np.asarray(friction_dissipation),
        )
        os.replace(pending_csv, csv_path)
        os.replace(pending_npz, npz_path)

        print(f"\nSaved: {csv_path}")
        print(f"Saved: {npz_path}")
        print("All accepted frames passed the force audit.")
        print("\nSlip during holds")

        for stage in ("hold", "hold_right", "hold_returned"):
            selected = [
                row for row in summaries
                if row["stage"] == stage
            ]

            if not selected:
                continue

            maximum_slip_um = max(
                row["max_slip_increment_um"] for row in selected
            )

            maximum_count = max(
                row["patches_slipping_above_1nm"] for row in selected
            )

            print(
                f"{stage:14s} "
                f"largest patch slip per step = {maximum_slip_um:.8f} um; "
                f"maximum patches above 1 nm = {maximum_count}"
            )

        print(
            "Total sliding dissipation:",
            f"{np.asarray(friction_dissipation).sum():.8e} J",
        )

    finally:
        Sofa.Simulation.unload(root)


if __name__ == "__main__":
    main()
