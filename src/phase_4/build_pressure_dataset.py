"""Pair geometry channels with SOFA maps. No fitting and no test-set tuning."""
from pathlib import Path
import hashlib
import json

import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FOLDER = ROOT/"data/geometry_dataset/batch"


def build(split):
    table = pd.read_csv(FOLDER/f"{split}.csv")
    if table.empty or table.duplicated(["source_file", "frame"]).any():
        raise ValueError("Empty manifest or duplicated frames.")
    inputs, materials, pressures, tractions, forces, timings = [None]*len(table), [None]*len(table), [None]*len(table), [None]*len(table), [None]*len(table), [None]*len(table)
    geometry_fingerprints = {}
    common_areas = common_xy = names = None
    for filename, rows in table.groupby("source_file", sort=False):
        with h5py.File(ROOT/filename, "r") as f:
            params = json.loads(f.attrs["parameters_json"])
            geo, t, mesh = f["geometry_inputs_at_first_contact"], f["trajectory"], f["mesh"]
            base = geo["channels"][:]
            these_names = geo["channel_names"].asstr()[:]
            expected = ["soft_surface_z_m", "rigid_surface_z_m", "initial_gap_m", "soft_thickness_m", "rigid_coverage_mask"]
            if list(these_names) != expected:
                raise ValueError("Unexpected input channel order.")
            mask = geo["rigid_coverage_mask"][:].astype(bool)
            xy = geo["pad_xy_m"][:]
            areas = mesh["reference_patch_areas_m2"][:]
            if common_areas is None:
                common_areas, common_xy, names = areas, xy, these_names
            elif not (np.allclose(areas, common_areas, atol=1e-16, rtol=1e-10)
                      and np.allclose(xy, common_xy, atol=1e-12, rtol=0)):
                raise ValueError("This first predictor requires a common reference grid.")
            fingerprint = hashlib.sha256(base.tobytes()).hexdigest()
            geometry_fingerprints[filename] = fingerprint
            for index, row in rows.iterrows():
                frame = int(row.frame)
                depth = float(t["depth_mm"][frame])
                if params["setup"] != row.setup or not np.isclose(depth, row.depth_mm):
                    raise ValueError("Manifest and simulation disagree.")
                status = t["solver_status"].asstr()[frame].lower()
                if "converged" not in status or "diverged" in status:
                    raise ValueError("Unconverged training frame.")
                force = float(t["total_force_xyz_n"][frame, 2])
                tolerance = max(1e-7, np.linalg.norm(t["total_force_xyz_n"][frame])*1e-5)
                if t["minimum_j"][frame] <= 0 or t["free_residual_n"][frame] > tolerance:
                    raise ValueError("Mechanical checks failed.")
                channels = base.copy()
                channels[1] = np.where(mask, geo["rigid_surface_z_m"][:] + depth/1000, 0)
                channels[2] = np.where(mask, geo["initial_gap_m"][:] - depth/1000, 0)
                p = t["pressure_pa"][frame]
                traction = t["vertical_traction_reference_pa"][frame]
                if not np.allclose(traction @ areas, force, atol=1e-12, rtol=1e-9):
                    raise ValueError("Vertical force integration mismatch.")
                if np.min(p) < 0 or np.min(traction) < -1e-8 or force <= 0:
                    raise ValueError("Expected upward, positive-loading contacts.")
                inputs[index] = channels
                materials[index] = [params["young_modulus_pa"], params["poisson_ratio"]]
                pressures[index], tractions[index], forces[index] = p, traction, force
                timings[index] = float(t["solve_seconds"][frame])
    result = dict(
        geometry_channels=np.asarray(inputs), material=np.asarray(materials),
        pressure_pa=np.asarray(pressures), vertical_traction_pa=np.asarray(tractions),
        vertical_force_n=np.asarray(forces), reference_areas_m2=common_areas,
        pad_xy_m=common_xy, channel_names=np.asarray(names, dtype=str),
        depth_mm=table.depth_mm.to_numpy(float), shape_id=table.shape_id.to_numpy(str),
        setup=table.setup.to_numpy(str), family=table.family.to_numpy(str),
        source_file=table.source_file.to_numpy(str), frame=table.frame.to_numpy(int),
        sofa_solve_seconds=np.asarray(timings),
    )
    for key in ["geometry_channels", "material", "pressure_pa", "vertical_traction_pa"]:
        if not np.isfinite(result[key]).all():
            raise ValueError(f"Nonfinite values in {key}")
    return result, set(geometry_fingerprints.values())


def main():
    train, train_shapes = build("train")
    test, test_shapes = build("test")
    if train_shapes & test_shapes or set(train["source_file"]) & set(test["source_file"]):
        raise ValueError("Training/test geometry or trajectory overlap.")
    for split, data in [("train", train), ("test", test)]:
        destination = FOLDER/f"{split}_pressure.npz"
        np.savez_compressed(destination, **data)
        print(f"{split}: input {data['geometry_channels'].shape}, pressure {data['pressure_pa'].shape}")
        print("Saved:", destination)
    print("No model trained. Test cases remain separate.")


if __name__ == "__main__":
    main()
