"""Generate bounded shape-family data; whole geometries define train/test splits."""
from pathlib import Path
import argparse
import json
import subprocess
import sys
import csv

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from phase_4.build_geometry_inputs import demo_mesh


def shape_mesh(family, width_mm, height_mm, spacing_mm):
    vertices, faces = demo_mesh()
    count = len(vertices)//2
    x, y = vertices[:count, 0]*1000, vertices[:count, 1]*1000
    s = width_mm
    if family == "round":
        z = np.exp(-(x*x+y*y)/(2*s*s))
    elif family == "oval":
        z = np.exp(-((x/(1.5*s))**2+(y/s)**2)/2)
    elif family == "two_bumps":
        z = (np.exp(-((x-spacing_mm/2)**2+y*y)/(2*s*s))
             + np.exp(-((x+spacing_mm/2)**2+y*y)/(2*s*s)))
    elif family == "ridge":
        z = np.exp(-y*y/(2*s*s))
    else:
        raise ValueError(family)
    z = height_mm*(z/z.max()-1)/1000
    vertices[:count, 2] = z
    vertices[count:, 2] = z.min()-0.001
    return vertices, faces


def cases():
    # Dimensions are held out, not entire shape families. These tests measure
    # interpolation within four families, NOT arbitrary-shape generalization.
    variants = {
        "train": [(1.15, 0.55, 3.5), (1.55, 0.75, 4.5)],
        "test": [(1.35, 0.65, 4.0)],
    }
    for split, settings in variants.items():
        for family in ["round", "oval", "two_bumps", "ridge"]:
            for index, (width, height, spacing) in enumerate(settings):
                yield split, f"{split}_{family}_{index}", dict(
                    family=family, width_mm=width, height_mm=height,
                    spacing_mm=spacing,
                )


def run(script, *arguments):
    subprocess.run([sys.executable, str(ROOT/"src/phase_4"/script),
                    *map(str, arguments)], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, help="Process only this many shape cases for a smoke test")
    parser.add_argument("--prepare-only", action="store_true", help="Build geometry files without running SOFA")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    folder = ROOT/"data/geometry_dataset/batch"
    folder.mkdir(parents=True, exist_ok=True)
    planned = list(cases())
    if args.limit:
        planned = planned[:args.limit]
    print(f"{len(planned)} shapes, {2*len(planned)} simulations if all are missing", flush=True)
    rows = {"train": [], "test": []}
    for split, shape_id, spec in planned:
        case_folder = folder/shape_id
        case_folder.mkdir(exist_ok=True)
        mesh_file = case_folder/"rigid_mesh.npz"
        geometry_file = case_folder/"geometry_inputs.npz"
        config_file = case_folder/"case.json"
        config = dict(shape=spec, points=19, layers=9, width_mm=12,
                      thickness_mm=8, stiffness_kpa=40, poisson=0.35,
                      peak_depth_mm=0.25, loading_steps=11, penalty=1e9)
        if config_file.exists():
            if json.loads(config_file.read_text()) != config:
                raise RuntimeError(f"Settings changed for {shape_id}; use a new case ID.")
        else:
            config_file.write_text(json.dumps(config, indent=2), encoding="utf-8")
        if not geometry_file.exists():
            vertices, triangles = shape_mesh(**spec)
            np.savez_compressed(mesh_file, vertices=vertices, triangles=triangles)
            run("build_geometry_inputs.py", "--mesh", mesh_file, "--mesh-units", "m",
                "--depth-mm", 0, "--output", geometry_file)
        for setup in ["shaped-rigid", "shaped-soft"]:
            output = case_folder/f"{setup}.h5"
            print(f"\n{shape_id}: {setup}", flush=True)
            if args.prepare_only:
                continue
            if not output.exists():
                run("run_geometry_case.py", "--geometry", geometry_file,
                    "--setup", setup, "--output", output)
            with h5py.File(output, "r") as f:
                params = json.loads(f.attrs["parameters_json"])
                if params.get("setup") != setup:
                    raise ValueError(f"Wrong setup in {output}")
                t = f["trajectory"]
                depths = t["depth_mm"][:]
                peak = int(np.argmax(depths))
                selected = np.flatnonzero(depths[:peak+1] > 0)
                if len(selected) != 10 or not np.allclose(depths[selected], np.linspace(.025, .25, 10)):
                    raise ValueError(f"Unexpected loading schedule in {output}")
                for frame in selected:
                    status = t["solver_status"].asstr()[frame].lower()
                    if "converged" not in status or "diverged" in status:
                        raise ValueError(f"Invalid solver status in {output}")
                    rows[split].append(dict(
                        shape_id=shape_id, setup=setup, family=spec["family"],
                        depth_mm=float(depths[frame]), frame=int(frame),
                        vertical_force_n=float(t["total_force_xyz_n"][frame, 2]),
                        source_file=output.relative_to(ROOT).as_posix(),
                        geometry_file=geometry_file.relative_to(ROOT).as_posix(),
                    ))
    if not args.prepare_only:
        # Partial trials never overwrite the full training/test manifests.
        suffix = "_partial" if args.limit else ""
        for split, records in rows.items():
            if records:
                path = folder/f"{split}{suffix}.csv"
                with path.open("w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=list(records[0]))
                    writer.writeheader()
                    writer.writerows(records)
                print(f"Saved {path}: {len(records)} rows")
    print("Finished. No learned model has been trained.")


if __name__ == "__main__":
    main()
