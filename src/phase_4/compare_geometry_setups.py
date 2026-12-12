"""Compare two SOFA setups. Differences here are not learned-model errors."""
from pathlib import Path
import argparse
import json
import sys

import h5py
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from phase_4.build_geometry_inputs import sample_geometry


def read_case(path, expected_setup):
    with h5py.File(path, "r") as f:
        if f.attrs.get("schema_version") != "shaped_contact_v1":
            raise ValueError(f"Unsupported results schema: {path}")
        params = json.loads(f.attrs["parameters_json"])
        # Original phase-4 output predates the setup field and was shaped-rigid.
        if params.get("setup", "shaped-rigid") != expected_setup:
            raise ValueError(f"Wrong setup in {path}")
        mesh = {k: f["mesh"][k][:] for k in f["mesh"]}
        t = f["trajectory"]
        result = {k: t[k][:] for k in ["depth_mm", "pressure_pa", "vertical_traction_reference_pa",
            "total_force_xyz_n", "displacement_m", "free_residual_n", "minimum_j"]}
    result.update(mesh=mesh, params=params, path=str(path.resolve()))
    rest = mesh["reference_positions_m"]
    ids = mesh["surface_ids"]
    xy = rest[ids, :2]
    nx, ny = len(np.unique(xy[:, 0])), len(np.unique(xy[:, 1]))
    if nx*ny != len(ids) or len(rest) % len(ids):
        raise ValueError("Expected the structured tutorial mesh.")
    layers = len(rest)//len(ids)
    backing = rest.reshape(nx, ny, layers, 3)[:, :, -1, 2]
    result["geometry"] = sample_geometry(
        mesh["rigid_vertices_at_first_contact_m"], mesh["rigid_triangles"],
        xy.reshape(nx, ny, 2), rest[ids, 2].reshape(nx, ny), backing)
    areas = mesh["reference_patch_areas_m2"]
    integrated = result["vertical_traction_reference_pa"] @ areas
    if not np.allclose(integrated, result["total_force_xyz_n"][:, 2], atol=1e-12, rtol=1e-10):
        raise ValueError(f"Force integration failed for {path}.")
    return result


def compare(rigid_path, soft_path):
    rigid = read_case(rigid_path, "shaped-rigid")
    soft = read_case(soft_path, "shaped-soft")
    for key in ["young_modulus_pa", "poisson_ratio", "penalty_pa_per_m"]:
        if rigid["params"][key] != soft["params"][key]:
            raise ValueError(f"Material/contact parameter differs: {key}")
    if not np.array_equal(rigid["depth_mm"], soft["depth_mm"]):
        raise ValueError("Loading schedules differ. Rerun both with matching depths/steps.")
    for key in ["tetrahedra", "surface_ids", "fixed_ids"]:
        if not np.array_equal(rigid["mesh"][key], soft["mesh"][key]):
            raise ValueError(f"Pad connectivity differs: {key}")
    a, b = rigid["geometry"], soft["geometry"]
    if not np.array_equal(a["rigid_coverage_mask"], b["rigid_coverage_mask"]):
        raise ValueError("Initial rigid coverage differs.")
    for key in ["pad_xy_m", "initial_gap_m"]:
        if not np.allclose(a[key], b[key], atol=1e-12, rtol=0, equal_nan=True):
            raise ValueError(f"Paired geometry mismatch: {key}")
    fixed = rigid["mesh"]["fixed_ids"]
    if not np.allclose(rigid["mesh"]["reference_positions_m"][fixed],
                       soft["mesh"]["reference_positions_m"][fixed], atol=1e-12, rtol=0):
        raise ValueError("Backing positions differ.")
    areas = rigid["mesh"]["reference_patch_areas_m2"]
    if not np.allclose(areas, soft["mesh"]["reference_patch_areas_m2"], atol=1e-16, rtol=1e-10):
        raise ValueError("Reference projected patch areas differ.")

    peak = int(np.argmax(rigid["depth_mm"]))
    loading = np.flatnonzero(rigid["depth_mm"][:peak+1] > 0)
    if len(loading) == 0:
        raise ValueError("No positive loading frames.")
    rt = rigid["vertical_traction_reference_pa"][loading]
    st = soft["vertical_traction_reference_pa"][loading]
    numerator = np.sum((st-rt)**2*areas[None, :])
    denominator = np.sum(rt**2*areas[None, :])
    pooled_difference = 100*np.sqrt(numerator/denominator) if denominator > 0 else None
    records = []
    for frame in loading:
        rforce = float(rigid["total_force_xyz_n"][frame, 2])
        sforce = float(soft["total_force_xyz_n"][frame, 2])
        rmap, smap = (case["vertical_traction_reference_pa"][frame] for case in (rigid, soft))
        reference_norm = np.sum(areas*rmap**2)
        records.append({
            "depth_mm": float(rigid["depth_mm"][frame]),
            "shaped_rigid_force_mn": rforce*1000,
            "shaped_soft_force_mn": sforce*1000,
            "force_difference_pct_relative_to_shaped_rigid": 100*abs(sforce-rforce)/abs(rforce) if rforce != 0 else None,
            "vertical_traction_difference_pct_relative_to_shaped_rigid":
                100*np.sqrt(np.sum(areas*(smap-rmap)**2)/reference_norm) if reference_norm > 0 else None,
        })
    summary = {
        "interpretation": "Physical setup difference, not prediction error. Shaped-rigid is the denominator.",
        "matched": "Reference XY grid, tetrahedral connectivity, initial sampled gaps, rigid footprint, fixed backing, material, penalty and loading schedule",
        "not_matched": "Soft-body surface geometry, local thickness and volume, and contact normals intentionally differ",
        "rigid_case": rigid["path"], "soft_case": soft["path"],
        "pooled_vertical_traction_difference_pct": pooled_difference,
        "positive_loading_frames": records,
    }
    return rigid, soft, peak, summary


def main():
    folder = PROJECT_ROOT/"data/geometry_dataset"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rigid", type=Path, default=folder/"shaped_press.h5")
    parser.add_argument("--soft", type=Path, default=folder/"soft_shaped_press.h5")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT/"models/phase_4")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    rigid, soft, peak, summary = compare(args.rigid, args.soft)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = args.output_dir/"setup_comparison.json"
    report.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print("Matched initial gaps, footprint, mesh connectivity, backing, material and pressing schedule.")
    print("These are differences between physical setups, NOT model errors.\n")
    print("Depth mm | Shaped rigid mN | Shaped soft mN | Force difference %")
    for row in summary["positive_loading_frames"]:
        difference = row["force_difference_pct_relative_to_shaped_rigid"]
        print(f"{row['depth_mm']:8.3f} | {row['shaped_rigid_force_mn']:15.5f} | "
              f"{row['shaped_soft_force_mn']:14.5f} | {str(None) if difference is None else f'{difference:.3f}'}")
    print("\nPooled vertical-traction difference (%):", summary["pooled_vertical_traction_difference_pct"])
    print("Saved:", report)

    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
    pmax = max(rigid["pressure_pa"][peak].max(), soft["pressure_pa"][peak].max())/1000
    xy = rigid["geometry"]["pad_xy_m"].reshape(-1, 2)*1000
    for ax, case, title in zip(axes[0], [rigid, soft],
            ["Shaped rigid object / flat soft pad", "Flat rigid plate / shaped soft pad"]):
        points = ax.scatter(xy[:, 0], xy[:, 1], c=case["pressure_pa"][peak]/1000,
                            s=55, vmin=0, vmax=max(pmax, 1e-12), cmap="viridis")
        ax.set(title=title, xlabel="Reference x (mm)", ylabel="Reference y (mm)", aspect="equal")
        fig.colorbar(points, ax=ax, label="Nodal normal-pressure estimate (kPa)")
    for case, name in [(rigid, "Shaped rigid"), (soft, "Shaped soft")]:
        axes[1, 0].plot(case["depth_mm"][1:peak+1], case["total_force_xyz_n"][1:peak+1, 2]*1000, 'o-', label=name)
    axes[1, 0].set(title="Loading branch", xlabel="Pressing depth (mm)", ylabel="Vertical force (mN)")
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=.2)
    delta = (soft["vertical_traction_reference_pa"][peak]-rigid["vertical_traction_reference_pa"][peak])/1000
    limit = max(float(np.max(np.abs(delta))), 1e-12)
    points = axes[1, 1].scatter(xy[:, 0], xy[:, 1], c=delta, cmap="coolwarm", vmin=-limit, vmax=limit, s=55)
    axes[1, 1].set(title="Vertical traction: shaped soft minus shaped rigid",
                  xlabel="Reference x (mm)", ylabel="Reference y (mm)", aspect="equal")
    fig.colorbar(points, ax=axes[1, 1], label="Difference on reference area (kPa)")
    fig.suptitle(f"Two SOFA references at {rigid['depth_mm'][peak]:.3f} mm - physical difference, not prediction error")
    fig.savefig(args.output_dir/"setup_comparison.png", dpi=150)
    if args.show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()
