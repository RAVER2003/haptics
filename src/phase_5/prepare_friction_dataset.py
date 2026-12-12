"""Verify the completed batch and package whole trajectories for learning.

No simulation or training. Run after generation_status/status says complete.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = ROOT / "data/phase_5/dataset_v2"
DEFAULT_OUTPUT = ROOT / "data/phase_5/learning_dataset"
SPLITS = ("train", "validation", "test", "control")


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def verify_complete(source):
    status_path = source / "status.json"
    if not status_path.exists():
        raise RuntimeError("No complete-batch status.json. Finish the full generator first.")
    status = json.loads(status_path.read_text())
    plan = json.loads((source / "plan.json").read_text())
    if (not status.get("finished") or not status.get("complete")
            or status.get("failures")
            or status.get("successful") != len(plan["cases"])
            or status.get("planned") != len(plan["cases"])):
        raise RuntimeError("Dataset generation is incomplete or has failures. No learning dataset written.")
    ids = [c["trajectory_id"] for c in plan["cases"]]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate trajectory IDs in plan.")
    if {c["split"] for c in plan["cases"]} != set(SPLITS):
        raise ValueError("Expected train, validation, test and control in the full plan.")
    return plan


def read_case(source, case, source_hashes):
    folder = source / case["trajectory_id"]
    spec = json.loads((folder / "case.json").read_text())
    receipt = json.loads((folder / "complete.json").read_text())
    for key, value in case.items():
        if spec.get(key) != value or receipt["record"].get(key) != value:
            raise ValueError(f"Case/receipt/plan disagree: {folder.name}, {key}")
    if spec["source_sha256"] != source_hashes:
        raise ValueError(f"Mixed simulation source versions in {folder.name}")
    for name in ("sliding_result.npz", "sliding_result.csv", "regional_targets.npz"):
        if digest(folder / name) != receipt["output_sha256"][name]:
            raise ValueError(f"Changed or incomplete output: {folder / name}")
    with np.load(folder / "regional_targets.npz", allow_pickle=False) as f:
        d = {k: f[k] for k in f.files}
    if str(d["schema_version"]) != "phase5_regions_v2":
        raise ValueError("Unsupported regional target schema")
    n = len(d["time_s"])
    expected_shapes = {"command_mm": (n, 3), "command_increment_mm": (n, 3),
                       "traction_xyz_pa": (n, 36, 3), "total_force_xyz_n": (n, 3)}
    for name, shape in expected_shapes.items():
        if d[name].shape != shape or not np.isfinite(d[name]).all():
            raise ValueError(f"Invalid {name} in {folder.name}")
    if not np.isfinite(d["time_s"]).all() or np.any(np.diff(d["time_s"]) <= 0):
        raise ValueError("Invalid times")
    if (n < 2 or d["stage"].shape != (n,) or d["region_areas_m2"].shape != (36,)
            or not np.isfinite(d["region_areas_m2"]).all()
            or np.any(d["region_areas_m2"] <= 0)):
        raise ValueError("Invalid stages/areas")
    if not np.isclose(float(d["mu"]), case["mu"]):
        raise ValueError("Friction coefficient mismatch")
    np.testing.assert_allclose(d["command_mm"][0], 0, atol=1e-12)
    np.testing.assert_allclose(d["command_mm"][-1], [-.1, 0, 0], atol=1e-10)
    increments = np.vstack([np.zeros((1, 3)), np.diff(d["command_mm"], axis=0)])
    np.testing.assert_allclose(d["command_increment_mm"], increments, atol=1e-10)
    np.testing.assert_allclose(
        (d["traction_xyz_pa"] * d["region_areas_m2"][None, :, None]).sum(axis=1),
        d["total_force_xyz_n"], rtol=1e-8, atol=1e-11)
    if np.min(d["traction_xyz_pa"][:, :, 2]) < -1e-7:
        raise ValueError("Negative normal traction")
    if np.any(np.linalg.norm(d["traction_xyz_pa"][:, :, :2], axis=2)
              > case["mu"] * d["traction_xyz_pa"][:, :, 2] + 1e-5):
        raise ValueError("Coulomb bound violated")
    with (folder / "sliding_result.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != n or n != receipt["record"]["frames"]:
        raise ValueError("Frame counts disagree")
    force = np.array([[float(row[f"force_{a}_n"]) for a in "xyz"] for row in rows])
    np.testing.assert_allclose(force, d["total_force_xyz_n"], atol=1e-11, rtol=1e-8)
    # Stage-balanced weights sum to one WITHIN each trajectory.
    # They affect the loss only and are never a model input.
    stages, counts = np.unique(d["stage"], return_counts=True)
    weights = np.zeros(n)
    for stage, count in zip(stages, counts):
        weights[d["stage"] == stage] = 1 / (len(stages) * count)
    d["frame_weight"] = weights
    # Fingerprint ignores filenames and split, to detect exact duplicate sequences.
    fingerprint = hashlib.sha256(d["command_mm"].astype("<f8").tobytes()
                                  + np.float64(case["mu"]).tobytes()).hexdigest()
    return d, receipt["record"].get("review_flags", ""), fingerprint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--accept-review-flags", action="store_true",
                        help="Explicitly accept generation review flags after inspecting those runs.")
    args = parser.parse_args()
    source = args.source.resolve()
    plan = verify_complete(source)
    packaged = {}
    flags = []
    fingerprints = set()
    common_areas = common_x = common_y = None
    for split in SPLITS:
        cases = sorted([c for c in plan["cases"] if c["split"] == split], key=lambda c: c["trajectory_id"])
        with (source / f"{split}.csv").open(newline="", encoding="utf-8") as f:
            manifest = list(csv.DictReader(f))
        if sorted(r["trajectory_id"] for r in manifest) != [c["trajectory_id"] for c in cases]:
            raise ValueError(f"{split} manifest does not match the full plan")
        arrays = []
        for case in cases:
            d, flag, fingerprint = read_case(source, case, plan["source_sha256"])
            if fingerprint in fingerprints:
                raise ValueError("Duplicate trajectory, possibly across splits")
            fingerprints.add(fingerprint)
            if flag:
                flags.append({"trajectory_id": case["trajectory_id"], "flags": flag})
            if common_areas is None:
                common_areas, common_x, common_y = d["region_areas_m2"], d["x_edges_m"], d["y_edges_m"]
            for actual, expected in ((d["region_areas_m2"], common_areas),
                                     (d["x_edges_m"], common_x), (d["y_edges_m"], common_y)):
                np.testing.assert_allclose(actual, expected, atol=1e-14, rtol=1e-10)
            arrays.append(d)
        offsets = np.r_[0, np.cumsum([len(d["time_s"]) for d in arrays])]
        result = {key: np.concatenate([d[key] for d in arrays]) for key in
                  ("time_s", "stage", "command_mm", "command_increment_mm", "traction_xyz_pa",
                   "total_force_xyz_n", "frame_weight")}
        result.update(offsets=offsets, trajectory_id=np.array([c["trajectory_id"] for c in cases]),
                      mu=np.array([c["mu"] for c in cases]), profile=np.array([c["profile"] for c in cases]),
                      region_areas_m2=common_areas, x_edges_m=common_x, y_edges_m=common_y,
                      schema_version="phase5_sequences_v1")
        packaged[split] = result
        print(f"Verified {split}: {len(cases)} trajectories, {offsets[-1]} frames", flush=True)
    if flags and not args.accept_review_flags:
        raise RuntimeError(f"Generation flags need review: {flags}. No new learning files written.")
    # Write only after all splits pass. Metadata is the final completion marker.
    args.output.mkdir(parents=True, exist_ok=True)
    file_hashes = {}
    for split, result in packaged.items():
        path = args.output / f"{split}.npz"
        temp = path.with_suffix(".pending.npz")
        np.savez_compressed(temp, **result)
        os.replace(temp, path)
        file_hashes[split] = digest(path)
    metadata = dict(schema_version="phase5_sequences_v1", source=str(source),
        plan_sha256=digest(source / "plan.json"), files_sha256=file_hashes, review_flags=flags,
        scope="Fixed flat pad/plate and material; rate-independent friction; whole-trajectory splits",
        target="6x6x3 regional traction (force per reference area), ordered tx,ty,tz",
        inputs="command depth/x/y, their increments, mu; no force/state labels are model inputs")
    temporary = args.output / "metadata.pending.json"
    temporary.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    os.replace(temporary, args.output / "metadata.json")
    print(f"Prepared: {args.output}. No model trained.")


if __name__ == "__main__":
    main()
