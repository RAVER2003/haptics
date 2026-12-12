"""Evaluate full causal trajectories; never train or select a checkpoint here."""
from pathlib import Path
import argparse
import csv
import json
import numpy as np
import torch
if __package__:
    from .train_friction_model import (DATA_DIR, MODEL_DIR, FrictionGRU, load_sequences, predict_sequence)
else:
    from train_friction_model import (DATA_DIR, MODEL_DIR, FrictionGRU, load_sequences, predict_sequence)


def percentage(numerator, denominator):
    return float(100 * np.sqrt(numerator / denominator)) if denominator > 1e-20 else None


def metrics(reference, predicted, areas):
    difference = predicted - reference
    normal_num = np.sum(areas[None, :] * difference[:, :, 2]**2)
    normal_den = np.sum(areas[None, :] * reference[:, :, 2]**2)
    shear_num = np.sum(areas[None, :, None] * difference[:, :, :2]**2)
    shear_den = np.sum(areas[None, :, None] * reference[:, :, :2]**2)
    actual_force = (reference * areas[None, :, None]).sum(axis=1)
    predicted_force = (predicted * areas[None, :, None]).sum(axis=1)
    force_rmse = np.sqrt(np.mean((predicted_force - actual_force)**2, axis=0)) * 1000
    # Fixed 1 mN threshold for readable frame percentages; pooled metrics still include EVERY frame.
    loaded = actual_force[:, 2] >= 1e-3
    per_frame_den = np.sum(areas[None, :, None] * reference**2, axis=(1, 2))
    per_frame_num = np.sum(areas[None, :, None] * difference**2, axis=(1, 2))
    valid = loaded & (per_frame_den > 1e-20)
    relative = 100 * np.sqrt(per_frame_num[valid] / per_frame_den[valid])
    unloaded = actual_force[:, 2] < 1e-7
    near_zero = ~loaded
    return dict(frames=len(reference), loaded_threshold_mn=1.0,
        near_zero_frames=int(near_zero.sum()),
        near_zero_force_rmse_mn=float(np.sqrt(np.mean(np.sum((predicted_force[near_zero]-actual_force[near_zero])**2,axis=1))) * 1000) if near_zero.any() else None,
        normal_pooled_error_pct=percentage(normal_num, normal_den),
        shear_pooled_error_pct=percentage(shear_num, shear_den),
        normal_rmse_kpa=float(np.sqrt(normal_num / (len(reference) * areas.sum())) / 1000),
        shear_vector_rmse_kpa=float(np.sqrt(shear_num / (len(reference) * areas.sum())) / 1000),
        force_x_rmse_mn=float(force_rmse[0]), force_y_rmse_mn=float(force_rmse[1]),
        force_z_rmse_mn=float(force_rmse[2]), loaded_frames=int(valid.sum()),
        loaded_mean_map_error_pct=float(relative.mean()) if len(relative) else None,
        loaded_worst_map_error_pct=float(relative.max()) if len(relative) else None,
        max_unloaded_predicted_force_mn=float(np.linalg.norm(predicted_force[unloaded], axis=1).max() * 1000)
            if unloaded.any() else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--model", type=Path, default=MODEL_DIR / "friction_model.pt")
    parser.add_argument("--output", type=Path, default=MODEL_DIR / "evaluation")
    parser.add_argument("--split", choices=["validation", "test", "control"], default="test")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    sequences, areas, metadata = load_sequences(args.data, args.split)
    checkpoint = torch.load(args.model, map_location="cpu", weights_only=True)
    if checkpoint["data_files_sha256"] != metadata["files_sha256"]:
        raise ValueError("Model and prepared data versions differ. Do not silently compare mismatched runs.")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA not available")
    torch.set_num_threads(2)
    model = FrictionGRU(**checkpoint["architecture"]).to(args.device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    with np.load(args.data / f"{args.split}.npz", allow_pickle=False) as d:
        x_edges, y_edges = d["x_edges_m"], d["y_edges_m"]
    output = args.output / args.split
    output.mkdir(parents=True, exist_ok=True)
    rows, references, predictions = [], [], []
    stage_pairs = {}
    for sequence in sequences:
        predicted = predict_sequence(model, sequence, args.device)
        reference = sequence["y"].astype(float) * 1000
        if not np.isfinite(predicted).all() or predicted[:, :, 2].min() < -1e-7:
            raise ValueError("Invalid model output")
        if np.any(np.linalg.norm(predicted[:, :, :2], axis=2)
                  > sequence["mu"] * predicted[:, :, 2] + .01):
            raise ValueError("Model output violates the Coulomb bound")
        row = dict(trajectory_id=sequence["id"], profile=sequence["profile"], mu=sequence["mu"],
                   **metrics(reference, predicted, areas))
        rows.append(row)
        references.append(reference)
        predictions.append(predicted)
        for stage in np.unique(sequence["stage"]):
            select = sequence["stage"] == stage
            pair = stage_pairs.setdefault(str(stage), [[], []])
            pair[0].append(reference[select]); pair[1].append(predicted[select])
        np.savez_compressed(output / f"{sequence['id']}.npz", time_s=sequence["time"],
            stage=sequence["stage"], command_mm=sequence["command"], mu=sequence["mu"],
            reference_traction_xyz_pa=reference, predicted_traction_xyz_pa=predicted,
            reference_force_xyz_n=(reference * areas[None, :, None]).sum(axis=1),
            predicted_force_xyz_n=(predicted * areas[None, :, None]).sum(axis=1),
            region_areas_m2=areas, x_edges_m=x_edges, y_edges_m=y_edges)
        print(json.dumps(row), flush=True)
    pooled = metrics(np.concatenate(references), np.concatenate(predictions), areas)
    equal_trajectory = {}
    for key in ("normal_pooled_error_pct", "shear_pooled_error_pct", "force_x_rmse_mn", "force_y_rmse_mn", "force_z_rmse_mn"):
        values = [r[key] for r in rows if r[key] is not None]
        equal_trajectory[key] = float(np.mean(values)) if values else None
    by_stage = {stage: metrics(np.concatenate(pair[0]), np.concatenate(pair[1]), areas)
                for stage, pair in stage_pairs.items()}
    summary = dict(split=args.split, trajectories=len(rows), pooled=pooled,
        equal_trajectory_mean=equal_trajectory, by_stage=by_stage,
        mode="Full causal rollout from unloaded start; no actual past force/state supplied",
        architecture=checkpoint['architecture'],
        note="Normal output is regional normal traction, not deformed-area pressure. Null relative errors have zero reference denominator.")
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    with (output / "trajectory_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    print("\nPooled results:", json.dumps(pooled, indent=2))
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
