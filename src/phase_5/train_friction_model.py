"""Standalone history-aware neural training. Reads train/validation only.

Inputs: depth, x, y, their command increments, and mu.
Outputs: 6x6 regional tx, ty, tz in force per reference area.
No SOFA forces or latent contact labels are fed back as inputs.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import time
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data/phase_5/learning_dataset"
MODEL_DIR = ROOT / "models/phase_5"
INPUT_SCALES = np.array([.2, .8, .8, .003, .006, .006, .4], dtype=np.float32)
INPUT_NAMES = ["depth_mm", "x_mm", "y_mm", "delta_depth_mm", "delta_x_mm", "delta_y_mm", "mu"]
REGION_XY_MM = np.stack(np.meshgrid(np.arange(-5., 6., 2.), np.arange(-5., 6., 2.)), axis=-1).reshape(36, 2)


def history_features(x, state=None, version=3):
    """Command-only spring/slider memory bank; no target or simulation state input.

    Several fixed travel scales represent possible stick/slip memory lengths.
    These are features, not claimed physical solutions or force labels.
    """
    if version in (5, 7):
        local_state = np.zeros((36, 6, 2)) if state is None else state['local'].copy()
        state = np.zeros((6, 2)) if state is None else state['global'].copy()
    else:
        state = np.zeros((6, 2)) if state is None else state.copy()
    scales = np.array([.25, .5, 1., 2., 4., 8.])
    result = []
    for frame in x:
        depth = max(float(frame[0]), 0.)
        mu = float(frame[6]) * float(INPUT_SCALES[6])
        state += frame[4:6] * INPUT_SCALES[4:6] / .2 * scales[:, None]
        radius = np.linalg.norm(state, axis=1)
        state *= np.minimum(1., mu * depth / np.maximum(radius, 1e-12))[:, None]
        # Absolute xy does not affect an infinite flat plate; retain increments and memory.
        direct = frame.copy(); direct[1:3] = 0
        if version in (6, 7):
            # Rate-independent readout: increments update memory but are not
            # independently interpreted as a velocity-dependent force input.
            direct[3:6] = 0
        features = np.r_[direct, state.ravel()]
        if version >= 4:
            # Separate the fraction of sliding capacity from load magnitude.
            features = np.r_[features, (state / max(mu * depth, 1e-8)).ravel()]
        if version in (5, 7):
            # Approximate lateral expansion under pressing; memory features only.
            # 0.35 is the fixed pad Poisson ratio and 8 mm its thickness.
            motion = frame[4:6] * INPUT_SCALES[4:6] - (.35 * REGION_XY_MM / 8.) * frame[3] * INPUT_SCALES[3]
            local_state += motion[:, None, :] / .2 * scales[None, :, None]
            radius = np.linalg.norm(local_state, axis=-1)
            local_state *= np.minimum(1., mu * depth / np.maximum(radius, 1e-12))[..., None]
            features = np.r_[features, (local_state / max(mu * depth, 1e-8)).ravel()]
        result.append(features)
    memory = {'global': state, 'local': local_state} if version in (5, 7) else state
    return np.asarray(result, dtype=np.float32), memory


def rotate_training(sequences):
    """Quarter-turn augmentation of this square isotropic pad, train split only.

    Discrete mesh anisotropy is not exactly rotation invariant; held-out original
    simulations assess the resulting approximation. All copies stay in train.
    """
    result = []
    for s in sequences:
        for k in range(4):
            angle = k * np.pi / 2
            rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
            q = dict(s)
            q['x'] = s['x'].copy()
            for columns in (slice(1,3), slice(4,6)):
                q['x'][:,columns] = s['x'][:,columns] @ rotation.T
            maps = np.rot90(s['y'].reshape(-1,6,6,3), -k, axes=(1,2)).copy()
            maps[...,:2] = maps[...,:2] @ rotation.T
            q['y'] = maps.reshape(-1,36,3)
            q['force'] = s['force'].copy()
            q['force'][:,:2] = s['force'][:,:2] @ rotation.T
            q['id'] = s['id'] + f'_rotation{k}'
            result.append(q)
    return result


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def load_sequences(folder, split):
    folder = Path(folder)
    metadata = json.loads((folder / "metadata.json").read_text())
    path = folder / f"{split}.npz"
    if digest(path) != metadata["files_sha256"][split]:
        raise ValueError("Prepared data changed. Rerun preparation before training/evaluation.")
    with np.load(path, allow_pickle=False) as f:
        d = {k: f[k] for k in f.files}
    if str(d["schema_version"]) != "phase5_sequences_v1":
        raise ValueError("Unsupported learning schema")
    offsets = d["offsets"]
    if offsets[0] != 0 or offsets[-1] != len(d["command_mm"]) or np.any(np.diff(offsets) <= 0):
        raise ValueError("Invalid trajectory boundaries")
    sequences = []
    for i, name in enumerate(d["trajectory_id"]):
        sl = slice(int(offsets[i]), int(offsets[i + 1]))
        command = d["command_mm"][sl]
        delta = d["command_increment_mm"][sl]
        mu = float(d["mu"][i])
        x = np.column_stack([command, delta, np.full(len(command), mu)]) / INPUT_SCALES
        sequences.append(dict(id=str(name), x=x.astype(np.float32),
            y=(d["traction_xyz_pa"][sl] / 1000).astype(np.float32),
            force=d["total_force_xyz_n"][sl].astype(np.float32),
            weight=d["frame_weight"][sl].astype(np.float32),
            time=d["time_s"][sl], stage=d["stage"][sl], command=command, mu=mu,
            profile=str(d["profile"][i])))
    return sequences, d["region_areas_m2"], metadata


class FrictionModel(nn.Module):
    """Versioned model: legacy GRU (1/2), command-memory networks (3+).

    The legacy GRU member is retained for checkpoint compatibility; version 3
    does not execute it. Its memory comes from history_features instead.
    """
    def __init__(self, hidden_size=64, regions=36, version=1):
        super().__init__()
        self.regions = regions
        self.version = version
        self.gru = nn.GRU(input_size=7, hidden_size=hidden_size, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden_size + (7 if version >= 2 else 0), 64), nn.SiLU(), nn.Linear(64, regions * 3))
        if version >= 3:
            self.gru.requires_grad_(False)
            self.head = nn.Sequential(nn.Linear(31 if version >= 4 else 19, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, regions * 3))
        if version in (5, 7):
            xy = torch.tensor(REGION_XY_MM / 6, dtype=torch.float32)
            self.register_buffer('coordinates', torch.cat([xy, xy.abs(), xy.square()], dim=-1))
            self.head = nn.Sequential(nn.Linear(49, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 3))
        if version == 7:
            self.global_head = nn.Sequential(nn.Linear(31,128), nn.SiLU(), nn.Linear(128,128), nn.SiLU(), nn.Linear(128,regions*3))
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)

    def decode(self, raw, inputs):
        raw = raw.reshape(*inputs.shape[:2], self.regions, 3)
        normal = nn.functional.softplus(raw[..., 2])
        if self.version >= 2:
            # Depth-scaled traction for this flat, nonadhesive pad only.
            # Direct command input avoids asking recurrent memory to retain depth.
            normal = normal * inputs[..., 0].clamp(min=0)[..., None]
        direction = raw[..., :2]
        # Smooth vector projection enforces |t_xy| <= mu*t_z jointly, not per axis.
        if self.version >= 4:
            direction = direction / torch.linalg.vector_norm(direction, dim=-1, keepdim=True).clamp(min=1.)
        else:
            direction = direction / torch.sqrt(1 + direction.square().sum(dim=-1, keepdim=True))
        mu = inputs[..., 6] * float(INPUT_SCALES[6])
        tangential = direction * (mu[..., None] * normal)[..., None]
        result = torch.cat([tangential, normal[..., None]], dim=-1)
        # Known fully withdrawn state in this fixed flat-pad protocol.
        withdrawn = inputs[..., 0] * float(INPUT_SCALES[0]) <= -.099999
        return result.masked_fill(withdrawn[..., None, None], 0)

    def forward(self, inputs, hidden=None, initial=True):
        if self.version >= 3:
            features = inputs
            if self.version in (5, 7):
                base = inputs[..., :31].unsqueeze(-2).expand(-1, -1, 36, -1)
                local = inputs[..., 31:].reshape(*inputs.shape[:2], 36, 12)
                coordinates = self.coordinates[None, None].expand(*inputs.shape[:2], -1, -1)
                features = torch.cat([base, local, coordinates], dim=-1)
        else:
            encoded, hidden = self.gru(inputs, hidden)
            features = torch.cat([encoded, inputs], dim=-1) if self.version >= 2 else encoded
        raw = self.head(features)
        if self.version == 7:
            raw = raw + self.global_head(inputs[..., :31]).reshape(*inputs.shape[:2],36,3)
        traction = self.decode(raw, inputs)
        if initial:
            # Every prepared trajectory starts unloaded at rest.
            first = torch.ones_like(traction)
            first[:, 0] = 0
            traction = traction * first
        return traction, hidden


# Compatibility for older evaluation scripts and existing notebooks.
FrictionGRU = FrictionModel


class FrictionPredictor:
    """Online use: reset once per independent trajectory; then step in order."""
    def __init__(self, checkpoint_path=MODEL_DIR / "friction_model.pt", device="cpu"):
        self.device = torch.device(device)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        self.model = FrictionModel(**checkpoint["architecture"]).to(self.device)
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.eval()
        self.areas = np.asarray(checkpoint["region_areas_m2"])
        self.reset()

    def reset(self):
        self.hidden = None
        self.previous_command = None
        self.mu = None
        self.memory = None

    @torch.no_grad()
    def step(self, depth_mm, x_mm, y_mm, mu):
        command = np.asarray([depth_mm, x_mm, y_mm], dtype=float)
        if not np.isfinite(command).all() or not np.isfinite(mu) or mu < 0:
            raise ValueError("Commands and mu must be finite; mu must be nonnegative.")
        initial = self.previous_command is None
        if initial and not np.allclose(command, 0, atol=1e-10):
            raise ValueError("Start the sequence at zero depth/x/y, or provide a properly warmed-up state.")
        if self.mu is not None and not np.isclose(self.mu, mu):
            raise ValueError("This model was trained with constant mu per trajectory.")
        delta = np.zeros(3) if initial else command - self.previous_command
        x = np.r_[command, delta, mu] / INPUT_SCALES
        if self.model.version >= 3:
            x, self.memory = history_features(x[None], self.memory, self.model.version)
        values, self.hidden = self.model(torch.as_tensor(x, dtype=torch.float32,
            device=self.device).reshape(1, 1, -1), self.hidden, initial=initial)
        self.previous_command = command.copy()
        self.mu = mu
        traction = values[0, 0].cpu().numpy() * 1000
        return {"traction_xyz_pa": traction.reshape(6, 6, 3),
                "total_force_xyz_n": (traction * self.areas[:, None]).sum(axis=0)}


def make_batch(sequences, device):
    length = max(len(s["x"]) for s in sequences)
    x = np.zeros((len(sequences), length, sequences[0]['x'].shape[1]), np.float32)
    y = np.zeros((len(sequences), length, 36, 3), np.float32)
    force = np.zeros((len(sequences), length, 3), np.float32)
    weight = np.zeros((len(sequences), length), np.float32)
    for i, s in enumerate(sequences):
        n = len(s["x"])
        x[i, :n], y[i, :n], force[i, :n], weight[i, :n] = s["x"], s["y"], s["force"], s["weight"]
    return tuple(torch.as_tensor(a, device=device) for a in (x, y, force, weight))


def training_scales(sequences):
    local = sum((s["weight"][:, None, None] * s["y"]**2).sum(axis=(0, 1)) / 36
                for s in sequences) / len(sequences)
    force = sum((s["weight"][:, None] * s["force"]**2).sum(axis=0)
                for s in sequences) / len(sequences)
    # Use a shared x/y scale so the loss does not prefer one tangent direction.
    local[:2] = local[:2].mean()
    force[:2] = force[:2].mean()
    return np.maximum(np.sqrt(local), .01), np.maximum(np.sqrt(force), 1e-5)


def objective(predicted, target, force, weights, areas, local_scale, force_scale):
    local_error = ((predicted - target) / local_scale).square().mean(dim=(-1, -2))
    predicted_force = (predicted * 1000 * areas[None, None, :, None]).sum(dim=2)
    force_error = ((predicted_force - force) / force_scale).square().mean(dim=-1)
    # Each stage and each trajectory has equal total weight, regardless of length.
    return ((local_error + .2 * force_error) * weights).sum(dim=1).mean()


@torch.no_grad()
def predict_sequence(model, sequence, device):
    values = sequence["x"]
    if model.version >= 3 and values.shape[1] == 7:
        values, _ = history_features(values, version=model.version)
    x = torch.as_tensor(values, dtype=torch.float32, device=device)[None]
    return model(x)[0][0].cpu().numpy() * 1000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--output", type=Path, default=MODEL_DIR)
    parser.add_argument("--epochs", type=int, default=800)
    parser.add_argument("--patience", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-version", type=int, choices=[3, 4, 5, 6, 7], default=6)
    parser.add_argument("--initialize-from", type=Path)
    parser.add_argument("--learning-rate", type=float, default=.001)
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.batch_size, args.hidden_size) < 1:
        parser.error("Training counts must be positive")
    if not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error('Learning rate must be finite and positive')
    train, areas, metadata = load_sequences(args.data, "train")
    validation, validation_areas, _ = load_sequences(args.data, "validation")
    np.testing.assert_allclose(areas, validation_areas)
    if {s["id"] for s in train} & {s["id"] for s in validation}:
        raise ValueError("Training/validation trajectories overlap")
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; use --device cpu")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    architecture = dict(hidden_size=args.hidden_size, regions=36, version=args.model_version)
    original_train_count = len(train)
    train = rotate_training(train)
    for sequence in train + validation:
        sequence['x'], _ = history_features(sequence['x'], version=args.model_version)
    model = FrictionModel(**architecture).to(device)
    if args.initialize_from:
        prior = torch.load(args.initialize_from, map_location='cpu', weights_only=True)
        if args.model_version != 7 or prior['architecture']['version'] not in (4,6):
            raise ValueError('Warm start requires version 7 from version 4 or 6')
        if prior['data_files_sha256'] != metadata['files_sha256']:
            raise ValueError('Warm-start data mismatch')
        model.global_head.load_state_dict({key.removeprefix('head.'):value for key,value in prior['model_state'].items() if key.startswith('head.')})
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    local_scale, force_scale = training_scales(train)
    tensors = [torch.as_tensor(a, dtype=torch.float32, device=device)
               for a in (areas, local_scale, force_scale)]
    validation_batch = make_batch(validation, device)
    args.output.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    best_epoch = 0
    history = []
    start = time.perf_counter()
    print(f"Training: {original_train_count} trajectories ({len(train)} with rotations); validation: {len(validation)}; device: {device}", flush=True)
    print("Test/control data are not loaded. All predictions use command history only.", flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.
        order = rng.permutation(len(train))
        for begin in range(0, len(train), args.batch_size):
            selected = [train[i] for i in order[begin:begin + args.batch_size]]
            x, y, force, weight = make_batch(selected, device)
            predicted, _ = model(x)
            loss = objective(predicted, y, force, weight, *tensors)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            total += float(loss.detach()) * len(selected)
        model.eval()
        with torch.no_grad():
            x, y, force, weight = validation_batch
            val_loss = float(objective(model(x)[0], y, force, weight, *tensors))
        if not np.isfinite(val_loss):
            raise RuntimeError("Nonfinite validation loss")
        history.append(dict(epoch=epoch, train_loss=total / len(train), validation_loss=val_loss))
        if val_loss < best:
            best, best_epoch = val_loss, epoch
            checkpoint = dict(schema_version="phase5_gru_v1", architecture=architecture,
                model_state={k: v.detach().cpu() for k, v in model.state_dict().items()},
                input_names=INPUT_NAMES, input_scales=INPUT_SCALES.tolist(),
                region_areas_m2=areas.tolist(), data_files_sha256=metadata["files_sha256"],
                source_plan_sha256=metadata["plan_sha256"], best_epoch=best_epoch,
                validation_loss=best, seed=args.seed,
                learning_rate=args.learning_rate, initialize_from_sha256=digest(args.initialize_from) if args.initialize_from else None,
                local_loss_scales_kpa=local_scale.tolist(), force_loss_scales_n=force_scale.tolist(),
                definition="Regional force/reference area, tx ty tz; normal >=0, tangent within Coulomb cone",
                scope=metadata["scope"], history_mode="command-only spring/slider memory bank plus learned MLP; no label feedback")
            temporary = args.output / "friction_model.pending.pt"
            torch.save(checkpoint, temporary)
            os.replace(temporary, args.output / "friction_model.pt")
        if epoch == 1 or epoch % 10 == 0:
            print(f"Epoch {epoch}: train={total/len(train):.6f}, validation={val_loss:.6f}, best={best_epoch}", flush=True)
        if epoch - best_epoch >= args.patience:
            print("Stopped after validation loss stopped improving.", flush=True)
            break
    with (args.output / "friction_training_history.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    summary = dict(best_epoch=best_epoch, best_validation_loss=best, epochs_completed=len(history),
        device=device, train_trajectories=original_train_count, augmented_training_sequences=len(train), validation_trajectories=len(validation),
        elapsed_seconds=time.perf_counter() - start,
        note="Loss is a normalized training objective, NOT percentage pressure error. Test not evaluated.")
    (args.output / "friction_training_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"Saved {args.output / 'friction_model.pt'}")


if __name__ == "__main__":
    main()
