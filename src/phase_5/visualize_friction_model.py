"""View saved Phase 5 evaluation maps and force histories; no training required."""
from pathlib import Path
import argparse
import csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EVALUATION = ROOT / "models/phase_5/evaluation"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, default=DEFAULT_EVALUATION)
    parser.add_argument("--split", choices=["validation", "test", "control"], default="test")
    parser.add_argument("--trajectory", help="Example: test_000. Default: worst loaded-frame error.")
    parser.add_argument("--no-show", action="store_true")
    parser.add_argument("--frame", type=int, help="Frame index; default is the worst map error above 1 mN.")
    args = parser.parse_args()
    folder = args.evaluation / args.split
    with (folder / "trajectory_metrics.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if args.trajectory is None:
        name = max(rows, key=lambda r: float(r["loaded_worst_map_error_pct"] or 0))["trajectory_id"]
    else:
        name = args.trajectory
    if name not in {r["trajectory_id"] for r in rows}:
        raise ValueError(f"Choose one of: {[r['trajectory_id'] for r in rows]}")
    with np.load(folder / f"{name}.npz", allow_pickle=False) as f:
        d = {k: f[k] for k in f.files}
    reference = d["reference_traction_xyz_pa"] / 1000
    predicted = d["predicted_traction_xyz_pa"] / 1000
    fig, axes = plt.subplots(3, 3, figsize=(14, 10))
    fig.subplots_adjust(bottom=.12, top=.90, hspace=.38, wspace=.35)
    plots, cursors = [], []
    names = ["tx: tangential x", "ty: tangential y", "tz: normal"]
    for component in range(3):
        limit = max(np.abs(reference[:, :, component]).max(), np.abs(predicted[:, :, component]).max(), 1e-6)
        for row, values in enumerate((reference, predicted)):
            image = axes[row, component].pcolormesh(d["x_edges_m"] * 1000, d["y_edges_m"] * 1000,
                values[0, :, component].reshape(6, 6), shading="flat",
                cmap="viridis" if component == 2 else "coolwarm",
                vmin=0 if component == 2 else -limit, vmax=limit)
            axes[row, component].set_aspect("equal")
            axes[row, component].set(title=f"{'SOFA' if row == 0 else 'Prediction'} — {names[component]}",
                                    xlabel="Reference x (mm)", ylabel="Reference y (mm)")
            fig.colorbar(image, ax=axes[row, component], label="kPa", fraction=.045)
            plots.append((image, values, component))
        ax = axes[2, component]
        ax.plot(d["time_s"], d["reference_force_xyz_n"][:, component] * 1000, label="SOFA")
        ax.plot(d["time_s"], d["predicted_force_xyz_n"][:, component] * 1000, "--", label="Prediction")
        cursors.append(ax.axvline(d["time_s"][0], color="gray", linestyle=":"))
        ax.set(xlabel="Command time (s)", ylabel=f"F{'xyz'[component]} (mN)")
        ax.grid(alpha=.25); ax.legend(fontsize=8)
    title = fig.suptitle("")
    slider = Slider(fig.add_axes([.16, .045, .65, .025]), "Frame", 0, len(reference) - 1, valstep=1)

    def update(value):
        frame = int(value)
        for image, values, component in plots:
            image.set_array(values[frame, :, component].reshape(6, 6))
        for cursor in cursors:
            cursor.set_xdata([d["time_s"][frame]] * 2)
        depth, x, y = d["command_mm"][frame]
        title.set_text(f"{name} | {d['stage'][frame]} | depth={depth:.3f} mm, x={x:.3f}, y={y:.3f} mm\n"
                       "Regional force per reference area; command-history prediction, no SOFA state inputs")
        fig.canvas.draw_idle()

    slider.on_changed(update)
    denominator = np.sum(reference**2 * d['region_areas_m2'][None,:,None], axis=(1,2))
    numerator = np.sum((predicted-reference)**2 * d['region_areas_m2'][None,:,None], axis=(1,2))
    valid = d['reference_force_xyz_n'][:,2] >= 1e-3
    score = np.where(valid, numerator / np.maximum(denominator,1e-20), -1.)
    selected = int(np.argmax(score)) if args.frame is None else args.frame
    if not 0 <= selected < len(reference):
        raise ValueError('Frame is outside this trajectory')
    slider.set_val(selected)
    path = folder / f"{name}_overview.png"
    fig.savefig(path, dpi=150)
    print(f"Saved {path}")
    if args.no_show:
        plt.close(fig)
    else:
        plt.show()


if __name__ == "__main__":
    main()
