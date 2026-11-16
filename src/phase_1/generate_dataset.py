from itertools import product
from pathlib import Path
import csv
import json
import os
import subprocess
import sys

import h5py
import numpy as np


project = Path(__file__).resolve().parents[2]
core_folder = project / "src" / "core"
data_folder = project / "data"
dataset_folder = data_folder / "force_dataset"
dataset_folder.mkdir(parents=True, exist_ok=True)

with (project / "config.json").open(encoding="utf-8") as file:
    base_config = json.load(file)

base_config.update({
    "points_per_side": 19,
    "layers": 9,
    "peak_depth_mm": 0.40,
})

groups = {
    "train": {
        "stiffness": [20, 30, 40, 50, 60],
        "radius": [12, 13.5, 15, 16.5, 18],
    },
    "test": {
        "stiffness": [25, 35, 45, 55],
        "radius": [12.75, 14.25, 15.75, 17.25],
    },
}


def run_script(name, environment=None):
    subprocess.run(
        [sys.executable, str(core_folder / name)],
        cwd=project,
        env=environment,
        check=True,
    )


for split, values in groups.items():
    rows = []
    cases = list(product(values["stiffness"], values["radius"]))

    for number, (stiffness, radius) in enumerate(cases, start=1):
        case_id = f"{split}_E{stiffness:g}_R{radius:g}"
        config_path = dataset_folder / f"{case_id}.json"
        receipt_path = dataset_folder / f"{case_id}_completed.json"

        config = {
            **base_config,
            "young_modulus_kpa": stiffness,
            "curvature_radius_mm": radius,
        }

        print(
            f"\n{split}: {number}/{len(cases)} — {case_id}",
            flush=True,
        )

        # Reuse a previously completed case with matching settings.
        if receipt_path.exists():
            receipt = json.loads(
                receipt_path.read_text(encoding="utf-8")
            )

            if receipt["config"] != config:
                raise RuntimeError(
                    f"Settings changed for {case_id}. "
                    "Use a new dataset folder for a different experiment."
                )

            output_path = project / receipt["source_file"]

            if not output_path.is_file():
                raise FileNotFoundError(output_path)

        else:
            config_path.write_text(
                json.dumps(config, indent=2),
                encoding="utf-8",
            )

            environment = os.environ.copy()
            environment["PAD_CONFIG_FILE"] = str(config_path)

            previous_files = set(data_folder.glob("press_*.h5"))

            run_script("learn_sofa.py", environment)

            new_files = (
                set(data_folder.glob("press_*.h5")) - previous_files
            )

            if len(new_files) != 1:
                raise RuntimeError(
                    "Expected exactly one new simulation file. "
                    "Run this generator without other simultaneous presses."
                )

            output_path = new_files.pop()

            # The existing validator selects the newest press file.
            newest = max(
                data_folder.glob("press_*.h5"),
                key=lambda path: path.stat().st_mtime,
            )

            if newest != output_path:
                raise RuntimeError("Another simulation changed the latest file.")

            run_script("validate_results.py")

        # Extract only positive loading frames, through the first peak.
        with h5py.File(output_path, "r") as file:
            saved_config = json.loads(
                file.attrs["input_config_json"]
            )

            if saved_config != config:
                raise ValueError(f"Configuration mismatch in {output_path}")

            heights = file["trajectory/plate_height_m"][:]
            forces = file["trajectory/normal_force_n"][:]
            statuses = file["trajectory/solver_status"].asstr()[:]

            peak_frame = int(np.argmax(heights))
            loading_frames = np.flatnonzero(
                heights[:peak_frame + 1] > 0
            )

            expected_depths = np.linspace(0.04, 0.40, 10)

            if (
                len(loading_frames) != 10
                or not np.allclose(
                    heights[loading_frames] * 1000,
                    expected_depths,
                )
            ):
                raise ValueError(
                    "Expected ten loading depths from 0.04 to 0.40 mm. "
                    "Check the loading sequence in learn_sofa.py."
                )

            for frame in loading_frames:
                status = statuses[frame].lower()

                if "converged" not in status or "diverged" in status:
                    raise ValueError(f"Unconverged frame in {output_path}")

                force = float(forces[frame])

                if not np.isfinite(force) or force <= 0:
                    raise ValueError("Expected positive finite loading force.")

                rows.append({
                    "case_id": case_id,
                    "depth_mm": float(heights[frame] * 1000),
                    "stiffness_kpa": stiffness,
                    "radius_mm": radius,
                    "force_n": force,
                    "source_file": output_path.relative_to(project).as_posix(),
                    "frame": int(frame),
                })

        receipt_path.write_text(
            json.dumps({
                "config": config,
                "source_file": output_path.relative_to(project).as_posix(),
            }, indent=2),
            encoding="utf-8",
        )

        # Checkpoint the table after each case.
        table_path = dataset_folder / f"{split}.csv"

        with table_path.open(
            "w", newline="", encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    print(f"\nSaved {len(rows)} {split} rows.")

print("\nDataset generation finished.")