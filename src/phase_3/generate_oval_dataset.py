from itertools import product
from pathlib import Path
import json
import os
import subprocess
import sys

import h5py
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
DATASET_DIR = DATA_DIR / "oval_dataset"
DATASET_DIR.mkdir(parents=True, exist_ok=True)

with (PROJECT_ROOT / "config_oval.json").open(
    encoding="utf-8"
) as file:
    base_config = json.load(file)

base_config.update({
    "points_per_side": 19,
    "layers": 9,
    "peak_depth_mm": 0.40,
})

# Use explicit directional radii throughout this experiment.
base_config.pop("curvature_radius_mm", None)


# Each pair is (Ru, Rv), in millimetres.
# Nine curvature pairs: vary Ru and Rv independently.
training_pairs = list(product(
    [18.0, 20.0, 22.5],  # Ru in mm
    [10.0, 12.0, 15.0],  # Rv in mm
))

groups = {
    "train": {
        "curvature_pairs": training_pairs,
        "angles": [0.0, 30.0, 45.0, 60.0],
        "stiffnesses": [30.0, 40.0, 50.0],
    },
    "test": {
        "curvature_pairs": [
            (19.0, 11.0),
            (21.0, 13.0),
            (21.5, 14.0),
            (18.5, 14.5),
        ],
        "angles": [15.0, 37.5],
        "stiffnesses": [35.0, 45.0],
    },
}

if (
    set(groups["train"]["curvature_pairs"])
    & set(groups["test"]["curvature_pairs"])
):
    raise ValueError("Training and test curvature pairs overlap.")

for split, settings in groups.items():
    count = (
        len(settings["curvature_pairs"])
        * len(settings["angles"])
        * len(settings["stiffnesses"])
    )

    print(
        f"{split}: {count} simulations, "
        f"{count * 10} positive-loading rows"
    )


def run_core_script(filename, environment):
    subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "src" / "core" / filename),
        ],
        cwd=PROJECT_ROOT,
        env=environment,
        check=True,
    )


for split, settings in groups.items():
    rows = []

    cases = list(product(
        settings["curvature_pairs"],
        settings["angles"],
        settings["stiffnesses"],
    ))

    for number, (radii, angle, stiffness) in enumerate(cases, start=1):
        radius_u, radius_v = radii

        case_id = (
            f"{split}_Ru{radius_u:g}_Rv{radius_v:g}"
            f"_angle{angle:g}_E{stiffness:g}"
        )

        config = {
            **base_config,
            "curvature_radius_u_mm": radius_u,
            "curvature_radius_v_mm": radius_v,
            "rotation_deg": angle,
            "young_modulus_kpa": stiffness,
        }

        config_path = DATASET_DIR / f"{case_id}.json"
        receipt_path = DATASET_DIR / f"{case_id}_completed.json"

        print(
            f"\n{split}: {number}/{len(cases)} — {case_id}",
            flush=True,
        )

        if receipt_path.exists():
            receipt = json.loads(
                receipt_path.read_text(encoding="utf-8")
            )

            if receipt["config"] != config:
                raise RuntimeError(
                    f"Configuration changed for {case_id}. "
                    "Use a new dataset folder for changed settings."
                )

            source_path = PROJECT_ROOT / receipt["source_file"]

            if not source_path.is_file():
                raise FileNotFoundError(source_path)

        else:
            config_path.write_text(
                json.dumps(config, indent=2),
                encoding="utf-8",
            )

            environment = os.environ.copy()
            environment["PAD_CONFIG_FILE"] = str(config_path)

            before = set(DATA_DIR.glob("press_*.h5"))

            run_core_script("learn_sofa.py", environment)

            new_files = set(DATA_DIR.glob("press_*.h5")) - before

            if len(new_files) != 1:
                raise RuntimeError(
                    "Expected one new simulation file. "
                    "Run this generator without simultaneous simulations."
                )

            source_path = new_files.pop()

            # The existing validator selects the newest simulation.
            newest = max(
                DATA_DIR.glob("press_*.h5"),
                key=lambda path: path.stat().st_mtime,
            )

            if newest != source_path:
                raise RuntimeError("The newest simulation file changed.")

            run_core_script("validate_results.py", environment)

        with h5py.File(source_path, "r") as file:
            saved_config = json.loads(
                file.attrs["input_config_json"]
            )

            if saved_config != config:
                raise ValueError(f"Configuration mismatch: {source_path}")

            heights = file["trajectory/plate_height_m"][:]
            forces = file["trajectory/normal_force_n"][:]
            statuses = file["trajectory/solver_status"].asstr()[:]

            peak_frame = int(np.argmax(heights))

            loading_frames = np.flatnonzero(
                heights[:peak_frame + 1] > 0
            )

            if (
                len(loading_frames) != 10
                or not np.allclose(
                    heights[loading_frames] * 1000,
                    np.linspace(0.04, 0.40, 10),
                )
            ):
                raise ValueError(
                    "Expected ten positive loading depths. "
                    "Use np.linspace(0.0, peak_depth_mm, 11) "
                    "in learn_sofa.py."
                )

            for frame in loading_frames:
                status = statuses[frame].lower()
                force = float(forces[frame])

                if "converged" not in status or "diverged" in status:
                    raise ValueError(f"Unconverged frame in {source_path}")

                if not np.isfinite(force) or force <= 0:
                    raise ValueError("Invalid positive-loading force.")

                rows.append({
                    "case_id": case_id,
                    "depth_mm": float(heights[frame] * 1000),
                    "stiffness_kpa": stiffness,
                    "curvature_radius_u_mm": radius_u,
                    "curvature_radius_v_mm": radius_v,
                    "rotation_deg": angle,
                    "force_n": force,
                    "source_file": source_path.relative_to(
                        PROJECT_ROOT
                    ).as_posix(),
                    "frame": int(frame),
                })

        receipt_path.write_text(
            json.dumps({
                "config": config,
                "source_file": source_path.relative_to(
                    PROJECT_ROOT
                ).as_posix(),
            }, indent=2),
            encoding="utf-8",
        )

        # Save progress after each completed trajectory.
        pd.DataFrame(rows).to_csv(
            DATASET_DIR / f"{split}.csv",
            index=False,
        )

    print(
        f"\nFinished {split}: "
        f"{len(cases)} simulations, {len(rows)} loading rows."
    )

print("\nOval dataset generation completed.")