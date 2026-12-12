"""Phase 5: create a press-slide-reverse-release motion schedule."""

from pathlib import Path
import csv
import json

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "data" / "phase_5"

# Command sampling interval.
# This is NOT yet a validated SOFA integration timestep.
DT_S = 0.01

PRESS_DEPTH_MM = 0.20
SLIDE_DISTANCE_MM = 0.80

PRESS_DURATION_S = 1.0
HOLD_DURATION_S = 0.5
SLIDE_DURATION_S = 2.0
RELEASE_DURATION_S = 1.0

# Proposed first-case material/contact settings.
# These values are metadata here; no force is calculated by this script.
YOUNG_MODULUS_PA = 40_000.0
POISSON_RATIO = 0.35

MU_STATIC = 0.50
MU_DYNAMIC = 0.40


def smooth_step(u):
    """Move smoothly between endpoints with zero endpoint velocity."""
    return 3.0 * u**2 - 2.0 * u**3


def smooth_step_derivative(u):
    return 6.0 * u * (1.0 - u)


def build_protocol():
    rows = [{
        "time_s": 0.0,
        "stage": "start",
        "depth_mm": 0.0,
        "x_offset_mm": 0.0,
        "depth_rate_mm_s": 0.0,
        "x_velocity_mm_s": 0.0,
    }]

    current_time = 0.0
    current_depth = 0.0
    current_x = 0.0

    def add_stage(name, duration, target_depth, target_x):
        nonlocal current_time, current_depth, current_x

        intervals = round(duration / DT_S)

        if intervals < 1 or not np.isclose(
            intervals * DT_S, duration
        ):
            raise ValueError(
                f"{name}: duration must be a positive multiple of DT_S."
            )

        start_depth = current_depth
        start_x = current_x

        # Skip u=0: the previous stage already stores that endpoint.
        for step in range(1, intervals + 1):
            u = step / intervals
            fraction = smooth_step(u)
            fraction_rate = smooth_step_derivative(u) / duration

            rows.append({
                "time_s": current_time + step * DT_S,
                "stage": name,
                "depth_mm": (
                    start_depth
                    + fraction * (target_depth - start_depth)
                ),
                "x_offset_mm": (
                    start_x
                    + fraction * (target_x - start_x)
                ),
                "depth_rate_mm_s": (
                    fraction_rate * (target_depth - start_depth)
                ),
                "x_velocity_mm_s": (
                    fraction_rate * (target_x - start_x)
                ),
            })

        current_time += duration
        current_depth = target_depth
        current_x = target_x

    add_stage(
        "press",
        PRESS_DURATION_S,
        PRESS_DEPTH_MM,
        0.0,
    )

    add_stage(
        "hold",
        HOLD_DURATION_S,
        PRESS_DEPTH_MM,
        0.0,
    )

    add_stage(
        "slide_right",
        SLIDE_DURATION_S,
        PRESS_DEPTH_MM,
        SLIDE_DISTANCE_MM,
    )

    add_stage(
        "hold_right",
        HOLD_DURATION_S,
        PRESS_DEPTH_MM,
        SLIDE_DISTANCE_MM,
    )

    add_stage(
        "slide_back",
        SLIDE_DURATION_S,
        PRESS_DEPTH_MM,
        0.0,
    )

    add_stage(
        "hold_returned",
        HOLD_DURATION_S,
        PRESS_DEPTH_MM,
        0.0,
    )

    # Negative depth withdraws the rigid object beyond first contact.
    add_stage(
        "release",
        RELEASE_DURATION_S,
        -0.10,
        0.0,
    )

    return rows


def main():
    rows = build_protocol()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = OUTPUT_DIR / "sliding_protocol.csv"
    settings_path = OUTPUT_DIR / "sliding_settings.json"

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    settings = {
        "phase": 5,
        "description": "Normal pressing followed by lateral sliding",
        "command_interval_s": DT_S,
        "young_modulus_pa": YOUNG_MODULUS_PA,
        "poisson_ratio": POISSON_RATIO,
        "static_friction_coefficient": MU_STATIC,
        "dynamic_friction_coefficient": MU_DYNAMIC,
        "depth_convention": (
            "Positive depth presses beyond first contact; "
            "negative depth withdraws."
        ),
        "x_convention": (
            "Rigid-object lateral displacement relative to its "
            "initial position."
        ),
        "status": (
            "Motion commands only. Friction solver and its parameter "
            "support must be implemented and verified separately."
        ),
    }

    settings_path.write_text(
        json.dumps(settings, indent=2),
        encoding="utf-8",
    )

    print(f"Saved: {csv_path}")
    print(f"Saved: {settings_path}")
    print(f"Command samples: {len(rows)}")
    print(f"Total duration: {rows[-1]['time_s']:.2f} s")
    print(f"Maximum pressing depth: {PRESS_DEPTH_MM:.2f} mm")
    print(f"Maximum sideways displacement: {SLIDE_DISTANCE_MM:.2f} mm")
    print("No SOFA simulation or training performed.")


if __name__ == "__main__":
    main()