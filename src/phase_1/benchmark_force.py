from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


project = Path(__file__).resolve().parents[2]
dataset_folder = project / "data" / "force_dataset"
output_folder = project / "models" / "phase_1"
output_folder.mkdir(parents=True, exist_ok=True)

train = pd.read_csv(dataset_folder / "train.csv")
test = pd.read_csv(dataset_folder / "test.csv")

with (output_folder / "force_model.json").open(
    encoding="utf-8"
) as file:
    model = json.load(file)

# Matches the material used in our simulations.
poisson_ratio = 0.35


# 1. Check the input tables.
columns = ["depth_mm", "stiffness_kpa", "radius_mm", "force_n"]

for name, table in [("Training", train), ("Test", test)]:
    values = table[columns].to_numpy(dtype=float)

    if table.empty or not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError(
            f"{name} data must contain positive finite values."
        )

train_pairs = set(zip(train["stiffness_kpa"], train["radius_mm"]))
test_pairs = set(zip(test["stiffness_kpa"], test["radius_mm"]))

if train_pairs & test_pairs:
    raise ValueError("Training and test material–shape combinations overlap.")


# 2. Classical Hertz prediction, in newtons.
def hertz_force(table):
    depth_m = table["depth_mm"].to_numpy() / 1000
    radius_m = table["radius_mm"].to_numpy() / 1000
    modulus_pa = table["stiffness_kpa"].to_numpy() * 1000

    effective_modulus = modulus_pa / (1 - poisson_ratio**2)

    return (
        (4 / 3)
        * effective_modulus
        * np.sqrt(radius_m)
        * depth_m**1.5
    )


# 3. Fit one multiplier using TRAINING cases only.
#
# Minimize:
# sum((log(gamma * F_Hertz) - log(F_SOFA))**2)
#
# This gives:
# log(gamma) = mean(log(F_SOFA / F_Hertz))
train_hertz = hertz_force(train)

gamma = float(np.exp(np.mean(
    np.log(train["force_n"].to_numpy() / train_hertz)
)))

print(f"Fitted Hertz multiplier gamma = {gamma:.6f}")


# 4. Evaluate the previously saved power-law model.
def power_law_force(table):
    return (
        model["c_n"]
        * (
            table["stiffness_kpa"].to_numpy()
            / model["reference_stiffness_kpa"]
        )
        * (
            table["depth_mm"].to_numpy()
            / model["reference_depth_mm"]
        ) ** model["alpha"]
        * (
            table["radius_mm"].to_numpy()
            / model["reference_radius_mm"]
        ) ** model["beta"]
    )


# 5. Predict all TEST cases with fixed coefficients.
test_hertz = hertz_force(test)

predictions = {
    "Hertz": test_hertz,
    "Scaled Hertz": gamma * test_hertz,
    "Phase 1 law": power_law_force(test),
}

truth = test["force_n"].to_numpy()
results = test.copy()
summary_rows = []


# 6. Calculate errors and save each prediction.
for name, prediction in predictions.items():
    error = prediction - truth
    signed_relative_error = 100 * error / truth
    absolute_relative_error = np.abs(signed_relative_error)

    summary_rows.append({
        "model": name,
        "rmse_mn": np.sqrt(np.mean(error**2)) * 1000,
        "mean_relative_error_pct": absolute_relative_error.mean(),
        "worst_relative_error_pct": absolute_relative_error.max(),
    })

    column_name = name.lower().replace(" ", "_")

    results[f"{column_name}_force_n"] = prediction
    results[f"{column_name}_signed_error_pct"] = signed_relative_error

summary = pd.DataFrame(summary_rows)

print("\nHeld-out test results")
print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

summary.to_csv(
    output_folder / "force_benchmark_summary.csv",
    index=False,
)

results.to_csv(
    output_folder / "force_benchmark_predictions.csv",
    index=False,
)

(output_folder / "scaled_hertz_model.json").write_text(
    json.dumps({
        "gamma": gamma,
        "poisson_ratio": poisson_ratio,
        "fit_objective": "squared logarithmic force error",
        "training_rows": len(train),
    }, indent=2),
    encoding="utf-8",
)


# 7. Plot agreement and mean absolute error at each depth.
figure, axes = plt.subplots(1, 2, figsize=(12, 5))

upper = max(
    truth.max(),
    *(prediction.max() for prediction in predictions.values()),
) * 1000 * 1.05

for name, prediction in predictions.items():
    axes[0].scatter(
        truth * 1000,
        prediction * 1000,
        label=name,
        s=18,
        alpha=0.6,
    )

    error_by_depth = pd.DataFrame({
        "depth_mm": test["depth_mm"].round(8),
        "absolute_error_pct": 100 * np.abs(prediction - truth) / truth,
    }).groupby("depth_mm")["absolute_error_pct"].mean()

    axes[1].plot(
        error_by_depth.index,
        error_by_depth.values,
        marker="o",
        label=name,
    )

axes[0].plot(
    [0, upper],
    [0, upper],
    "k--",
    label="Exact agreement",
)

axes[0].set_xlim(0, upper)
axes[0].set_ylim(0, upper)
axes[0].set_aspect("equal")
axes[0].set_xlabel("SOFA force (mN)")
axes[0].set_ylabel("Predicted force (mN)")
axes[0].set_title("Held-out force predictions")

axes[1].set_xlabel("Depth (mm)")
axes[1].set_ylabel("Mean absolute relative error (%)")
axes[1].set_title("Test error at each depth")

for axis in axes:
    axis.grid(alpha=0.25)
    axis.legend()

figure.tight_layout()
figure.savefig(
    output_folder / "force_benchmark.png",
    dpi=160,
)

plt.show()