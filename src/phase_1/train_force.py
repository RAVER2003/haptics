from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error


project = Path(__file__).resolve().parents[2]
dataset_folder = project / "data" / "force_dataset"
model_folder = project / "models" / "phase_1"
model_folder.mkdir(parents=True, exist_ok=True)


# 1. Read the tables.
train = pd.read_csv(dataset_folder / "train.csv")
test = pd.read_csv(dataset_folder / "test.csv")

columns = ["depth_mm", "stiffness_kpa", "radius_mm", "force_n"]

for name, table in [("Training", train), ("Test", test)]:
    values = table[columns].to_numpy(dtype=float)

    if table.empty or not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError(f"{name} data must contain positive finite values.")

train_pairs = set(zip(train["stiffness_kpa"], train["radius_mm"]))
test_pairs = set(zip(test["stiffness_kpa"], test["radius_mm"]))

if train_pairs & test_pairs:
    raise ValueError("Training and test material–shape combinations overlap.")

print("Training rows:", len(train))
print("Test rows:", len(test))


# 2. Prepare the inputs and target for logarithmic regression.
def make_features(table):
    return pd.DataFrame({
        "log_depth": np.log(table["depth_mm"] / 0.25),
        "log_radius": np.log(table["radius_mm"] / 15.0),
    })


x_train = make_features(train)

y_train = (
    np.log(train["force_n"])
    - np.log(train["stiffness_kpa"] / 40.0)
)


# 3. Fit using training data only.
regression = LinearRegression()
regression.fit(x_train, y_train)

c = float(np.exp(regression.intercept_))
alpha, beta = regression.coef_

if alpha <= 0:
    raise ValueError("The fitted depth exponent must be positive.")

print(f"\nc = {c:.8f} N")
print(f"alpha = {alpha:.6f}")
print(f"beta = {beta:.6f}")


# 4. Convert logarithmic predictions back into force.
def predict_force(table):
    log_scaled_force = regression.predict(make_features(table))

    return (
        np.exp(log_scaled_force)
        * table["stiffness_kpa"].to_numpy()
        / 40.0
    )


predictions = {}
metrics = {}

for name, table in [("train", train), ("test", test)]:
    prediction = predict_force(table)
    truth = table["force_n"]

    predictions[name] = prediction

    rmse = float(np.sqrt(mean_squared_error(truth, prediction)))
    mape = float(mean_absolute_percentage_error(truth, prediction) * 100)

    metrics[name] = {
        "rmse_n": rmse,
        "mean_absolute_relative_error_pct": mape,
    }

    print(f"\n{name.capitalize()} results")
    print(f"RMSE: {rmse * 1000:.4f} mN")
    print(f"Mean relative error: {mape:.2f}%")

test_results = test.copy()

test_results["predicted_force_n"] = predictions["test"]

test_results["relative_error_pct"] = (
    np.abs(test_results["predicted_force_n"] - test_results["force_n"])
    / test_results["force_n"]
    * 100
)

print("\nTen largest test errors:")

print(
    test_results.nlargest(10, "relative_error_pct")[
        [
            "depth_mm",
            "stiffness_kpa",
            "radius_mm",
            "force_n",
            "predicted_force_n",
            "relative_error_pct",
        ]
    ].to_string(index=False)
)

test_results.to_csv(
    model_folder / "force_test_predictions.csv",
    index=False,
)
# 5. Save the coefficients needed to reproduce predictions.
model = {
    "model_type": "stiffness_scaled_power_law",
    "c_n": c,
    "alpha": float(alpha),
    "beta": float(beta),
    "reference_depth_mm": 0.25,
    "reference_stiffness_kpa": 40.0,
    "reference_radius_mm": 15.0,
    "metrics": metrics,
}

(model_folder / "force_model.json").write_text(
    json.dumps(model, indent=2),
    encoding="utf-8",
)


# 6. Plot prediction accuracy.
figure, axes = plt.subplots(1, 2, figsize=(10, 4.5))

for axis, name, table in [
    (axes[0], "train", train),
    (axes[1], "test", test),
]:
    truth = table["force_n"].to_numpy() * 1000
    predicted = predictions[name] * 1000

    upper = max(truth.max(), predicted.max()) * 1.05

    axis.scatter(truth, predicted, alpha=0.7, s=20)
    axis.plot([0, upper], [0, upper], "k--")
    axis.set_xlim(0, upper)
    axis.set_ylim(0, upper)
    axis.set_aspect("equal")
    axis.set_xlabel("SOFA force (mN)")
    axis.set_ylabel("Predicted force (mN)")
    axis.set_title(name.capitalize())
    axis.grid(alpha=0.25)

figure.tight_layout()
figure.savefig(model_folder / "force_fit.png", dpi=160)
plt.show()