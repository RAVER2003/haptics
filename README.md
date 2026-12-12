# Haptics: Soft Tactile Pad Simulation & Contact Modeling

Hi! This repository contains my project on modeling how a soft, curved fingertip pad behaves when it presses against a flat surface. 

Simulating soft materials in 3D using finite element physics (SOFA) takes seconds or minutes, which is far too slow for real-time robotic hands or haptic feedback. My goal here is to take high-fidelity 3D FEM simulations, understand the contact mechanics, and turn them into super-fast surrogate models that can predict contact forces, contact radius, and the full surface pressure map in **microseconds**.

---

## 1. Folder Structure & Files Overview

Here is how I organized everything in the project:

```text
├── config.json                     # Master configuration for pad dimensions & material
├── config_oval.json                # Configuration for non-symmetric / oval pad experiments
├── requirements.txt                # Exact Python dependencies for the project
├── setup_and_run.py                # Auto-creates the Python 3.12 virtual environment & runs simulation
│
├── data/                           # Simulation output trajectory files (.h5)
│   └── force_dataset/              # Tabular training & testing CSV files for ML models
│
├── models/
│   ├── phase_1/                    # Phase 1 trained force formulas, metrics & comparison plots
│   └── phase_2/                    # Phase 2 trained radius models, joblib pipelines & pressure plots
│
├── docs/
│   └── images/                     # Rendered visuals of the 3D mesh and SOFA inspection plots
│
└── src/
    ├── core/                       # Shared 3D simulation, geometry & verification engine
    │   ├── build_mesh.py           # 3D dome geometry generator & tetrahedral mesher
    │   ├── learn_sofa.py           # Main SOFA FEM simulation script
    │   ├── validate_results.py     # Independent continuum mechanics auditor
    │   ├── inspect_results.py      # Results visualizer & pressure heatmap plotter
    │   └── compare_meshes.py       # Mesh resolution convergence tester (coarse vs. fine)
    │
    ├── phase_1/                    # Phase 1: Pure Normal Force Modeling
    │   ├── generate_dataset.py     # Automates batch simulation sweeps
    │   ├── train_force.py          # Trains the stiffness-scaled power-law force formula
    │   └── benchmark_force.py      # Benchmarks Phase 1 against classical Hertz theory
    │
    └── phase_2/                    # Phase 2: Contact Radius & Pressure Map Modeling
        ├── build_radius_dataset.py # Fits true ground-truth contact radius using optimization
        ├── train_radius_model.py   # Fits a power-law radius formula
        ├── compare_radius_models.py# Compares linear vs. quadratic polynomial radius models
        ├── train_quadratic_radius.py# Trains the final quadratic Ridge pipeline
        ├── evaluate_pressure_model.py# Evaluates 2D pressure reconstruction on test pads
        ├── diagnose_pressure_errors.py# Dissects worst-case pressure discrepancies
        └── predict_pressure_map.py # Instant microsecond predictor for force, radius & pressure map
```

---

### Understanding the Data Folder (`data/`)

* **What's inside?** The `data/` folder contains raw `.h5` (HDF5 binary) files saved from each SOFA simulation run.
* **The "ID Badge" Header:** Even though the files look like random timestamped names (e.g. `press_20261116_183539_965889.h5`), each file contains an embedded metadata header (`file.attrs["input_config_json"]`). This header stores the exact JSON configuration used to create that run—including width, height, curvature radius, stiffness, Poisson's ratio, and peak depth.
* **Why this matters:** I don't have to guess or hardcode file paths. Any script can inspect the `.h5` files, read the embedded header, and instantly know which physical pad configuration generated that data.
* **`data/force_dataset/`**: Contains `train.csv` and `test.csv`, which are clean tabular datasets extracted from these `.h5` trajectories.

---

### Understanding the Models Folder (`models/`)

The `models/` directory stores the fruits of my machine learning and modeling work, neatly segregated by project phase:
* **`models/phase_1/`**: Contains the saved force formula coefficients (`force_model.json`), benchmark comparisons against classical Hertz contact theory (`scaled_hertz_model.json`), CSVs of test predictions, and visual scatter plots (`force_fit.png`, `force_benchmark.png`).
* **`models/phase_2/`**: Contains the radius dataset (`radius_training.csv`), the trained quadratic model pipeline (`radius_quadratic.joblib`), model comparison summaries, and visual pressure reconstruction plots (`radius_fit.png`, `pressure_worst_test_case_quadratic.png`).

---

### The Core Engine (`src/core/`)

These 5 scripts are the foundational engine that everything else relies on:

#### 1. `build_mesh.py` (The Architect)
* Takes dimensions from `config.json` ($12\text{ mm}$ width, $8\text{ mm}$ backing height, $15\text{ mm}$ curvature radius).
* Generates the 3D dome geometry: the bottom surface is curved upward like a paraboloid dome ($z = \frac{x^2+y^2}{2R}$), and the top surface is flat ($z = 8\text{ mm}$).
* Divides every small 3D box into **6 tetrahedra** (using the 6 permutations of the $x, y, z$ axes).
* Checks the determinant of each tetrahedron to ensure it has a **positive orientation** (so it's not inside-out).
* Exports the arrays: `vertices` (3D points), `tetrahedra` (node connections), `surface_ids` (bottom skin nodes), and `fixed_ids` (top backing plate nodes).

![3D Mesh Visualization](docs/images/mesh_3d.png)

#### 2. `learn_sofa.py` (The Simulator)
* Imports the mesh arrays from `build_mesh.py`.
* Configures the SOFA simulation scene graph:
  * **Material Law:** Attaches a non-linear hyperelastic material (**Neo-Hookean**) using shear modulus $\mu$ and Lamé parameter $\lambda$.
  * **Boundary Constraint:** Clamps the 121 top backing nodes in place (`FixedProjectiveConstraint`).
  * **Contact Model:** Attaches virtual contact springs (`PlaneForceField`) to each bottom surface node.
  * **Solvers:** Uses `NewtonRaphsonSolver`, `StaticSolver`, and `SparseLDLSolver` to find mechanical equilibrium at every step.
* Moves a flat indenter plate upward into the pad in progressive depth increments, solving for deformation and recording node positions, contact pressures, and normal reaction forces into a timestamped `.h5` file.

#### 3. `validate_results.py` (The Independent Auditor)
* Never blindly trust a simulation! This script reads the saved `.h5` file and independently calculates continuum mechanics equations in pure NumPy from scratch:
  * Calculates the deformation gradient $\mathbf{F} = \mathbf{D}_s \mathbf{D}_m^{-1}$.
  * Computes the Jacobian volume ratio $J = \det(\mathbf{F})$.
  * Evaluates the First Piola-Kirchhoff stress tensor $\mathbf{P} = \mu \mathbf{F} + (\lambda \ln J - \mu)\mathbf{F}^{-T}$.
  * Assembles internal elastic forces on every node and verifies static equilibrium.

#### 4. `inspect_results.py` (The Inspector)
* Opens the latest `.h5` file and performs quick sanity checks:
  * Verifies the backing plate stayed completely immobile ($< 10^{-12}\text{ m}$).
  * Checks that integrating contact pressure over patch areas ($\sum P_i A_i$) strictly matches the recorded normal force.
  * Finds the patch with the highest peak pressure.
* Plots the normal force loading curve and the 2D surface contact pressure heatmap at maximum depth:

![Simulation Inspection Heatmap](docs/images/inspect_heatmap.png)

#### 5. `compare_meshes.py` (The Mesh Convergence Tester)
* Compares a coarse mesh ($15 \times 15$ grid) against a fine mesh ($19 \times 19$ grid) under the exact same loading conditions.
* Checks relative force differences and area-weighted pressure differences to prove that the simulation results have converged and are scientifically reliable.

---

### The 5 Physics Validation Checkpoints & What They Verify

When I run `validate_results.py` and `inspect_results.py`, I test each frame against 5 strict physical criteria before I allow that data into any training set:

#### Check 1: Minimum Jacobian ($J > 0$) — The Volume Squish Ratio
* **What is $J$ in plain English?** It is simply the volume change ratio:
  $$J = \frac{\text{Current Deformed Volume of an Element}}{\text{Original Undeformed Volume}}$$
* **How to interpret $J$:**
  * **$J = 1.0$:** The element changed shape, but its volume stayed identical.
  * **$J = 0.85$:** The element was compressed / squished down by $15\%$.
  * **$J > 1.0$:** The element stretched / expanded.
  * **$J \le 0$ (The Danger Zone):** If $J = 0$, the tetrahedron was crushed flat like a pancake. If $J < 0$, the tetrahedron flipped inside-out (like an umbrella in a hurricane).
* **Pass criteria:** I require `jacobian.min() > 0` across all 2,400 elements in every single frame (typically around $0.85\text{--}0.95$).

#### Check 2: Free-Vertex Force Balance (Residual $\approx 0\text{ N}$)
* **What it checks:** In static equilibrium, the pad is at rest. That means at every unconstrained (free) internal node, the internal elastic forces pulling inward must exactly equal the contact forces pushing outward ($\mathbf{F}_{\text{elastic}} = \mathbf{F}_{\text{contact}}$).
* **Pass criteria:** The residual net force on free nodes must be within numerical precision ($< 10^{-7}\text{ N}$).

#### Check 3: Global Newton's 3rd Law Balance (Error $\approx 0\text{ N}$)
* **What it checks:** Action equals reaction! The total upward force exerted by the contact plate must equal the total downward holding force exerted by the fixed backing mount:
  $$\mathbf{F}_{\text{plate}} + \mathbf{F}_{\text{backing}} = \mathbf{0}$$
* **Pass criteria:** Discrepancy between plate force and support reaction is within numerical tolerance ($< 10^{-7}\text{ N}$).

#### Check 4: Rigid Backing Immobility
* **What it checks:** Ensures that the top boundary condition never slipped or drifted during loading.
* **Pass criteria:** Maximum displacement of backing nodes is $< 10^{-12}\text{ m}$ (virtually zero).

#### Check 5: Pressure-to-Force Consistency
* **What it checks:** Ensures that integrating contact pressure over patch areas ($\sum P_i A_i$) strictly matches the recorded normal force $F$.
* **Pass criteria:** Difference between summed pressure-forces and recorded normal force is $< 10^{-10}\text{ N}$.

---

### Physical Parameters Breakdown

Here is a quick-reference guide to the physical knobs and settings in my configuration files:

#### A. Pad Geometry
* **`width_mm` ($12.0\text{ mm}$):** The horizontal length and width of the square pad.
* **`backing_height_mm` ($8.0\text{ mm}$):** Height of the flat top surface glued to the rigid backing.
* **`curvature_radius_mm` ($13\text{--}17\text{ mm}$):** How rounded the fingertip underside is. A smaller radius creates a sharper dome; a larger radius makes it flatter.

#### B. Mesh Resolution
* **`points_per_side` ($11, 15, \text{or } 19$):** Grid density in the horizontal plane ($19 \times 19 = 361$ columns).
* **`layers` ($5 \text{ or } 9$):** Number of vertical slices from the curved bottom to the flat backing. More layers = more accurate internal squish, but slower simulation.

#### C. Material & Loading
* **`young_modulus_kpa` ($30\text{--}50\text{ kPa}$):** Material stiffness. $30\text{ kPa}$ is very soft silicone/skin; $50\text{ kPa}$ is slightly firmer rubber.
* **`poisson_ratio` ($0.35$):** Compressibility. When you press down, how much does the pad bulge sideways? (Ranges between $0$ for cork and $0.5$ for completely incompressible rubber/water).
* **`shear_modulus` ($\mu$):** Resistance against shearing, sliding layers, and twisting ($\mu = \frac{E}{2(1+\nu)} \approx 14.8\text{ kPa}$).
* **`lame_lambda` ($\lambda$):** Resistance against volume changes / hydrostatic pressure ($\lambda \approx 34.6\text{ kPa}$).
* **`peak_depth_mm` ($0.15\text{--}0.40\text{ mm}$):** How far the flat indenter plate pushes upward into the pad.

---

## 2. Project Phase 1: Normal Force Modeling (Circular Pads)

In Phase 1, I focused on predicting the **Total Normal Force ($F$)** produced when a curved circular pad is pressed by a flat plate.

### The Problem & Ideation
In real life, rubber pads are non-linear. Classical Hertzian contact theory assumes small deformations on an infinite half-space, which fails on thin silicone pads with rigid backings. But full FEM simulations are too slow. I wanted a closed-form formula that I can evaluate in under a microsecond.

### Step 1: Batch Dataset Generation (`generate_dataset.py`)
To train a machine learning model, I needed a diverse dataset. I wrote `src/phase_1/generate_dataset.py` to automate running multiple SOFA simulations across combinations of:
* **Stiffness ($E$):** $20, 30, 40, 50, 60\text{ kPa}$ for training; $25, 35, 45, 55\text{ kPa}$ for testing.
* **Curvature Radius ($R$):** $12.0, 13.5, 15.0, 16.5, 18.0\text{ mm}$ for training; $12.75, 14.25, 15.75, 17.25\text{ mm}$ for testing.
* **Depths ($d$):** 10 loading increments up to $0.40\text{ mm}$ depth.

**No Data Leakage:** Notice that the test stiffnesses and radii were **never seen** during training!
* **Training set:** $5 \text{ stiffnesses} \times 5 \text{ radii} \times 10 \text{ depths} = \mathbf{250\text{ samples}}$.
* **Test set:** $4 \text{ stiffnesses} \times 4 \text{ radii} \times 10 \text{ depths} = \mathbf{160\text{ samples}}$.

### Step 2: Training the Force Model (`train_force.py`)
Inspired by contact mechanics, I formulated a **Stiffness-Scaled Power-Law Model**:

$$F = c \cdot \left(\frac{E}{E_0}\right) \cdot \left(\frac{d}{d_0}\right)^\alpha \cdot \left(\frac{R}{R_0}\right)^\beta$$

where $E_0 = 40\text{ kPa}$, $d_0 = 0.25\text{ mm}$, and $R_0 = 15\text{ mm}$ are baseline normalization constants.

**The Math Trick:** Taking the natural logarithm ($\ln$) turns this non-linear equation into a straight line:
$$\ln\left(\frac{F}{E / E_0}\right) = \ln(c) + \alpha \ln\left(\frac{d}{d_0}\right) + \beta \ln\left(\frac{R}{R_0}\right)$$

I fitted this using standard linear regression in `src/phase_1/train_force.py`. 

#### Learned Coefficients:
* Base force multiplier: $c \approx 0.03666\text{ N}$ ($36.66\text{ mN}$)
* Depth exponent: $\alpha \approx 1.545$ (very close to Hertz's $1.5$ power!)
* Radius exponent: $\beta \approx 0.568$ (very close to Hertz's $0.5$ power!)

#### Performance Results:
* **Train RMSE:** $0.572\text{ mN}$ (Mean relative error: **$1.36\%$**)
* **Held-out Test RMSE:** $0.531\text{ mN}$ (Mean relative error: **$1.32\%$**)

![Phase 1 Force Fit](models/phase_1/force_fit.png)

### Step 3: Benchmarking Against Physics Theory (`benchmark_force.py`)
In `src/phase_1/benchmark_force.py`, I benchmarked my power-law formula against classical physics models on the unseen test set:

1. **Classical Hertz Theory:** $F = \frac{4}{3} E^* R^{0.5} d^{1.5}$
   * *Mean relative error:* **$18.51\%$** (Hertz significantly underestimates force because the pad is thin and feels the rigid backing).
2. **Scaled Hertz:** Adds an optimal multiplier ($\gamma = 1.227$) to fix Hertz's underestimation.
   * *Mean relative error:* **$2.97\%$**
3. **My Power-Law Model:**
   * *Mean relative error:* **$1.32\%$** (Worst case error only $3.85\%$)

![Phase 1 Benchmark](models/phase_1/force_benchmark.png)

---

## 3. Project Phase 2: Contact Radius & Pressure Map Modeling

Knowing the total force is only half the story in haptics. When a robotic finger touches something, it needs to know:
1. **What is the contact radius ($a$)?** (How wide is the circular touch footprint?)
2. **What does the full 2D pressure map look like across the skin?**

Here is how I solved this, file by file in sequence:

### Sequence of Access & Pipeline

```text
[ SOFA Simulation Trajectories (.h5) ]
                  |
                  v
       build_radius_dataset.py       <-- Extracts ground-truth contact radius using 1D optimization
                  |
                  v  (radius_training.csv)
       train_radius_model.py         <-- Initial power-law radius formula (~1.5% error)
                  |
                  v
       compare_radius_models.py      <-- Cross-validation: linear vs. quadratic polynomial
                  |
                  v
       train_quadratic_radius.py     <-- Trains final quadratic model (saves radius_quadratic.joblib)
                  |
                  v
       predict_pressure_map.py       <-- The Calculation Engine: joins Phase 1 + Phase 2 models
                  |
                  v (imported & evaluated by)
       evaluate_pressure_model.py    <-- The Examiner: tests predict_pressure_map on 160 unseen frames
                  |
                  v
       diagnose_pressure_errors.py   <-- Dissects worst-case errors & creates visualization
```

---

### Step 1: Extracting Ground-Truth Radius (`build_radius_dataset.py`)
SOFA gives me 121 discrete pressure values, but no single "contact radius" number. 

To find the true radius for each frame, I used an iterative mathematical optimization:
1. According to contact mechanics, pressure under a spherical contact drops off as:
   $$P(r) = P_0 \sqrt{\max\left(0, 1 - (r/a)^2\right)}$$
2. For any candidate radius $a$, I compute this profile and scale $P_0$ so its integral matches SOFA's total force.
3. I compare the trial pressure map with SOFA's actual pressure map at all 121 patches and compute the squared difference.
4. Using SciPy's `minimize_scalar` optimizer, I find the **exact radius $a$ that minimizes the mismatch**.
5. The fitted radii are saved to `models/phase_2/radius_training.csv`.

---

### Step 2: Training the Initial Radius Model (`train_radius_model.py`)
From geometry, contact radius starts roughly as $a_0 = \sqrt{d \cdot R}$. 

In `train_radius_model.py`, I trained a correction multiplier:
$$a = \sqrt{d \cdot R} \cdot \exp\left(b_0 + b_d \ln(d/d_0) + b_E \ln(E/E_0) + b_R \ln(R/R_0)\right)$$

* **Result:** Achieved a mean relative radius error of **$1.53\%$**.

![Phase 2 Radius Fit](models/phase_2/radius_fit.png)

---

### Step 3: Comparing Model Formulations (`compare_radius_models.py`)
While a $1.53\%$ radius error sounds great, what happens when you use that radius to reconstruct the pressure map?
* In `src/phase_2/compare_radius_models.py`, I tested a linear correction vs. a **Degree-2 Quadratic Polynomial (with Ridge regularisation)** across 5 cross-validation folds:

| Model Candidate | Mean Radius Error | Mean Pressure Error | Worst-Case Pressure Error |
| :--- | :---: | :---: | :---: |
| **Linear Correction (Power-Law)** | $1.53\%$ | $7.35\%$ | **$110.08\%$** (Unacceptable spike!) |
| **Quadratic Correction (Degree 2)** | $1.61\%$ | **$5.39\%$** | **$21.82\%$** (Dramatic 5x reduction in peak error) |

The quadratic model captures the cross-coupling between depth and curvature when the pad squashes against the rigid backing, preventing giant pressure errors at shallow depths.

---

### Step 4: Training the Final Quadratic Pipeline (`train_quadratic_radius.py`)
In `train_quadratic_radius.py`, I trained the winning quadratic pipeline on all training data using:
```python
pipeline = make_pipeline(
    PolynomialFeatures(degree=2, include_bias=False),
    StandardScaler(),
    Ridge(alpha=0.1),
)
```
The fitted pipeline and metadata are saved to `models/phase_2/radius_quadratic.joblib`.

---

### Step 5: The Master Prediction Engine (`predict_pressure_map.py`)

This file is the **ultimate calculator** that unites everything from Phase 1 and Phase 2 into a single deployable module. 

Instead of running slow FEM simulations, I give it 3 numbers:
1. Indentation depth $d$ (e.g. $0.25\text{ mm}$)
2. Material stiffness $E$ (e.g. $45\text{ kPa}$)
3. Curvature radius $R$ (e.g. $14.25\text{ mm}$)

And in **under 50 microseconds**, it executes a 3-step internal pipeline:

```text
                       [ Inputs: d, E, R ]
                                |
        +-----------------------+-----------------------+
        |                                               |
        v (Phase 1 Model)                               v (Phase 2 Model)
Step 5A: Predict Total Force F                  Step 5B: Predict Contact Radius a
  F = c * (E/E0) * d^1.5 * R^0.5                  a = sqrt(d*R) * exp(quadratic_model)
  e.g. F = 0.050 N                                e.g. a = 1.82 mm
        |                                               |
        +-----------------------+-----------------------+
                                |
                                v
               Step 5C: Paint the 2D Pressure Map
         For every patch at distance r from the center:
           weight = sqrt(max(0, 1 - (r / a)^2))
           Pressure = F * (weight / total_weight)
                                |
                                v
       [ Returns: Force (N), Radius (mm), and 121 Pressure Values (Pa) ]
```

```python
force, contact_radius, pressure_map = predict_pressure_map(
    depth_mm=0.25,
    stiffness_kpa=45.0,
    curvature_radius_mm=14.25,
    surface_xy_m=surface_coordinates,
    patch_areas_m2=patch_areas,
)
```

---

### Step 6: Testing & Grading with the Examiner (`evaluate_pressure_model.py`)

How do I know `predict_pressure_map.py` actually works on brand-new pads it never trained on? 

**`evaluate_pressure_model.py` is the teacher that grades the calculator.** 
* It **directly imports** `predict_pressure_map`:
  ```python
  from phase_2.predict_pressure_map import predict_pressure_map
  ```
* It loops through all **160 unseen test simulation frames** from `data/force_dataset/test.csv`.
* For every test frame, it runs `predict_pressure_map` and compares the output against true SOFA simulation physics across 3 tests:
  1. **Force Error:** How close was the total push force? $\rightarrow$ **$1.32\%$ mean error**.
  2. **Pressure Error:** How close were the 121 pressure numbers? $\rightarrow$ **$5.17\%$ mean error**.
  3. **Footprint Overlap (IoU):** Did the predicted contact circle match the true contact circle? $\rightarrow$ **$94.70\%$ IoU overlap!**

#### Visualizing the Single Worst Mistake:
The evaluation script tracks the worst-performing frame out of all 160 test runs, saves the metrics to `models/phase_2/pressure_test_predictions_quadratic.csv`, and generates a 3-panel diagnostic plot comparing the true SOFA pressure, the predicted pressure, and the exact difference map ($P_{\text{pred}} - P_{\text{SOFA}}$):

![Phase 2 Worst Test Case Comparison](models/phase_2/pressure_worst_test_case_quadratic.png)

---

## 4. How to Run the Code

Make sure your environment is installed:
```bash
pip install -r requirements.txt
```

### Running Core Simulation & Validation:
```bash
python src/core/learn_sofa.py
python src/core/validate_results.py
python src/core/inspect_results.py
```

### Running Phase 1 (Force Model):
```bash
python src/phase_1/train_force.py
python src/phase_1/benchmark_force.py
```

### Running Phase 2 (Radius & Pressure Map):
```bash
python src/phase_2/build_radius_dataset.py
python src/phase_2/train_quadratic_radius.py
python src/phase_2/evaluate_pressure_model.py
```
