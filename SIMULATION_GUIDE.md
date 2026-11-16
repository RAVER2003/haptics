# Soft Pad Simulation & Dataset Guide

A concise, layman-friendly overview of how the simulation pipeline works, what each file does, the parameters, the Jacobian metric, and the physics validation checks.

---

## 1. File Usecases (What Each File Does)

| File | Location | Layman Purpose |
| :--- | :--- | :--- |
| **`config.json`** | `.` | **The Control Center.** Central file containing all physical dimensions, material properties, and mesh resolution settings. |
| **`build_mesh.py`** | `src/core/` | **The Architect.** Builds the 3D dome-shaped pad from scratch: generates $(x, y, z)$ coordinates and splits small cubes into 6 tetrahedra. |
| **`learn_sofa.py`** | `src/core/` | **The Simulator.** Runs SOFA physics: attaches the hyperelastic rubber material, pushes a flat plate up into the pad, solves for deformation, and saves results into an `.h5` file. |
| **`validate_results.py`** | `src/core/` | **The Independent Auditor.** Double-checks SOFA's output using independent pure-Python physics equations. Verifies that elements didn't collapse and all forces balance out. |
| **`inspect_results.py`** | `src/core/` | **The Inspector.** Reads the saved `.h5` simulation file and prints/plots human-readable metrics: peak pressure spot, total force curves, and displacement. |
| **`compare_meshes.py`** | `src/core/` | **The Quality Tester.** Compares a coarse mesh ($15 \times 15$) against a fine mesh ($19 \times 19$) to verify that mesh resolution is high enough to be scientifically trustworthy. |
| **`generate_dataset.py`** | `src/phase_1/` | **The Factory.** Automates running simulation sweeps across parameter combinations (stiffnesses and curve radii) to generate dataset CSVs. |
| **`train_force.py`** | `src/phase_1/` | **The Model Learner.** Fits a fast stiffness-scaled power-law surrogate formula to predict contact forces without running SOFA. |
| **`benchmark_force.py`** | `src/phase_1/` | **The Evaluator.** Compares the trained Phase 1 power-law model against classical Hertz contact theory. |

---

## 2. The "Jaccard" / Jacobian ($J$) Explained

*(Note: In continuum mechanics and FEM, this is called the **Jacobian determinant ($J$)**, often confused with the word Jaccard.)*

### What is it in simple words?
**$J$ is simply the volume ratio:**
$$J = \frac{\text{Current Volume of an Element}}{\text{Original Undeformed Volume}}$$

* **$J = 1.0$:** The element changed shape, but its volume stayed identical.
* **$J = 0.85$:** The element was compressed / squished by $15\%$.
* **$J > 1.0$:** The element stretched / expanded.
* **$J \le 0$ (The Danger Zone):** 
  * If $J = 0$, the tetrahedron was crushed flat like a pancake.
  * If $J < 0$, the tetrahedron flipped inside-out (like an umbrella in a gale).
  * **Validation Rule:** The validator checks that `jacobian.min() > 0` for every single element in every frame.

---

## 3. Physical Parameters Breakdown

### A. Pad Geometry
* **`width_mm` ($12.0\text{ mm}$):** The horizontal length and width of the square pad.
* **`backing_height_mm` ($8.0\text{ mm}$):** Height of the flat top surface glued to the rigid backing.
* **`curvature_radius_mm` ($13\text{--}17\text{ mm}$):** How rounded the fingertip underside is. A smaller radius creates a sharper dome; a larger radius makes it flatter.

### B. Mesh Resolution
* **`points_per_side` ($11, 15, \text{or } 19$):** Grid density in the horizontal plane ($19 \times 19 = 361$ columns).
* **`layers` ($5 \text{ or } 9$):** Number of vertical slices from the curved bottom to the flat backing. More layers = more accurate internal squish, but slower simulation.

### C. Material & Loading
* **`young_modulus_kpa` ($30\text{--}50\text{ kPa}$):** Material stiffness. $30\text{ kPa}$ is very soft silicone/skin; $50\text{ kPa}$ is slightly firmer rubber.
* **`poisson_ratio` ($0.35$):** Compressibility. When you press down, how much does the pad bulge sideways? (Ranges between $0$ for cork and $0.5$ for incompressible water/rubber).
* **`shear_modulus` ($\mu$):** Resistance against shearing, sliding layers, and twisting.
* **`lame_lambda` ($\lambda$):** Resistance against volume changes (bulk pressure).
* **`peak_depth_mm` ($0.15\text{--}0.25\text{ mm}$):** How far the flat indenter plate pushes upward into the pad.

---

## 4. Validation Checkpoints & What They Verify

When `validate_results.py` and `inspect_results.py` run, they perform 5 automated sanity checks:

### Check 1: Minimum Jacobian ($J > 0$)
* **What it checks:** Ensures no tetrahedral element inverted or crushed to zero volume.
* **Pass criteria:** Minimum $J$ across all elements is strictly positive (typically around $0.85\text{--}0.95$).

### Check 2: Free-Vertex Force Balance (Residual $\approx 0\text{ N}$)
* **What it checks:** At every unconstrained internal node, the elastic forces pulling inward must exactly equal the contact forces pushing outward.
* **Pass criteria:** Net out-of-balance force across all free nodes is within numerical tolerance ($< 10^{-7}\text{ N}$).

### Check 3: Global Newton's 3rd Law Balance (Error $\approx 0\text{ N}$)
* **What it checks:** Action equals reaction. The total upward force exerted by the contact plate must equal the total downward holding force exerted by the fixed backing mount.
* **Pass criteria:** $\mathbf{F}_{\text{plate}} + \mathbf{F}_{\text{backing}} = \mathbf{0}$ within numerical tolerance.

### Check 4: Rigid Backing Immobility
* **What it checks:** Ensures the fixed boundary condition never slipped or drifted during loading.
* **Pass criteria:** Maximum movement of backing nodes $< 10^{-12}\text{ m}$ (virtually zero).

### Check 5: Pressure-to-Force Consistency
* **What it checks:** Ensures the total normal force recorded by the simulation equals the mathematical sum of contact pressure multiplied by area over all skin patches ($\sum P_i A_i$).
* **Pass criteria:** Difference between summed pressure-forces and recorded normal force is $< 10^{-10}\text{ N}$.

