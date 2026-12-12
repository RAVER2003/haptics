# Phase 4: Geometry & Contact Simulation Guide

Welcome! This guide walks you through running, viewing, and comparing arbitrary 3D geometry contact simulations in Phase 4.

### Getting Started

Make sure your terminal is opened at the project root directory:

```powershell
cd "D:\2026\hand personal"
```

Activate your Python 3.12 virtual environment. If it is not active, you can simply replace `python` with `.\.venv\Scripts\python.exe` in any command below.

---

## Understanding the Two Setups

In Phase 4, contact between complex shapes and soft pads is evaluated under two complementary physical setups:

- **`shaped-rigid`**: A shaped, hard object (like a bump, ridge, or custom 3D model) presses down into a flat, soft rubber pad.
- **`shaped-soft`**: A flat, hard plate presses down onto a curved/shaped soft pad.

> **Good to know:**
> - The backing plate is held rigidly fixed in place throughout the press.
> - Each saved frame in the simulation represents a fully settled static mechanical equilibrium at that depth, not a dynamic video time step.
> - Use the **geometry preview** tools to examine raw starting shapes before contact. Use the **SOFA simulation** results to see actual material deformation and contact pressure.

---

## 1. Previewing Starting Geometries (No Simulation Needed)

Before running slow FEM physics, you can quickly visualize the 3D shapes and inspect height/gap maps to make sure everything looks right.

### View the 3D shapes at first contact (depth = 0 mm):

- **Shaped rigid object:**
  ```powershell
  python src/phase_4/build_geometry_inputs.py --setup shaped-rigid --depth-mm 0 --show-3d
  ```

- **Shaped soft pad:**
  ```powershell
  python src/phase_4/build_geometry_inputs.py --setup shaped-soft --depth-mm 0 --show-3d
  ```

> **Tip:** Change `--depth-mm 0` to `--depth-mm 0.25` (or any depth) to see where the objects will intersect before deformation happens.

### Inspect 2D height, gap, and coverage maps:
```powershell
python src/phase_4/build_geometry_inputs.py --setup shaped-rigid --show
```
*(Pass both `--show` and `--show-3d` together if you want to open both windows at once).*

These commands build preview images and save geometry arrays to `data/geometry_dataset/geometry_inputs.npz` (or `soft_geometry_inputs.npz`). They do **not** run SOFA.

**How to read the preview maps:**
- **Negative gap:** Shows geometric overlap with the undeformed surface. *(Note: overlap is purely geometric; it is not contact pressure).*
- **Coverage mask:** Shows where the rigid indenter sits over the sensor grid, not where contact forces have been solved yet.

---

## 2. Loading Your Own Custom 3D Object (.obj)

You can bring in your own 3D models! Just supply a triangulated `.obj` file and specify the units (e.g. `mm` or `m`):

```powershell
python src/phase_4/build_geometry_inputs.py --mesh "path/to/object.obj" --mesh-units mm --setup shaped-rigid --show-3d
```

- This processes your 3D mesh and replaces the default shaped-rigid geometry inputs.
- You can save to a custom file with `--output`:
  ```powershell
  python src/phase_4/build_geometry_inputs.py --mesh "path/to/object.obj" --mesh-units mm --setup shaped-rigid --output "data/geometry_dataset/my_object.npz" --show-3d
  ```

> **Mesh Requirements for SOFA:**
> - The mesh must be a **closed, watertight surface** with consistent outward normals (triangle winding) and no self-intersecting faces.
> - For the automatic paired `shaped-soft` conversion, the footprint currently needs to be rectangular.

---

## 3. Running Reference SOFA Simulations

Ready to simulate actual physics? These commands run the full SOFA finite element solver.

### Run shaped-rigid setup (hard bump on flat pad):
```powershell
python src/phase_4/run_geometry_case.py --setup shaped-rigid --show
```

### Run shaped-soft setup (flat plate on curved pad):
```powershell
python src/phase_4/run_geometry_case.py --setup shaped-soft --show
```

**What happens behind the scenes:**
- Both commands use `data/geometry_dataset/geometry_inputs.npz` by default (for `shaped-soft`, the runner automatically builds the matching soft shape from it).
- Results are saved to `shaped_press.h5` and `soft_shaped_press.h5`.
- Running these commands executes the FEM solver from scratch and replaces any existing result file of the same name.

---

## 4. Viewing Results (Without Rerunning the Simulation)

SOFA simulations take time, but once an `.h5` file is generated, you can inspect it instantly using `--view-only`.

### View pressure heatmaps, displacement, and force curves:
```powershell
python src/phase_4/run_geometry_case.py --setup shaped-rigid --view-only --show
python src/phase_4/run_geometry_case.py --setup shaped-soft --view-only --show
```

### View interactive 3D meshes:
```powershell
python src/phase_4/run_geometry_case.py --setup shaped-rigid --view-only --show-mesh
python src/phase_4/run_geometry_case.py --setup shaped-soft --view-only --show-mesh
```

**Interactive Controls:**
- Click and drag with your mouse to rotate the 3D model.
- Use the slider at the bottom to scrub through indentation depth frames (watch the pad compress and release!).

### Compare both setups side-by-side:
```powershell
python src/phase_4/compare_geometry_setups.py --show
```
This writes a comparison report to `models/phase_4/setup_comparison.json` and generates `setup_comparison.png`.

> **Note:** The differences shown here compare two distinct physical setups (`shaped-rigid` vs. `shaped-soft`), not prediction errors from a machine learning model.

---

## 5. Generating the Batch Dataset

To build a full dataset for training, you can run multiple geometric shapes across both setups in batches.

### Test run 1 geometry without physics (instant geometry prep):
```powershell
python src/phase_4/generate_geometry_dataset.py --prepare-only --limit 1
```

### Test run 1 geometry with SOFA physics (both setups):
```powershell
python src/phase_4/generate_geometry_dataset.py --limit 1
```

### Run the complete batch dataset:
```powershell
python src/phase_4/generate_geometry_dataset.py
```

> **Smart Resume:** You can safely stop and restart this command. It detects already completed cases and skips them automatically. If you modify a case's parameters, assign it a new case ID so it doesn't get skipped.

### Batch Breakdown:
| Split | Shapes | Simulations | Positive-loading frames |
|---|---:|---:|---:|
| **Training** | 8 | 16 | 160 |
| **Test** | 4 | 8 | 80 |

- **Shape Families:** Includes round bumps, oval bumps, twin bumps, and ridges.
- **Frames:** Each simulation records 26 frames, but only the 10 positive-loading frames (clear contact) enter the CSV dataset.
- **Output Files:** Manifests are saved to `data/geometry_dataset/batch/train.csv` and `data/geometry_dataset/batch/test.csv` (or `*_partial.csv` for limited runs). Full 3D pressure and displacement tensors remain stored in the respective `.h5` files.
- **Evaluation Note:** The test split uses novel dimensions within the same four shape families to test interpolation.

---

## 6. Inspecting Any Batch Case

You can inspect any individual case from the batch without rerunning SOFA. In the examples below, `train_round_0` is used as an illustration—swap it with any case name you want (e.g. `train_two_bumps_0`, `test_ridge_0`):

### View pressure and displacement:
- **Shaped-rigid:**
  ```powershell
  python src/phase_4/run_geometry_case.py --view-only --show --output "data/geometry_dataset/batch/train_round_0/shaped-rigid.h5"
  ```
- **Shaped-soft:**
  ```powershell
  python src/phase_4/run_geometry_case.py --view-only --show --output "data/geometry_dataset/batch/train_round_0/shaped-soft.h5"
  ```

### View the 3D deformed mesh:
```powershell
python src/phase_4/run_geometry_case.py --view-only --show-mesh --output "data/geometry_dataset/batch/train_round_0/shaped-rigid.h5"
python src/phase_4/run_geometry_case.py --view-only --show-mesh --output "data/geometry_dataset/batch/train_round_0/shaped-soft.h5"
```

### Compare the two setups for this specific case:
```powershell
python src/phase_4/compare_geometry_setups.py --rigid "data/geometry_dataset/batch/train_round_0/shaped-rigid.h5" --soft "data/geometry_dataset/batch/train_round_0/shaped-soft.h5" --output-dir "models/phase_4/train_round_0" --show
```

---

## 7. Previewing the Raw Geometry of a Batch Case

Each batch folder already contains a static image called `geometry_inputs_3d.png` which you can open directly in any image viewer.

If you want an interactive, rotatable 3D view, load its saved rigid mesh into the previewer. (Using a separate preview file path prevents accidentally overwriting your batch training inputs):

### Interactive 3D preview of shaped-rigid indenter:
```powershell
python src/phase_4/build_geometry_inputs.py --mesh "data/geometry_dataset/batch/train_round_0/rigid_mesh.npz" --mesh-units m --setup shaped-rigid --depth-mm 0 --output "data/geometry_dataset/previews/train_round_0_rigid.npz" --show-3d
```

### Interactive 3D preview of matching shaped-soft pad:
```powershell
python src/phase_4/build_geometry_inputs.py --mesh "data/geometry_dataset/batch/train_round_0/rigid_mesh.npz" --mesh-units m --setup shaped-soft --depth-mm 0 --output "data/geometry_dataset/previews/train_round_0_soft.npz" --show-3d
```
*(Notice `--mesh-units m`: batch meshes are stored in meters, so remember to specify `m` here).*

---

## 8. Quick Reference: Saved Plots and Images

Every case folder saves several useful plots that you can check at any time:

| File Name | What It Shows |
|---|---|
| `geometry_inputs.png` | 2D color maps of starting surface heights, initial gaps, and indenter coverage. |
| `geometry_inputs_3d.png` | 3D visual preview of the rigid indenter hovering over the soft pad. |
| `shaped-rigid.png` | Full simulation summary: force curve, 2D pressure map, and displacement. |
| `shaped-soft.png` | Simulation summary for the inverted `shaped-soft` setup. |
| `shaped-rigid_mesh.png` | Snapshot of the 3D deformed tetrahedral mesh. |
| `shaped-soft_mesh.png` | Snapshot of the 3D deformed mesh for the soft-shaped setup. |

---

## 9. Inspecting Earlier Circular & Oval Runs (Phase 1–3)

If you need to inspect the original single-curvature spherical or oval simulation runs from earlier phases (`data/press_*.h5`), use the core inspector:

### Inspect the most recent circular/oval simulation:
```powershell
python src/core/inspect_results.py
```

### Inspect a specific file and frame number:
```powershell
python src/core/inspect_results.py "data/press_EXAMPLE.h5" --frame 11
```

> **Heads Up:** For Phase 4 arbitrary geometry files, always use the Phase 4 viewer (`run_geometry_case.py --view-only`), because Phase 4 records rich 2D spatial maps rather than single scalar radius metrics.

---

## 10. Key Physical Concepts: How to Interpret Results

When looking at simulation plots and heatmaps, keep these basic principles in mind:

- **Contact Pressure:** Measures the direct normal squeeze where the rigid indenter physically touches the soft skin. If an area isn't touching, its contact pressure is zero.
- **Displacement:** Measures how far material points have moved from their resting position. Surrounding areas can bulge or get dragged downward even when nothing is touching them directly (meaning a patch can have high displacement but zero contact pressure!).
- **Pressure vs. Stress:** Contact pressure is the external reaction force per unit area on the skin. Internal stress is the tension/compression inside the bulk 3D material.
- **Simulation vs. Machine Learning:** The scripts in this folder generate high-fidelity ground truth data using SOFA finite element physics. They provide the training and evaluation targets for surrogate ML models.

## 11. I build the pressure arrays and train a first baseline

I assemble the completed simulation data:

```powershell
python src/phase_4/build_pressure_dataset.py
```

## 13. Train the final neural network

```powershell
python src/phase_4/train_neural_pressure.py
```

I train the neural network on all training frames, then evaluate the separate test set. This training file is standalone. It defines its own neural network, feature preparation, and evaluation functions. It needs the prepared datasets but does not import the comparison script or require its results file.

I find the trained model in `models/phase_4/patch_pressure_model.joblib`, results in `neural_pressure_results.json`, and test maps in `patch_pressure_test_predictions.npz`. Rerunning replaces these files. I keep the existing model filenames so other code can still load them.

I predict normal pressure and vertical traction separately. I integrate vertical traction over reference patch areas for vertical force. My model supports the same grid and material as training. These tests cover new variants of known families, not arbitrary objects.

## 14. View neural-network pressure maps

I open the saved test predictions beside SOFA:

```powershell
python src/phase_4/visualize_neural_pressure.py
```

I choose a shape and setup on the right, then move the depth-step slider. I see the SOFA map, predicted map, their difference, and both force curves. Both pressure maps share a colour scale, fixed across the selected trajectory. The viewer starts at the worst test frame. These maps show contact pressure on the reference grid, not the deformed mesh.

I save the example images without opening a window:

```powershell
python src/phase_4/visualize_neural_pressure.py --no-show
```

I find four `neural_pressure_*.png` images in `models/phase_4`: the worst frame, a typical frame, and a two-bump example for each setup. This uses existing data and predictions; it does not train or simulate anything.


## 15. Train with more varied geometry

I generate an asymmetric pair and an unequal triplet in both physical setups:

```powershell
python src/phase_4/generate_diverse_pressure_data.py
```

I add these 40 positive-loading frames to the original 160 training frames. The existing test, three-bump case, and four-bump case are excluded from fitting. I train with four quarter-turn orientations:

```powershell
python src/phase_4/train_augmented_pressure.py --expanded
```

I find this run in `models/phase_4/diverse_nn`. This script is standalone and does not import another training script. These are development results; checking them repeatedly is not a substitute for a fresh final test.

## 16. GPU transformer training

I install the optional GPU dependency in my active environment:

```powershell
python -m pip install -r src/phase_4/requirements_gpu.txt
```

I train the standalone two-layer pressure transformer with whole-geometry validation:

```powershell
python src/phase_4/train_pressure_transformer.py --epochs 100
```

I find its checkpoint and results in `models/phase_4/transformer`. It uses the original training geometries with quarter-turn augmentation. A transformer is experimental here, not automatically the accepted model. I check its results before using it.
