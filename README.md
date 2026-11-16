# haptics

A modular pipeline for 3D soft-tissue tactile pad simulation (using SOFA Framework FEM) and data-driven contact mechanics modeling.

---

## Overview

This repository models the elastic deformation and contact mechanics of curved tactile fingertips and soft sensor pads under normal indentation:
* **Core FEM Engine (`src/core/`)**: Generates 3D tetrahedral meshes and runs non-linear hyperelastic (Neo-Hookean) simulations in SOFA.
* **Phase 1 (`src/phase_1/`)**: Generates normal indentation datasets, fits stiffness-scaled power-law surrogate force models, and benchmarks against classical Hertzian contact theory.
* **Phase 2 (`src/phase_2/`)**: Extracts ground-truth circular contact radii from SOFA pressure fields and trains contact radius predictors.
* **Phase 3 (`src/phase_3/`)**: Extends circular contact predictors to rotated elliptical (oval) pads using geometric affine transformations.

---

## Project Structure

```text
├── config.json                     # Default circular pad configuration
├── config_oval.json                # Oval pad configuration (rotated at 30°)
├── requirements.txt                # Python environment dependencies
├── setup_and_run.py                # Environment configuration & runner
├── SIMULATION_GUIDE.md             # Detailed guide & validation checkpoint breakdown
│
├── data/                           # Simulation trajectories (.h5) & dataset CSVs
│   └── force_dataset/              # Tabular training/testing splits
│
├── models/
│   ├── phase_1/                    # Phase 1 force models, metrics & benchmark plots
│   ├── phase_2/                    # Phase 2 contact radius training data & artifacts
│   └── phase_3/                    # Phase 3 oval comparison plots & metrics
│
└── src/
    ├── core/                       # Shared simulation, meshing & verification engine
    │   ├── build_mesh.py           # 3D dome geometry generator & tetrahedral mesher
    │   ├── learn_sofa.py           # SOFA simulation runner
    │   ├── validate_results.py     # Independent FEM math auditor
    │   ├── inspect_results.py      # Results visualization
    │   └── compare_meshes.py       # Mesh convergence study
    │
    ├── phase_1/                    # Phase 1: Normal Force Modeling
    │   ├── generate_dataset.py
    │   ├── train_force.py
    │   └── benchmark_force.py
    │
    ├── phase_2/                    # Phase 2: Contact Radius Modeling
    │   ├── build_radius_dataset.py
    │   ├── train_radius.py
    │   └── predict_pressure_map.py
    │
    └── phase_3/                    # Phase 3: Oval & General Geometry
        ├── run_oval_case.py
        └── compare_oval_pressure.py
```

---

## Getting Started

### 1. Setup Environment
```bash
python setup_and_run.py
```

### 2. Run Single Simulation & Validation
```bash
python src/core/learn_sofa.py
python src/core/validate_results.py
```

### 3. Run Phase 1 Force Training
```bash
python src/phase_1/train_force.py
python src/phase_1/benchmark_force.py
```

### 4. Run Phase 3 Oval Comparison
```bash
python src/phase_3/run_oval_case.py
python src/phase_3/compare_oval_pressure.py
```
