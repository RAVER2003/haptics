# Phase 5: my parallel dataset workflow

I run these commands from `src/phase_5` with my virtual environment active.

## Preview without simulation

```powershell
python generate_sliding_dataset.py --plan
```

I check the exact cases and frame counts before committing computation. The current plan has 16 training trajectories, 4 validation trajectories, 4 test trajectories, and 2 frictionless controls: 26 trajectories and 11,864 command frames. They are not 11,864 independent experiments.

## Start the batch manually

```powershell
python generate_sliding_dataset.py --workers 4
```

I run four separate SOFA processes. Each uses one numerical-library thread to avoid competing thread pools. This parallelizes independent trajectories, not frames within a trajectory. My default hardware has eight CPU cores; four workers leave headroom. I can use `--workers 2` if memory or responsiveness is a problem.

I write new results to `data/phase_5/dataset_v2`. Old `data/phase_5/dataset` results are not reused or mixed in. Automatic review blocked removal of the old directory; I can remove that old folder manually in File Explorer if I no longer need it. The separate mesh/step validation runs are outside both dataset folders.

I can start with one real trajectory if I want to inspect it before the full batch:

```powershell
python generate_sliding_dataset.py --split train --limit 1 --workers 1
```

This command DOES run the simulation. A later full run reuses a matching, verified completed case.

## Check installation without solving frames

```powershell
python generate_sliding_dataset.py --check-startup --workers 2
```

I initialize two scenes concurrently in temporary folders. They exit immediately after initialization and solve zero frames. This checks startup, not convergence of the new trajectories. This is the only SOFA check run during the code update; no new batch was launched.

## Progress, stop, and resume

Each case has `simulation.log`, showing the current frame and an approximate remaining time based on recent frames. Startup and first-frame timing can make the estimate inaccurate.

I press Ctrl+C in the generator terminal to stop its active subprocess trees. Accepted state is checkpointed every 50 frames. On restart, matching cases resume from that checkpoint; up to 49 recent frames may need recomputation. Completed output files use temporary writes and are independently checked before admission to the manifest.

I resume with the same command. I do not edit simulation code, material settings, or protocols between runs of the same dataset: input and source hashes intentionally reject incompatible reuse. A changed method needs a fresh output directory via `--output-dir`.

The operating system releases the dataset lock if the generator exits or crashes; I do not need to delete a stale lock file. I do not launch the old sequential generator on the same folder.

## What makes the new plan different

- I do not duplicate each parameter combination as both a one-cycle and a two-cycle run.
- I vary friction, pressing depth, sliding distance, and direction using deterministic stratified sampling.
- I include return paths, partial reversals, turns, and unloading while sliding. Partial reversals are distinct history tests, not repeated copies of a whole cycle.
- I include x/y and diagonal motions. Validation and test directions include intermediate angles.
- I retain short holds (five command intervals). This is a rate-independent quasistatic model, not a viscoelastic dwell simulation. Large hold slip is flagged for review.
- I bound each displacement increment at or below the maxima of the earlier reference protocol. Timing is a command parameter; these examples do not establish speed-dependent friction.
- I keep the material, flat geometry, 15 x 15 x 7 mesh, and contact penalties fixed. This dataset does not cover texture, adhesion, curved contact, or arbitrary materials.

## Outputs and quality checks

Each case folder contains:

- `case.json`: split, parameters, protocol hash and source hashes.
- `protocol.csv` and `settings.json`: exact inputs.
- `checkpoint_result.npz`: restart state after accepted frames.
- `sliding_result.npz` and `.csv`: raw mechanics and friction-history labels.
- `regional_targets.npz`: force-preserving 6 x 6 x 3 traction maps and regional/total forces.
- `complete.json`: validation measurements and output hashes.

The normal and tangential outputs are force per undeformed reference area. I do not call this deformed-area normal pressure. The original normal pressure is retained in the raw output.

Before a case enters a manifest, I check finite values, exact motion, force sums, normal-force signs, the Coulomb bound, elastic tangential-force consistency, nonnegative sliding dissipation, mechanical residuals, valid tetrahedra, the fixed backing, and complete release. I also check force conservation and the Coulomb bound after regional transfer.

`status.json` must say `complete: true` before I treat a full run as finished. The manifest may contain only successful cases while a run is still active or has failures. Limited runs use partial manifests/status. Separate split runs have separate status names; I rerun the default full command to assemble and verify the full dataset.

These checks detect inconsistencies; they do not prove mesh convergence for every new path. The existing regional normal-traction comparison does not establish regional tangential convergence. Flags, new direction changes and unloading paths need review after generation.

## Training rules

I keep each entire trajectory in one split, including all of its frames and any future augmented copies. I train on `train.csv`, choose settings on `validation.csv`, and reserve `test.csv` for the final evaluation. Frictionless controls are diagnostics and are excluded from those three splits.

Current-frame forces and friction states are targets, not inference inputs. If I use previous state as an input, I must evaluate closed-loop prediction using predicted state as well as any teacher-forced diagnostic. I balance stages/trajectories during training so holds or longer paths do not dominate merely by having more frames.

No model is trained by this generator.

## After my full dataset finishes

I run these commands from this phase_5 folder with my virtual environment active. I wait until dataset_v2/status.json says complete. Preparation checks file hashes and complete trajectories before writing learning files.

```powershell
python prepare_friction_dataset.py
python train_friction_model.py
python evaluate_friction_model.py --split validation
```

I inspect validation results before changing training settings. When I have fixed those settings, I run the final test and frictionless controls:

```powershell
python evaluate_friction_model.py --split test
python evaluate_friction_model.py --split control
python visualize_friction_model.py --split test
```

The viewer opens the worst test trajectory by default. Its slider moves through the saved frames. I can select a case with `--trajectory test_000`, or save a picture without a window using `--no-show`.

I find prepared sequences in data/phase_5/learning_dataset, the trained friction_model.pt in models/phase_5, and reports and pictures in models/phase_5/evaluation. Training uses CUDA when available; `--device cpu` selects CPU. My existing environment already has PyTorch, NumPy and Matplotlib.

## What I train

I supply seven inputs per frame: depth, x position, y position, their three changes since the previous command, and friction coefficient mu. The selected version 6 builds twelve memory features using six spring/slider travel scales in x and y, plus twelve normalized memory features that describe how close each state is to its sliding limit. These are command-derived features, not SOFA states or labels. Absolute x/y and the three increments are zeroed in the final readout. Increments still update memory; holding the same command leaves the prediction unchanged. A neural network with two 128-unit hidden layers maps the resulting 31 entries to 36 regions with tx, ty and normal tz. I define memory and layers directly in train_friction_model.py. Older checkpoints remain readable.

I rotate training trajectories by quarter turns, rotating both map locations and tangential vectors. All copies remain in training. This uses the square isotropic pad's symmetry approximately; the tetrahedral mesh can introduce directional differences. Validation and test remain original simulations.

I train against the simulation maps and their integrated total forces. I balance stages and whole trajectories in the loss. I choose the checkpoint using validation loss and never train on test or control trajectories. The loss number printed during training is not a percentage error.

Normal output is nonnegative. The magnitude of tangential traction is bounded by mu times normal traction. Outputs use force per reference area. These restrictions do not guarantee accurate predictions; I check that with held-out trajectories.

I multiply predicted normal traction by positive normalized pressing depth. This enforces zero output at nonpositive depth for this flat nonadhesive setup. I verified zero force at those depths in training and validation; I cannot reuse this rule blindly for adhesion or other geometries.

Frame percentage errors use a fixed 1 mN normal-load threshold. I report near-zero force RMSE separately. Pooled errors include every frame, so that threshold does not hide errors in the main map metrics. Earlier frame percentages used 0.001 mN and are not directly comparable.

My model uses command history only, including during evaluation. It receives no actual previous SOFA forces or deformations. For online use, I import FrictionPredictor from train_friction_model, call reset for a new independent trajectory, then call step(depth_mm, x_mm, y_mm, mu) in command order starting at zero. Each result contains a 6 by 6 by 3 traction map in Pa and a total force vector in N.

This model covers the fixed pad/material and sampled motion increments. It does not establish arbitrary geometry, speed effects, textures or adhesion. Its recurrent memory can depend on sampling; I must check new command step sizes before using them. Regional tangential mesh convergence still needs separate assessment.

If preparation reports review flags, I inspect those runs before choosing whether to use `--accept-review-flags`. I do not use that option just to hide a warning.

I can check the learning code without running any simulation or full training:

```powershell
python test_friction_learning.py
```

I can also audit the trained model on validation commands:

```powershell
python audit_friction_model.py
python visualize_friction_model.py --split validation
```

The audit compares batched predictions with one-frame-at-a-time predictions, inserts repeated holds, and halves motion increments. It checks model consistency; it does not replace a SOFA convergence study. The viewer now starts at the worst loaded frame in the chosen trajectory. I can select another initial frame with `--frame 100`.

The selected training settings are version 6, seed 42, learning rate 0.001, at most 800 epochs and patience 100. These are the defaults. The best saved checkpoint was epoch 312. More complex local-history variants did not improve the validation objective enough to replace this model. The test split remains reserved for a final evaluation after I stop changing the model.
