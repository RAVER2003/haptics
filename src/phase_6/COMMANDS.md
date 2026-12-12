# My Phase 6 commands

I use Phase 6 to test new surface shapes and multiple contact regions with friction. These files start the geometry and mechanics validation. They do not train a generalized model yet.

I run these commands with my existing virtual environment active:

```powershell
cd "D:\2026\hand personal\src\phase_6"
```

## I inspect the two setups

I put two bumps on the rigid object:

```powershell
python build_geometry.py --family two_bumps --setup shaped_rigid
python visualize_geometry.py
```

I put two bumps on the soft pad, with a flat rigid object:

```powershell
python build_geometry.py --family two_bumps --setup shaped_soft
python visualize_geometry.py --geometry "D:\2026\hand personal\data\phase_6\pilots\two_bumps_shaped_soft\geometry.npz"
```

I can choose flat, dome, oval, two_bumps, ridge, groove, or ring. I can set `--angle 30` and `--amplitude-mm 0.3`. The angle rotates the shape profile before the run; it is not twisting motion during contact. The object moves upward in +z toward the pad. The pad backing is fixed at z = 8 mm. Geometry previews show undeformed surfaces, not pressure or simulation output.

I keep the 15 by 15 by 7 mesh initially so I can compare with Phase 5. I have not established that this resolution is enough for the new shapes.

## I check startup without solving

```powershell
python run_geometry_sliding.py --startup-check
python run_geometry_sliding.py --geometry "D:\2026\hand personal\data\phase_6\pilots\two_bumps_shaped_soft\geometry.npz" --startup-check
```

These commands initialize SOFA and exit. They do not simulate motion or write training labels.

## I run a tiny mechanical pilot first

```powershell
python run_geometry_sliding.py --smoke
python visualize_results.py --run "D:\2026\hand personal\data\phase_6\pilots\two_bumps_shaped_rigid\smoke_result.npz"
```

The smoke pilot presses and slides only 0.006 mm. It checks the new solver path; it is not training data. It still solves equilibrium and can take time.

After the small pilot succeeds, I run the ordinary pilot:

```powershell
python run_geometry_sliding.py
python visualize_results.py
```

I run the other setup with the same movement:

```powershell
python run_geometry_sliding.py --geometry "D:\2026\hand personal\data\phase_6\pilots\two_bumps_shaped_soft\geometry.npz"
python visualize_results.py --run "D:\2026\hand personal\data\phase_6\pilots\two_bumps_shaped_soft\pilot_result.npz"
```

The default pilot uses mu = 0.3, E = 40 kPa, depth = 0.12 mm, and sliding distance = 0.12 mm at 30 degrees. I can change these with `--mu`, `--young-kpa`, `--depth-mm`, `--distance-mm`, and `--angle`. Motion increments stay at or below 0.003 mm in depth and 0.006 mm sideways. Timing is only a command label in this quasistatic model.

Existing results are not silently overwritten. I give a new `--output` path for a different run. Pilot runs have no resume mechanism; the later dataset generator will need one. A failed equilibrium does not produce a result dataset.

## I understand the saved outputs

The pilot saves full mesh displacement, actual nodal contact, local normal forces, three-dimensional tangential forces, local normals, slip, friction memory, force audit values and solve times. I also save conservative 6 by 6 regional outputs and total Fx, Fy, Fz.

On a slope, normal load is different from global Fz. I save a normal-force vector, a tangential-force vector, and their sum separately. Regional scalar normal load sums local normal-force magnitudes. Dividing that by reference projected area gives normal-load density. It is not local pressure on the deformed surface; the latter is saved separately as frame_pressure.

In the viewer, circles identify surface nodes without contact. They can still move. That motion appears in the displacement plot even when local contact load is zero. Regional averaging can spread a nonzero value across part of a cell, so I use the nodal contact mask to inspect the actual contact points.

Inputs are sampled before deformation using the reference pad and commanded rigid pose: signed gap, pad thickness, and the three rigid-normal components. The grid axes are x-index then y-index; regional maps use y rows and x columns. Motion history, mu and material values are saved separately. No SOFA deformed state is included in those geometry input channels.

I can run the unit checks without any SOFA equilibrium solves:

```powershell
python test_phase6.py
```

These checks verify code properties. I still need flat regression, shaped pilot equilibrium, motion-step sensitivity and mesh comparison before generating a training batch. I follow PHASE_6_PLAN.md for the remaining research steps.

## I compare motion increments

From this folder, I use the same geometry and parameters as my original pilot:

```powershell
$caseDir = "D:\2026\hand personal\data\phase_6\pilots\two_bumps_shaped_rigid"
python run_geometry_sliding.py --geometry "$caseDir\geometry.npz" --step-factor 2 --output "$caseDir\half_step_result.npz"
python compare_convergence.py --coarse "$caseDir\pilot_result.npz" --fine "$caseDir\half_step_result.npz"
```

I repeat these commands with shaped_soft in the case folder name. The default pilot changes from 161 to 321 samples, with matching commands and command times at every other sample. The comparison includes vector normal loads, tangential loads, total forces and sliding dissipation.

## I compare mesh resolution afterwards

```powershell
python refine_geometry.py --geometry "$caseDir\geometry.npz" --output "$caseDir\geometry_fine.npz"
python run_geometry_sliding.py --geometry "$caseDir\geometry_fine.npz" --output "$caseDir\fine_mesh_result.npz"
python compare_convergence.py --coarse "$caseDir\pilot_result.npz" --fine "$caseDir\fine_mesh_result.npz"
```

I use the original step size in both mesh runs so only mesh resolution changes. Refinement preserves the original surfaces and rigid alignment; it does not resample an analytic shape or reset first contact. It changes 15 by 15 by 7 to 29 by 29 by 13, with eight times as many tetrahedra, so I expect this check to be substantially slower. I do not launch it before inspecting the motion-step comparison.
