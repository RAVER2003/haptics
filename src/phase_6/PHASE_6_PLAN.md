# My Phase 6 plan

I want one model to predict contact loads on previously unseen surface shapes, including several separated contact regions. I keep the soft pad's outer footprint, fixed backing and material fixed first, so I can identify the effect of changing geometry.

## The first supported scope

I vary the facing surface on either the rigid object or the soft pad. I cover domes, oval bumps, several bumps, ridges, grooves and rings. The two setups have different mechanics and remain separately identified. I use pressing, holds, sideways translation, reversals and release with isotropic Coulomb friction.

These are single-valued surfaces facing each other, represented by actual closed rigid triangle meshes and a tetrahedral soft pad. The pilot rejects side or underside contact. I do not claim generalization to overhangs, wrapping around an object, a whole articulated hand, arbitrary backing, adhesion, dynamic vibration or arbitrary material properties. Those require additional representations and reference data.

## Inputs and outputs

For each commanded frame I sample a geometry grid at the undeformed soft surface. It contains signed distance to the posed rigid surface, soft thickness to the fixed backing, and rigid normal x/y/z. Thickness distinguishes soft shapes that can otherwise share a gap pattern. Normals determine the actual direction of contact and friction. I save motion increments and friction/material values too. I do not feed actual SOFA displacement or actual previous force into inference inputs.

The primary targets are regional normal-force vectors, tangential-force vectors and total-force vectors. I also save normal-load magnitude per reference area. Global Fz is not normal pressure on a slope. I keep the nodal pressure, normals, actual contact set and full deformed mesh for auditing. A point can have zero contact force and nonzero displacement.

The first output grid is 6 by 6, with force-preserving integration. This is a coarse regional readout. It does not resolve every narrow feature. I will choose final output resolution after shaped mesh comparisons, rather than assume the flat-pad results apply.

## Mechanics before a batch

1. Check flat 3D friction against the Phase 5 law. Check tangent transport, finite-difference tangents, valid tetrahedra, fixed backing and conservative transfer.
2. Initialize shaped-rigid and shaped-soft SOFA scenes, then run tiny mechanical pilots. The geometry and contact-law tests alone do not validate a coupled nonlinear solve.
3. Run pressing, sliding, reversal and full release for both setups; audit every saved frame. Compare the flat pilot against the Phase 5 solver at matching commands. Check noncontact displacement and multi-region contact.
4. Repeat selected slopes and two-bump paths with smaller motion increments and a finer mesh. Compare local normal and tangential components after mapping onto common regions. Inspect hold slip and complete release. Do not reuse the flat regional convergence percentage as a shaped-contact accuracy claim.
5. Only then build a resumable parallel dataset generator. I use immutable case settings, geometry/source hashes, trajectory-level receipts and audits, as in Phase 5.

## Splits that actually test shape generalization

I split base geometries before generating trajectories. All rotations, reflections, friction settings and repeated paths derived from one base geometry stay in its split. I hash the base geometry to detect duplicated shapes across splits.

I keep three distinct evaluations: new motion paths on familiar shape families, new parameterized shapes within those families, and completely held-out shape families. For example, rings and grooves can remain untouched family tests while training starts with domes, ovals, paired bumps and ridges. I need multiple independent geometries in validation, rather than four motion trajectories being the only basis for selecting a model.

I retain flat reference cases and mu = 0 controls. I vary bump separation, width, height and orientation; motion direction and reversal history; load and friction. I use a planned sample rather than a large unrestricted Cartesian product. I set the batch size after measuring pilot runtime.

## The model I will train

I start with a geometry encoder that sees the entire sampled patch, combined with causal per-region contact memory and a spatial decoder. This lets loads at one region influence others through the learned response. I compare it against a geometry-conditioned simpler baseline using training-group validation. I do not merely rotate or stretch the Phase 5 output map.

The Phase 5 fixed-depth zero rule and fixed xy Coulomb cone are not copied blindly: in Phase 6 separation/contact depends on geometry, pose, deformation and history, and normals vary. Any output constraints must respect local directions and regional averaging. Predicted normal/tangential components must add to the total force. Deformed mesh state remains an optional auxiliary target, not a prerequisite input from SOFA during online inference.

I select using per-shape and per-stage map/force errors, unloaded false forces, contact detection, motion-step consistency and online rollout. Test families remain untouched until the formulation is fixed. Passing this phase would demonstrate generalization within this defined family of surface interactions, not all possible objects.
