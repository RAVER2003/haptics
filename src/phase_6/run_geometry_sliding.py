"""Pilot SOFA references for shaped surfaces with three-dimensional friction.

Run --startup-check first. This is a validation pilot, not a bulk generator.
Only audited equilibria are saved, and friction history commits after acceptance.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from phase_4.run_geometry_case import import_sofa, MechanicsAudit, nodal_areas
from phase_4.triangle_contact import RigidTriangleSurface
from phase_5.regional_targets import build_transfer
from phase_6.surface_friction import SurfaceFriction


def protocol(depth_mm=.12, distance_mm=.12, angle_deg=30., smoke=False, step_factor=1):
    if not np.isfinite([depth_mm,distance_mm,angle_deg]).all() or not 0<depth_mm<=.25 or not 0<=distance_mm<=.8:
        raise ValueError('Pilot depth must be (0,.25] mm and distance [0,.8] mm')
    if smoke: depth_mm=distance_mm=.006
    theta=np.deg2rad(angle_deg); xy=distance_mm*np.array([np.cos(theta),np.sin(theta)])
    commands=[np.zeros(3)]; stages=['start']
    targets=[('press',[depth_mm,0,0]),('hold',[depth_mm,0,0]),
             ('slide',[depth_mm,*xy]),('hold_out',[depth_mm,*xy]),
             ('reverse',[depth_mm,0,0]),('hold_returned',[depth_mm,0,0]),
             ('release',[-.003 if smoke else -.1,0,0])]
    for stage,target in targets:
        start=commands[-1]; change=np.asarray(target)-start
        count=max(2,int(np.ceil(max(abs(change[0])/.003,np.linalg.norm(change[1:])/.006))))
        count *= step_factor
        for k in range(1,count+1):
            commands.append(start+change*k/count); stages.append(stage)
    return np.asarray(commands),np.asarray(stages)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--geometry',type=Path,default=ROOT/'data/phase_6/pilots/two_bumps_shaped_rigid/geometry.npz')
    p.add_argument('--output',type=Path)
    p.add_argument('--sofa-root',type=Path,default=Path(r'D:\2026\hand new\.tools\SOFA_v26.06.00_Win64'))
    p.add_argument('--mu',type=float,default=.3)
    p.add_argument('--young-kpa',type=float,default=40.)
    p.add_argument('--depth-mm',type=float,default=.12)
    p.add_argument('--distance-mm',type=float,default=.12)
    p.add_argument('--angle',type=float,default=30.)
    p.add_argument('--startup-check',action='store_true')
    p.add_argument('--step-factor',type=int,choices=[1,2,4],default=1,help='Subdivide each original motion interval')
    p.add_argument('--smoke',action='store_true',help='Very short tiny-motion mechanical pilot, not training data')
    a=p.parse_args()
    if not np.isfinite([a.mu,a.young_kpa]).all() or not 0<=a.mu<=1 or a.young_kpa<=0:
        p.error('Require mu in [0,1] and positive finite Young modulus')
    output=a.output or a.geometry.parent/('smoke_result.npz' if a.smoke else 'pilot_result.npz')
    if output.exists() and not a.startup_check:
        raise FileExistsError(f'Choose a new --output to avoid mixing pilot runs: {output}')
    with np.load(a.geometry,allow_pickle=False) as f: g={k:f[k] for k in f.files}
    metadata=json.loads(str(g['metadata_json']))
    if metadata['schema']!='phase6_geometry_v1': raise ValueError('Unsupported geometry')
    rest=g['reference_positions_m']; tets=g['tetrahedra']; surface=g['surface_ids']; fixed=g['fixed_ids']
    areas=g['reference_patch_areas_m2']; triangles=g['surface_triangles']
    rigid=RigidTriangleSurface(g['rigid_vertices_m'],g['rigid_triangles'])
    audit=MechanicsAudit(rest,tets,fixed,a.young_kpa*1000,.35)
    commands,stages=protocol(a.depth_mm,a.distance_mm,a.angle,a.smoke,a.step_factor)
    Sofa,handles=import_sofa(a.sofa_root)

    class Contact(Sofa.Core.ForceFieldVec3d):
        def __init__(self,dofs):
            super().__init__(name='geometry_friction',mstate=dofs)
            self.translation=np.zeros(3)
            self.previous_translation=np.zeros(3)
            self.previous_positions=rest[surface].copy()
            self.friction=SurfaceFriction(len(surface),1e8*areas,a.mu)
            self.lagged_force=np.zeros(len(surface))
            self.lagged_normals=np.tile([0.,0.,1.],(len(surface),1))
            self.blocks=np.zeros((len(surface),3,3))

        def normal(self,positions):
            gap,n,hessian=rigid.query(positions[surface]-self.translation)
            fn=1e9*areas*np.maximum(-gap,0.)
            if np.any((fn>1e-10) & (n[:,2]<.2)):
                raise RuntimeError('Side/underside contact is outside this pilot scope')
            jac=-1e9*areas[:,None,None]*(gap<0)[:,None,None]*hessian
            return fn,n,jac,gap

        def evaluate(self,positions,actual=False):
            fn,n,jac,gap=self.normal(positions)
            increment=positions[surface]-self.previous_positions-(self.translation-self.previous_translation)
            result=self.friction.trial(fn if actual else self.lagged_force,
                                       n if actual else self.lagged_normals,increment)
            force=fn[:,None]*n+result['force_xyz_n']
            return force,result,fn,n,jac+result['blocks'],gap

        def addForce(self,mparams,forces,positions,velocity):
            force,_,_,_,self.blocks,_=self.evaluate(positions.array())
            with forces.writeable() as f: f[surface]+=force

        def addDForce(self,mparams,dforce,dx):
            with dforce.writeable() as f:
                f[surface]+=mparams['kFactor']*np.einsum('nij,nj->ni',self.blocks,dx.array()[surface])

        def addKToMatrix(self,mparams,nNodes,nDofs):
            ids=3*surface[:,None]+np.arange(3)
            rows=np.broadcast_to(ids[:,:,None],self.blocks.shape).ravel()
            cols=np.broadcast_to(ids[:,None,:],self.blocks.shape).ravel()
            return np.column_stack([rows,cols,(mparams['kFactor']*self.blocks).ravel()])

    root=Sofa.Core.Node('phase6_geometry_sliding'); root.gravity=[0,0,0]; root.dt=.1
    root.addObject('DefaultAnimationLoop'); pad=root.addChild('pad')
    solver=pad.addObject('NewtonRaphsonSolver',name='newton',maxNbIterationsNewton=100,
        absoluteResidualStoppingThreshold=1e-9,relativeSuccessiveStoppingThreshold=0,
        relativeInitialStoppingThreshold=0,maxNbIterationsLineSearch=20,updateStateWhenDiverged=False)
    pad.addObject('StaticSolver',newtonSolver='@newton')
    pad.addObject('SparseLDLSolver',template='CompressedRowSparseMatrixMat3x3d')
    pad.addObject('TetrahedronSetTopologyContainer',position=rest.tolist(),tetrahedra=tets.tolist())
    pad.addObject('TetrahedronSetGeometryAlgorithms',template='Vec3d')
    dofs=pad.addObject('MechanicalObject',name='dofs',template='Vec3d',position=rest.tolist())
    pad.addObject('TetrahedronHyperelasticityFEMForceField',materialName='NeoHookean',ParameterSet=[audit.mu,audit.lam])
    pad.addObject('FixedProjectiveConstraint',indices=fixed.tolist())
    contact=Contact(dofs); pad.addObject(contact)
    print(f"Phase 6 pilot: {metadata['family']}, {metadata['setup']}; {len(rest)} vertices, {len(tets)} tetrahedra",flush=True)
    saved={name:[] for name in ('force','normal_force','normals','tangent','displacement','pressure',
                               'contact','slip','elastic','dissipation','geometry_channels','audit','seconds')}
    try:
        Sofa.Simulation.init(root)
        if a.startup_check:
            print('STARTUP_READY: zero frames solved; no result dataset written.',flush=True)
            return
        for i,command in enumerate(commands):
            started=time.perf_counter()
            contact.translation[:]=command[[1,2,0]]/1000
            fn,n,_,_=contact.normal(dofs.position.array())
            contact.lagged_force[:]=fn; contact.lagged_normals[:]=n
            accepted=False
            for iteration in range(40):
                Sofa.Simulation.animate(root,root.dt.value)
                status=str(solver.status.value).lower()
                if 'converged' not in status or 'diverged' in status:
                    raise RuntimeError(f'Frame {i}: Newton failed: {status}')
                current=dofs.position.array().copy()
                force,result,fn,n,_,gap=contact.evaluate(current,actual=True)
                external=np.zeros_like(rest); external[surface]=force
                try: values=audit.check(current,external)
                except RuntimeError as error:
                    if not str(error).startswith('Force audit failed'): raise
                    contact.lagged_force[:]=.5*(contact.lagged_force+fn)
                    normals=contact.lagged_normals+n
                    contact.lagged_normals[:]=normals/np.linalg.norm(normals,axis=1)[:,None]
                    continue
                accepted=True; break
            if not accepted: raise RuntimeError(f'Frame {i}: coupled contact failed; no result saved')
            if np.max(np.abs(current[fixed]-rest[fixed]))>1e-12: raise RuntimeError('Backing moved')
            ft=result['force_xyz_n']
            if np.any(np.linalg.norm(ft,axis=1)>a.mu*fn+1e-10): raise RuntimeError('Local Coulomb violation')
            if np.max(np.abs(np.sum(ft*n,axis=1)))>1e-10: raise RuntimeError('Friction is not tangential')
            if np.min(result['dissipation_j'])< -1e-12: raise RuntimeError('Negative sliding dissipation')
            # Geometry inputs use ONLY the undeformed reference surface and commanded pose.
            reference_gap,reference_n,_=rigid.query(rest[surface]-contact.translation)
            channels=np.column_stack([reference_gap,g['soft_thickness_m'].ravel(),reference_n])
            channels=channels.reshape(*g['pad_xy_m'].shape[:2],5).transpose(2,0,1)
            frame=dict(force=force,normal_force=fn,normals=n,tangent=ft,displacement=current-rest,
                pressure=fn/nodal_areas(current,triangles,surface),contact=fn>0,
                slip=result['slip_increment_m'],elastic=result['elastic_m'],dissipation=result['dissipation_j'],
                geometry_channels=channels,audit=np.r_[values[0],values[1],values[2],iteration+1],
                seconds=time.perf_counter()-started)
            for name,value in frame.items(): saved[name].append(np.asarray(value).copy())
            contact.friction.commit(result)
            contact.previous_positions[:]=current[surface]; contact.previous_translation[:]=contact.translation
            if i%10==0 or i==len(commands)-1:
                print(f'{i}/{len(commands)-1} {stages[i]} | force mN={force.sum(axis=0)*1000} | contacts={int((fn>0).sum())}',flush=True)
        saved={k:np.asarray(v) for k,v in saved.items()}
        if np.linalg.norm(saved['force'][-1])>1e-7 or np.linalg.norm(saved['displacement'][-1],axis=1).max()>1e-7:
            raise RuntimeError('Full release/recovery check failed')
        edges=np.linspace(-.006,.006,7); weights,region_areas=build_transfer(g,edges,edges)
        transfer=weights/areas[None,:]
        regional=np.einsum('rn,tnc->trc',transfer,saved['force'])
        regional_normal=np.einsum('rn,tnc->trc',transfer,saved['normal_force'][...,None]*saved['normals'])
        regional_tangent=np.einsum('rn,tnc->trc',transfer,saved['tangent'])
        normal_load=np.einsum('rn,tn->tr',transfer,saved['normal_force'])
        np.testing.assert_allclose(regional.sum(axis=1),saved['force'].sum(axis=1),rtol=1e-8,atol=1e-11)
        np.testing.assert_allclose(regional,regional_normal+regional_tangent,rtol=1e-8,atol=1e-11)
        if np.any(np.linalg.norm(regional_tangent,axis=2)>a.mu*normal_load+1e-10): raise RuntimeError('Regional Coulomb magnitude bound failed')
        result={**g,**{f'frame_{k}':v for k,v in saved.items()},'schema_version':'phase6_pilot_v1',
            'command_mm':commands,'command_increment_mm':np.vstack([np.zeros(3),np.diff(commands,axis=0)]),
            'time_s':np.arange(len(commands))*.01/a.step_factor,'step_factor':a.step_factor,'stage':stages,'mu':a.mu,'young_modulus_pa':a.young_kpa*1000,
            'poisson_ratio':.35,'normal_penalty_pa_per_m':1e9,'tangential_penalty_pa_per_m':1e8,
            'regional_force_xyz_n':regional,'regional_normal_force_xyz_n':regional_normal,
            'regional_tangent_force_xyz_n':regional_tangent,'regional_normal_load_n':normal_load,
            'regional_traction_xyz_pa':regional/region_areas[None,:,None],
            'regional_normal_load_density_pa':normal_load/region_areas[None,:],
            'region_areas_m2':region_areas,'x_edges_m':edges,'y_edges_m':edges,
            'total_force_xyz_n':regional.sum(axis=1),'geometry_sha256':hashlib.sha256(a.geometry.read_bytes()).hexdigest(),
            'input_channel_names':np.array(['reference_signed_gap_m','soft_thickness_m','rigid_normal_x','rigid_normal_y','rigid_normal_z']),
            'purpose':'verification pilot, not approved training labels','smoke':a.smoke}
        output.parent.mkdir(parents=True,exist_ok=True)
        pending=output.with_suffix('.pending.npz'); np.savez_compressed(pending,**result); os.replace(pending,output)
        print(f'Saved audited pilot: {output}',flush=True)
        print('Mesh/motion-step convergence for shaped friction remains to be established.',flush=True)
    finally:
        Sofa.Simulation.unload(root)


if __name__=='__main__': main()
