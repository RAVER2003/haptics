"""Read-only audit of saved Phase 6 pilots; does not simulate or train."""
from pathlib import Path
import argparse,hashlib,json,sys
from collections import Counter
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from phase_4.triangle_contact import RigidTriangleSurface
from phase_4.run_geometry_case import nodal_areas


def fingerprint(d):
    h=hashlib.sha256()
    for name in ('reference_positions_m','tetrahedra','rigid_vertices_m','rigid_triangles'):
        v=np.asarray(d[name]);h.update(name.encode());h.update(str(v.shape).encode());h.update(v.tobytes())
    return h.hexdigest()


def audit(path):
    with np.load(path,allow_pickle=False) as z:d={k:z[k] for k in z.files}
    if str(d['schema_version'])!='phase6_pilot_v1':raise ValueError('Unsupported schema')
    assert all(np.isfinite(v).all() for v in d.values() if v.dtype.kind in 'fci'), 'Nonfinite field'
    m=json.loads(str(d['metadata_json']));n=len(d['command_mm']);surface=d['surface_ids']
    force=d['frame_force'];normal=d['frame_normal_force'];normals=d['frame_normals'];ft=d['frame_tangent']
    assert force.shape==(n,len(surface),3)
    np.testing.assert_allclose(force,normal[...,None]*normals+ft,atol=1e-11)
    np.testing.assert_allclose(np.linalg.norm(normals,axis=-1),1.,atol=1e-8)
    np.testing.assert_allclose(force.sum(axis=1),d['total_force_xyz_n'],atol=1e-11)
    np.testing.assert_allclose(d['regional_force_xyz_n'].sum(axis=1),force.sum(axis=1),atol=1e-11)
    np.testing.assert_allclose(d['regional_traction_xyz_pa']*d['region_areas_m2'][None,:,None],d['regional_force_xyz_n'],atol=1e-11)
    np.testing.assert_allclose(d['regional_normal_force_xyz_n']+d['regional_tangent_force_xyz_n'],d['regional_force_xyz_n'],atol=1e-11)
    assert normal.min()>=0
    assert np.max(np.linalg.norm(ft,axis=-1)-float(d['mu'])*normal)<1e-10
    assert np.abs(np.sum(ft*normals,axis=-1)).max()<1e-10
    assert d['frame_dissipation'].min()>-1e-12
    assert np.abs(d['frame_displacement'][:,d['fixed_ids']]).max()<1e-12
    tolerance=np.maximum(1e-7,np.linalg.norm(force.sum(axis=1),axis=1)*1e-5)
    assert np.all(d['frame_audit'][:,0]>0)
    assert np.all(np.max(d['frame_audit'][:,1:3],axis=1)<=tolerance)
    assert np.linalg.norm(force[-1])<1e-7
    assert np.linalg.norm(d['frame_displacement'][-1],axis=-1).max()<1e-7
    np.testing.assert_allclose(d['command_increment_mm'],np.vstack([np.zeros(3),np.diff(d['command_mm'],axis=0)]),atol=1e-12)
    assert np.all(np.diff(d['time_s'])>0)
    # Recompute representative input channels from undeformed geometry only.
    rigid=RigidTriangleSurface(d['rigid_vertices_m'],d['rigid_triangles'])
    for i in sorted({0,n//2,int(normal.sum(axis=1).argmax()),n-1}):
        translation=d['command_mm'][i,[1,2,0]]/1000
        gap,norm,_=rigid.query(d['reference_positions_m'][surface]-translation)
        expected=np.column_stack([gap,d['soft_thickness_m'].ravel(),norm])
        expected=expected.reshape(*d['pad_xy_m'].shape[:2],5).transpose(2,0,1)
        np.testing.assert_allclose(expected,d['frame_geometry_channels'][i],atol=1e-12)
        current=d['reference_positions_m']+d['frame_displacement'][i]
        area=nodal_areas(current,d['surface_triangles'],surface)
        np.testing.assert_allclose(normal[i]/area,d['frame_pressure'][i],atol=1e-8)
    # Stage endpoints ignore sample density but preserve the original path/stages.
    ends=np.r_[np.flatnonzero(d['stage'][1:]!=d['stage'][:-1]),n-1]
    path_description=[(str(d['stage'][i]),np.round(d['command_mm'][i],10).tolist()) for i in ends]
    geo=fingerprint(d)
    key=hashlib.sha256(json.dumps([geo,float(d['mu']),float(d['young_modulus_pa']),float(d['poisson_ratio']),path_description],sort_keys=True).encode()).hexdigest()
    xy=d['command_mm'][:,1:];max_i=int(np.linalg.norm(xy,axis=1).argmax())
    return dict(file=str(path.resolve()),frames=n,smoke=bool(d['smoke']),family=m['family'],setup=m['setup'],
        geometry_id=geo,physical_trajectory_id=key,mu=float(d['mu']),young_kpa=float(d['young_modulus_pa'])/1000,
        poisson=float(d['poisson_ratio']),shape_angle_deg=m['angle_deg'],amplitude_mm=m['amplitude_mm'],
        max_depth_mm=float(d['command_mm'][:,0].max()),max_slide_mm=float(np.linalg.norm(xy,axis=1).max()),
        slide_angle_deg=float(np.rad2deg(np.arctan2(xy[max_i,1],xy[max_i,0]))),
        stage_counts=dict(Counter(map(str,d['stage']))),
        unloaded_frames=int((normal.sum(axis=1)<1e-7).sum()),
        peak_contact_nodes=int((normal>1e-10).sum(axis=1).max()),
        numerical_positive_contact_entries=int(((normal>0)&(normal<=1e-10)).sum()),
        audited=True,input_channels_checked='start, middle, peak normal load, end; undeformed geometry only')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=ROOT/'data/phase_6')
    p.add_argument('--output',type=Path,default=ROOT/'models/phase_6/data_coverage_audit.json')
    a=p.parse_args();rows=[];errors=[]
    for path in sorted(a.data.rglob('*result.npz')):
        try:rows.append(audit(path))
        except Exception as e:errors.append(dict(file=str(path),error=str(e)))
    main_rows=[r for r in rows if not r['smoke']]
    summary=dict(files_audited=len(rows),errors=errors,non_smoke_frames=sum(r['frames'] for r in main_rows),
        distinct_geometries=len({r['geometry_id'] for r in main_rows}),
        distinct_physical_trajectories=len({r['physical_trajectory_id'] for r in main_rows}),
        coverage={key:sorted({r[key] for r in main_rows}) for key in ('family','setup','mu','young_kpa','poisson','shape_angle_deg','amplitude_mm','max_depth_mm','max_slide_mm','slide_angle_deg')},
        ready_for_shape_generalization_training=False,
        blockers=['Only pilot cases; fine-step repeats are not independent data',
                  'No executable grouped train/validation/test generator or split manifest',
                  'Shape widths/separation/ring size are hard-coded; shape offsets/asymmetry absent',
                  'Only straight out-and-back motion; no turns, partial reversals, load-while-sliding, repeated contact',
                  'No shaped soft-mesh or rigid-surface resolution convergence evidence',
                  'Input grid axes are x,y but regional targets are y,x; loader must explicitly align them',
                  'Pilot artifacts contain source geometry hash but not a full simulation-source fingerprint'],
        records=rows)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(summary,indent=2))
    print(json.dumps({k:v for k,v in summary.items() if k!='records'},indent=2));print(f'Saved {a.output}')
    if errors:raise SystemExit(1)


if __name__=='__main__':main()
