"""Compare matching commands and common regional outputs; no simulations."""
from pathlib import Path
import argparse,json
import numpy as np


def load(path):
    with np.load(path,allow_pickle=False) as f:d={k:f[k] for k in f.files}
    if str(d['schema_version'])!='phase6_pilot_v1': raise ValueError('Unsupported pilot schema')
    if not all(np.isfinite(v).all() for v in d.values() if v.dtype.kind in 'fci'):
        raise ValueError(f'Nonfinite results: {path}')
    tolerance=np.maximum(1e-7,np.linalg.norm(d['total_force_xyz_n'],axis=1)*1e-5)
    if np.any(d['frame_audit'][:,0]<=0) or np.any(np.max(d['frame_audit'][:,1:3],axis=1)>tolerance):
        raise ValueError(f'Saved equilibrium audit failed: {path}')
    return d


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--coarse',type=Path,required=True);p.add_argument('--fine',type=Path,required=True)
    a=p.parse_args();c=load(a.coarse);f=load(a.fine)
    cm=json.loads(str(c['metadata_json']));fm=json.loads(str(f['metadata_json']))
    for key in ('family','setup','angle_deg','amplitude_mm','backing_z_m','width_m','rigid_width_m'):
        if cm[key]!=fm[key]:raise ValueError(f'Physical geometry differs in {key}')
    ratios=[(f['soft_surface_z_m'].shape[k]-1)/(c['soft_surface_z_m'].shape[k]-1) for k in (0,1)]
    if any(v<1 or not float(v).is_integer() for v in ratios):
        raise ValueError('Expected identical or nested soft surface grids')
    np.testing.assert_allclose(c['soft_surface_z_m'],f['soft_surface_z_m'][::int(ratios[0]),::int(ratios[1])],atol=1e-12)
    for key in ('mu','young_modulus_pa','poisson_ratio','normal_penalty_pa_per_m','tangential_penalty_pa_per_m','x_edges_m','y_edges_m','rigid_vertices_m','rigid_triangles'):
        np.testing.assert_allclose(c[key],f[key],atol=1e-12,err_msg=f'Cases differ in {key}')
    ci=np.arange(len(c['time_s']));fi=np.searchsorted(f['time_s'],c['time_s']-1e-10)
    if np.any(fi>=len(f['time_s'])):raise ValueError('Fine run is shorter')
    np.testing.assert_allclose(f['time_s'][fi],c['time_s'],atol=1e-9)
    np.testing.assert_allclose(f['command_mm'][fi],c['command_mm'],atol=1e-10)
    if not np.array_equal(f['stage'][fi],c['stage']):raise ValueError('Stages differ')
    areas=c['region_areas_m2']
    report=dict(coarse_frames=len(ci),fine_frames=len(f['time_s']))
    report['fine_minimum_J']=float(f['frame_audit'][:,0].min())
    report['fine_maximum_free_residual_n']=float(f['frame_audit'][:,1].max())
    report['fine_final_force_n']=f['total_force_xyz_n'][-1].tolist()
    report['fine_final_max_displacement_m']=float(np.linalg.norm(f['frame_displacement'][-1],axis=1).max())
    for key in ('regional_normal_force_xyz_n','regional_tangent_force_xyz_n','regional_force_xyz_n'):
        x=c[key];y=f[key][fi]
        den=np.sum(x*x/areas[None,:,None]);num=np.sum((y-x)**2/areas[None,:,None])
        report[key+'_pooled_difference_pct']=float(100*np.sqrt(num/den)) if den>1e-20 else None
    delta=(f['total_force_xyz_n'][fi]-c['total_force_xyz_n'])*1000
    report['force_xyz_rmse_mn']=np.sqrt(np.mean(delta**2,axis=0)).tolist()
    report['force_xyz_max_difference_mn']=np.abs(delta).max(axis=0).tolist()
    dc=float(c['frame_dissipation'].sum());df=float(f['frame_dissipation'].sum())
    report['dissipation_microjoules']=[dc*1e6,df*1e6]
    report['dissipation_difference_pct']=100*abs(df-dc)/abs(dc) if abs(dc)>1e-20 else None
    report['note']='Differences between numerical approximations, not exact physical errors. Pooled percentages use the coarse result as denominator.'
    output=a.fine.with_suffix('.comparison.json');output.write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2));print(f'Saved {output}')


if __name__=='__main__':main()
