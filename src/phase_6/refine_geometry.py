"""Subdivide the existing soft mesh without renormalizing or moving the rigid mesh."""
from pathlib import Path
import argparse,json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from phase_4.run_geometry_case import make_pad,nodal_areas


def refine(g):
    meta=json.loads(str(g['metadata_json']))
    bottom=g['soft_surface_z_m']; n,m=bottom.shape
    u,v=np.meshgrid(np.linspace(0,n-1,2*n-1),np.linspace(0,m-1,2*m-1),indexing='ij')
    i=np.minimum(u.astype(int),n-2);j=np.minimum(v.astype(int),m-2)
    a=u-i;b=v-j
    h00=bottom[i,j];h10=bottom[i+1,j];h01=bottom[i,j+1];h11=bottom[i+1,j+1]
    # Interpolate the SAME a-c diagonal as make_pad's surface triangles.
    z=np.where(a>=b,h00+a*(h10-h00)+b*(h11-h10),h00+a*(h11-h01)+b*(h01-h00))
    oldxy=g['pad_xy_m']
    x,y=np.meshgrid(np.linspace(oldxy[...,0].min(),oldxy[...,0].max(),2*n-1),
                    np.linspace(oldxy[...,1].min(),oldxy[...,1].max(),2*m-1),indexing='ij')
    xy=np.stack([x,y],axis=-1);thickness=meta['backing_z_m']-z
    layers=2*(meta['layers']-1)+1
    rest,tets,surface,fixed,triangles=make_pad(xy,z,thickness,layers)
    projected=rest.copy();projected[:,2]=0
    result=dict(g)
    meta.update(points=2*n-1,layers=layers,refinement='nested subdivision; original piecewise-linear surfaces and rigid alignment retained')
    result.update(reference_positions_m=rest,tetrahedra=tets,surface_ids=surface,fixed_ids=fixed,
        surface_triangles=triangles,reference_patch_areas_m2=nodal_areas(projected,triangles,surface),
        pad_xy_m=xy,soft_surface_z_m=z,soft_thickness_m=thickness,metadata_json=json.dumps(meta))
    np.testing.assert_allclose(z[::2,::2],bottom,atol=1e-15)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--geometry',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    with np.load(a.geometry,allow_pickle=False) as f:g={k:f[k] for k in f.files}
    r=refine(g);a.output.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(a.output,**r)
    print(f"Saved {a.output}: {len(r['reference_positions_m'])} vertices, {len(r['tetrahedra'])} tetrahedra")
    print('Rigid mesh unchanged; no new first-contact calibration.')


if __name__=='__main__':main()
