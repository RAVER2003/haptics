"""Create controlled geometry pilots. This does not simulate or create labels."""
from pathlib import Path
import argparse
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'src'))
from phase_4.run_geometry_case import make_pad, nodal_areas
from phase_4.triangle_contact import RigidTriangleSurface
from phase_4.build_geometry_inputs import sample_geometry

FAMILIES = ('flat', 'dome', 'oval', 'two_bumps', 'ridge', 'groove', 'ring')


def relief(x, y, family, angle_deg=0, amplitude_mm=.3):
    """Metres in/out. Shape angle rotates the profile, not the tile boundary."""
    a=np.deg2rad(angle_deg)
    u=(np.cos(a)*x+np.sin(a)*y)*1000
    v=(-np.sin(a)*x+np.cos(a)*y)*1000
    if family=='flat': z=np.zeros_like(u)
    elif family=='dome': z=np.exp(-(u*u+v*v)/(2*2.2**2))
    elif family=='oval': z=np.exp(-.5*((u/3.)**2+(v/1.6)**2))
    elif family=='two_bumps': z=np.exp(-((u-2.4)**2+v*v)/(2*1.3**2))+np.exp(-((u+2.4)**2+v*v)/(2*1.3**2))
    elif family=='ridge': z=np.exp(-.5*(u/1.5)**2)
    elif family=='groove': z=-np.exp(-.5*(u/1.5)**2)
    elif family=='ring': z=np.exp(-.5*((np.sqrt(u*u+v*v)-3.)/1.0)**2)
    else: raise ValueError(family)
    return z*amplitude_mm/1000


def closed_tile(xy, top):
    n,m=top.shape
    upper=np.column_stack([xy.reshape(-1,2),top.ravel()])
    lower=upper.copy(); lower[:,2]=top.min()-.003
    vertices=np.vstack([upper,lower]); offset=n*m; faces=[]
    for i in range(n-1):
        for j in range(m-1):
            a,b,c,d=i*m+j,(i+1)*m+j,(i+1)*m+j+1,i*m+j+1
            faces.extend([[a,b,c],[a,c,d],[a+offset,c+offset,b+offset],[a+offset,d+offset,c+offset]])
    border=([i*m for i in range(n)]+[(n-1)*m+j for j in range(1,m)]
            +[i*m+m-1 for i in range(n-2,-1,-1)]+[j for j in range(m-2,0,-1)])
    for a,b in zip(border,border[1:]+border[:1]):
        faces.extend([[a,a+offset,b+offset],[a,b+offset,b]])
    return vertices,np.asarray(faces,dtype=int)


def create_geometry(family='two_bumps', setup='shaped_rigid', points=15,
                    layers=7, angle_deg=0., amplitude_mm=.3):
    if family not in FAMILIES or setup not in ('shaped_rigid','shaped_soft'):
        raise ValueError('Unknown shape/setup')
    if points<5 or layers<3 or not np.isfinite([angle_deg,amplitude_mm]).all() or not 0<=amplitude_mm<=.8:
        raise ValueError('Invalid geometry parameters')
    x,y=np.meshgrid(np.linspace(-.006,.006,points),np.linspace(-.006,.006,points),indexing='ij')
    xy=np.stack([x,y],axis=-1)
    bottom=np.zeros_like(x)
    if setup=='shaped_soft':
        h=relief(x,y,family,angle_deg,amplitude_mm)
        bottom=h.max()-h  # bumps protrude toward rigid plate below, fixed backing at +8 mm
    thickness=.008-bottom
    rest,tets,surface,fixed,triangles=make_pad(xy,bottom,thickness,layers)
    # Larger rigid tile keeps the supported sliding path away from side walls.
    rx,ry=np.meshgrid(np.linspace(-.009,.009,37),np.linspace(-.009,.009,37),indexing='ij')
    rxy=np.stack([rx,ry],axis=-1)
    top=relief(rx,ry,family,angle_deg,amplitude_mm) if setup=='shaped_rigid' else np.zeros_like(rx)
    vertices,faces=closed_tile(rxy,top)
    RigidTriangleSurface(vertices,faces)  # check closed, consistently oriented mesh
    # Calibrate first contact at represented FE surface nodes, not an analytic peak.
    sampled=sample_geometry(vertices,faces,xy,bottom,bottom+thickness)
    if not sampled['rigid_coverage_mask'].all():
        raise ValueError('Rigid tile must cover the complete initial pad footprint')
    vertices[:,2]+=float(sampled['initial_gap_m'].min())
    projected=rest.copy(); projected[:,2]=0
    areas=nodal_areas(projected,triangles,surface)
    metadata=dict(schema='phase6_geometry_v1',family=family,setup=setup,points=points,layers=layers,
                  angle_deg=angle_deg,amplitude_mm=amplitude_mm,backing_z_m=.008,
                  width_m=.012,rigid_width_m=.018,normalization='first contact at FE surface nodes',
                  scope='single-valued surfaces, fixed backing, rigid translation; no side wrapping')
    return dict(reference_positions_m=rest,tetrahedra=tets,surface_ids=surface,fixed_ids=fixed,
                surface_triangles=triangles,reference_patch_areas_m2=areas,pad_xy_m=xy,
                soft_surface_z_m=bottom,soft_thickness_m=thickness,
                rigid_vertices_m=vertices,rigid_triangles=faces,metadata_json=json.dumps(metadata))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--family',choices=FAMILIES,default='two_bumps')
    p.add_argument('--setup',choices=['shaped_rigid','shaped_soft'],default='shaped_rigid')
    p.add_argument('--angle',type=float,default=0.)
    p.add_argument('--amplitude-mm',type=float,default=.3)
    p.add_argument('--points',type=int,default=15)
    p.add_argument('--layers',type=int,default=7)
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    d=create_geometry(a.family,a.setup,a.points,a.layers,a.angle,a.amplitude_mm)
    path=a.output or ROOT/'data/phase_6/pilots'/f'{a.family}_{a.setup}'/'geometry.npz'
    path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,**d)
    print(f'Saved geometry only: {path}')
    print(f"{len(d['reference_positions_m'])} vertices, {len(d['tetrahedra'])} tetrahedra")


if __name__=='__main__': main()
