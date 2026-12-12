"""View the two surfaces before any deformation or force calculation."""
from pathlib import Path
import argparse
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from phase_4.build_geometry_inputs import sample_geometry, plot_geometry_3d


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--geometry',type=Path,default=ROOT/'data/phase_6/pilots/two_bumps_shaped_rigid/geometry.npz')
    p.add_argument('--depth-mm',type=float,default=0.)
    p.add_argument('--no-show',action='store_true')
    a=p.parse_args()
    with np.load(a.geometry,allow_pickle=False) as f: g={k:f[k] for k in f.files}
    vertices=g['rigid_vertices_m'].copy(); vertices[:,2]+=a.depth_mm/1000
    inputs=sample_geometry(vertices,g['rigid_triangles'],g['pad_xy_m'],g['soft_surface_z_m'],g['soft_surface_z_m']+g['soft_thickness_m'])
    inputs.update(rigid_vertices_m=vertices,rigid_triangles=g['rigid_triangles'])
    import matplotlib.pyplot as plt
    plot_geometry_3d(inputs)
    path=a.geometry.with_name('geometry_preview.png')
    plt.gcf().savefig(path,dpi=150)
    print(f'Saved geometry preview (not a pressure map): {path}')
    if a.no_show: plt.close('all')
    else: plt.show()


if __name__=='__main__': main()
