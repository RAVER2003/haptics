"""Compare local normal load, full 3D traction, contact and noncontact movement."""
from pathlib import Path
import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
ROOT=Path(__file__).resolve().parents[2]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,default=ROOT/'data/phase_6/pilots/two_bumps_shaped_rigid/pilot_result.npz')
    p.add_argument('--no-show',action='store_true')
    a=p.parse_args()
    with np.load(a.run,allow_pickle=False) as f:d={k:f[k] for k in f.files}
    if str(d['schema_version'])!='phase6_pilot_v1': raise ValueError('Wrong pilot schema')
    surface=d['surface_ids']; xy=d['reference_positions_m'][surface,:2]*1000
    normal=d['regional_normal_load_density_pa']/1000
    shear=np.linalg.norm(d['regional_tangent_force_xyz_n'],axis=-1)/d['region_areas_m2'][None]/1000
    displacement=np.linalg.norm(d['frame_displacement'][:,surface],axis=-1)*1000
    fig,axes=plt.subplots(2,3,figsize=(13,8));fig.subplots_adjust(bottom=.14,top=.88,hspace=.4,wspace=.3)
    extent=[-6,6,-6,6]
    nmap=axes[0,0].imshow(normal[0].reshape(6,6),origin='lower',extent=extent,vmin=0,vmax=max(normal.max(),1e-9))
    smap=axes[0,1].imshow(shear[0].reshape(6,6),origin='lower',extent=extent,vmin=0,vmax=max(shear.max(),1e-9))
    motion=axes[0,2].scatter(xy[:,0],xy[:,1],c=displacement[0],vmin=0,vmax=max(displacement.max(),1e-9))
    # Empty circles identify nodes that moved without carrying contact force.
    noncontact=axes[0,2].scatter([],[],s=55,facecolors='none',edgecolors='black',linewidths=.6)
    for ax,artist,title,unit in zip(axes[0],[nmap,smap,motion],
        ['Normal load / reference area','Tangential force magnitude / reference area','Surface movement; circles = no contact'],['kPa','kPa','mm']):
        ax.set(title=title,xlabel='Reference x (mm)',ylabel='Reference y (mm)',aspect='equal')
        fig.colorbar(artist,ax=ax,label=unit,fraction=.045)
    cursors=[]
    for k,ax in enumerate(axes[1]):
        ax.plot(d['time_s'],d['total_force_xyz_n'][:,k]*1000)
        cursors.append(ax.axvline(0,color='gray',linestyle=':'))
        ax.set(xlabel='Command time (s)',ylabel=f"F{'xyz'[k]} (mN)"); ax.grid(alpha=.25)
    slider=Slider(fig.add_axes([.2,.05,.6,.03]),'Frame',0,len(normal)-1,valstep=1)
    def update(value):
        i=int(value); nmap.set_data(normal[i].reshape(6,6)); smap.set_data(shear[i].reshape(6,6))
        motion.set_array(displacement[i]);noncontact.set_offsets(xy[~d['frame_contact'][i]])
        for cursor in cursors:cursor.set_xdata([d['time_s'][i]]*2)
        fig.suptitle(f"Phase 6 SOFA pilot | frame {i} | {d['stage'][i]} | depth {d['command_mm'][i,0]:.3f} mm\nNormal load is distinct from global Fz on sloped surfaces")
        fig.canvas.draw_idle()
    slider.on_changed(update); slider.set_val(int(np.argmax(d['regional_normal_load_n'].sum(axis=1))))
    output=a.run.with_suffix('.png');fig.savefig(output,dpi=150);print(f'Saved {output}')
    if a.no_show:plt.close(fig)
    else:plt.show()


if __name__=='__main__':main()
