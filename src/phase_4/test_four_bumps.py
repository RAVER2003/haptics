"""Frozen-model test on one new four-bump rigid geometry."""
from pathlib import Path
import sys, subprocess, json
import numpy as np
import pandas as pd
import joblib
import h5py
import matplotlib.pyplot as plt
from build_geometry_inputs import demo_mesh
import build_pressure_dataset as dataset
from train_neural_pressure import predict, report
ROOT=Path(__file__).resolve().parents[2]
FOLDER=ROOT/'data/geometry_dataset/four_bumps'
OUT=ROOT/'models/phase_4/four_bumps'

def main():
    FOLDER.mkdir(parents=True,exist_ok=True); OUT.mkdir(parents=True,exist_ok=True)
    vertices,faces=demo_mesh(); n=len(vertices)//2
    xy=vertices[:n,:2]*1000
    centers=np.array([[-2.,-2.],[2.,-2.],[-2.,2.],[2.,2.]])
    z=sum(weight*np.exp(-np.sum((xy-center)**2,axis=1)/(2*1.15**2)) for weight,center in zip([1.,.9,.8,1.],centers))
    vertices[:n,2]=.65*(z/z.max()-1)/1000
    vertices[n:,2]=vertices[:n,2].min()-.001
    np.savez_compressed(FOLDER/'rigid_mesh.npz',vertices=vertices,triangles=faces)
    def run(script,*args):
        subprocess.run([sys.executable,str(Path(__file__).parent/script),*map(str,args)],cwd=ROOT,check=True)
    run('build_geometry_inputs.py','--mesh',FOLDER/'rigid_mesh.npz','--mesh-units','m','--depth-mm',0,'--output',FOLDER/'geometry_inputs.npz')
    # Freeze predictions before consulting the SOFA response.
    artifact=joblib.load(ROOT/'models/phase_4/patch_pressure_model.joblib')
    with np.load(FOLDER/'geometry_inputs.npz') as geo:
        channels=[]
        depths=np.linspace(.025,.25,10)
        for depth in depths:
            c=geo['channels'].copy(); mask=geo['rigid_coverage_mask'].astype(bool)
            c[1]=np.where(mask,geo['rigid_surface_z_m']+depth/1000,0)
            c[2]=np.where(mask,geo['initial_gap_m']-depth/1000,0)
            channels.append(c)
    pressure,traction,force=predict(artifact,np.array(channels),np.tile([40000.,.35],(10,1)))
    np.savez_compressed(OUT/'predictions.npz',pressure_pa=pressure,vertical_traction_pa=traction,vertical_force_n=force,depth_mm=depths)
    run('run_geometry_case.py','--geometry',FOLDER/'geometry_inputs.npz','--setup','shaped-rigid','--output',FOLDER/'shaped-rigid.h5')
    records=[]
    with h5py.File(FOLDER/'shaped-rigid.h5','r') as f:
        ds=f['trajectory/depth_mm'][:]; frames=np.flatnonzero(ds[:np.argmax(ds)+1]>0)
        for i in frames:
            records.append(dict(shape_id='four_bumps',setup='shaped-rigid',family='four_bumps',depth_mm=ds[i],frame=i,source_file=(FOLDER/'shaped-rigid.h5').relative_to(ROOT).as_posix()))
    pd.DataFrame(records).to_csv(FOLDER/'test.csv',index=False)
    dataset.FOLDER=FOLDER
    d,_=dataset.build('test')
    np.testing.assert_allclose(d['geometry_channels'],np.array(channels),atol=1e-9)
    pred=np.stack([pressure,traction],axis=-1)
    results=report(d,pred)
    results['scope']='One previously unseen four-bump rigid shape; frozen network; ten depths. No retraining.'
    (OUT/'results.json').write_text(json.dumps(results,indent=2))
    np.savez_compressed(OUT/'sofa_targets.npz',**d)
    fig,axes=plt.subplots(1,3,figsize=(12,4),layout='constrained')
    limit=max(pressure[-1].max(),d['pressure_pa'][-1].max())/1000
    for ax,values,title in zip(axes[:2],[d['pressure_pa'][-1],pressure[-1]],['SOFA','Frozen neural network']):
        im=ax.imshow(values.reshape(19,19).T/1000,origin='lower',extent=[-6,6,-6,6],vmin=0,vmax=limit)
        ax.set(title=title,xlabel='x (mm)',ylabel='y (mm)'); fig.colorbar(im,ax=ax,label='kPa')
    axes[2].plot(depths,d['vertical_force_n']*1000,'o-',label='SOFA')
    axes[2].plot(depths,force*1000,'s--',label='NN')
    axes[2].set(xlabel='Depth (mm)',ylabel='Vertical force (mN)',title='Four-bump force');axes[2].legend()
    fig.savefig(OUT/'comparison.png',dpi=160);plt.close(fig)
    print(json.dumps(results,indent=2))

if __name__=='__main__': main()
