"""Add asymmetric training geometries; original test cases remain excluded."""
from pathlib import Path
import sys,subprocess,json
import numpy as np,pandas as pd,h5py
from build_geometry_inputs import demo_mesh
import build_pressure_dataset as builder
ROOT=Path(__file__).resolve().parents[2]
FOLDER=ROOT/'data/geometry_dataset/diverse_training'

def main():
    FOLDER.mkdir(parents=True,exist_ok=True)
    specs=[dict(name='asymmetric_pair',centers=[[-2.3,-.8],[1.4,1.6]],weights=[1.,.82],widths=[1.,1.5],height=.7),
           dict(name='unequal_triplet',centers=[[-2.5,1.4],[.8,-2.1],[2.4,1.6]],weights=[1.,.75,.92],widths=[1.4,1.,1.2],height=.6)]
    records=[]
    def run(script,*args):
        subprocess.run([sys.executable,str(Path(__file__).parent/script),*map(str,args)],cwd=ROOT,check=True)
    for spec in specs:
        folder=FOLDER/spec['name'];folder.mkdir(exist_ok=True)
        (folder/'spec.json').write_text(json.dumps(spec,indent=2))
        vertices,faces=demo_mesh();n=len(vertices)//2;xy=vertices[:n,:2]*1000
        z=sum(w*np.exp(-np.sum((xy-c)**2,axis=1)/(2*s*s)) for c,w,s in zip(np.array(spec['centers']),spec['weights'],spec['widths']))
        vertices[:n,2]=spec['height']*(z/z.max()-1)/1000;vertices[n:,2]=vertices[:n,2].min()-.001
        np.savez_compressed(folder/'rigid_mesh.npz',vertices=vertices,triangles=faces)
        run('build_geometry_inputs.py','--mesh',folder/'rigid_mesh.npz','--mesh-units','m','--depth-mm',0,'--output',folder/'geometry_inputs.npz')
        for setup in ['shaped-rigid','shaped-soft']:
            path=folder/f'{setup}.h5'
            if not path.exists():run('run_geometry_case.py','--geometry',folder/'geometry_inputs.npz','--setup',setup,'--output',path)
            with h5py.File(path) as f:
                depths=f['trajectory/depth_mm'][:]
                for i in np.flatnonzero(depths[:np.argmax(depths)+1]>0):
                    records.append(dict(shape_id=spec['name'],setup=setup,family=spec['name'],depth_mm=depths[i],frame=i,source_file=path.relative_to(ROOT).as_posix(),geometry_file=(folder/'geometry_inputs.npz').relative_to(ROOT).as_posix()))
    original=pd.read_csv(ROOT/'data/geometry_dataset/batch/train.csv')
    table=pd.concat([original,pd.DataFrame(records)],ignore_index=True)
    table.to_csv(FOLDER/'train.csv',index=False)
    builder.FOLDER=FOLDER
    d,_=builder.build('train');np.savez_compressed(FOLDER/'train_pressure.npz',**d)
    print('Saved expanded training:',len(d['pressure_pa']),'frames;',len(np.unique(d['shape_id'])),'geometries',flush=True)
if __name__=='__main__':main()
