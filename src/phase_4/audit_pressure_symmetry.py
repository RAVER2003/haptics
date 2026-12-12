"""Check quarter-turn consistency of the frozen network on a square isotropic pad."""
import json,time
import numpy as np,joblib
from threadpoolctl import threadpool_limits
from train_neural_pressure import ROOT,features,decode,report

def main():
    out=ROOT/'models/phase_4/improvement';out.mkdir(exist_ok=True)
    model=joblib.load(ROOT/'models/phase_4/patch_pressure_model.joblib')['model']
    results={}
    for label,path in [('existing_test',ROOT/'data/geometry_dataset/batch/test_pressure.npz'),('three_bumps',ROOT/'models/phase_4/three_bumps/sofa_targets.npz'),('four_bumps',ROOT/'models/phase_4/four_bumps/sofa_targets.npz')]:
        if not path.exists():continue
        with np.load(path) as f:d={k:f[k] for k in f.files}
        predictions=[]
        for k in range(4):
            c=np.rot90(d['geometry_channels'],k,axes=(2,3)).copy()
            y=decode(model,features(c,d['material'])).reshape(len(c),19,19,2)
            predictions.append(np.rot90(y,-k,axes=(1,2)).reshape(len(c),361,2))
        avg=np.mean(predictions,axis=0)
        results[label]={'original':report(d,predictions[0]),'four_rotation_average':report(d,avg)}
        np.savez_compressed(out/f'{label}_rotation_predictions.npz',pressure_pa=avg[:,:,0],vertical_traction_pa=avg[:,:,1])
    (out/'symmetry_audit.json').write_text(json.dumps(results,indent=2))
    print(json.dumps(results,indent=2))
if __name__=='__main__':
    with threadpool_limits(limits=2):main()
