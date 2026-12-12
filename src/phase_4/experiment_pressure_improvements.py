"""Standalone neural-network training and test evaluation for Phase 4.

Run: python src/phase_4/train_neural_pressure.py
Requires prepared train_pressure.npz and test_pressure.npz, not other scripts.
"""
from pathlib import Path
import json
import time
import joblib
import numpy as np
from scipy.ndimage import gaussian_filter
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from sklearn.ensemble import ExtraTreesRegressor, ExtraTreesClassifier
from sklearn.model_selection import LeaveOneGroupOut

# Dataset and output folders, relative to this project's root.
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data/geometry_dataset/batch'
OUT = ROOT / 'models/phase_4/improvement'

# Neural-network architecture and training settings.
def build_neural_network():
    return make_pipeline(
        StandardScaler(),
        MLPRegressor(
            hidden_layer_sizes=(64, 64),  # Two hidden layers of 64 neurons.
            activation='relu',
            solver='adam',
            max_iter=180,
            batch_size=512,
            early_stopping=False,
            alpha=0.01,
            learning_rate_init=0.001,
            random_state=42,
            tol=1e-5,
            n_iter_no_change=20,
        ),
    )

def load(split):
    with np.load(DATA/f'{split}_pressure.npz', allow_pickle=False) as f:
        return {k: f[k] for k in f.files}

def features(channels, material):
    """Only gap, thickness, coverage and material; spatial context is input-derived."""
    c = np.asarray(channels, float)
    gap, thick, mask = c[:,2]*1000, c[:,3]*1000, c[:,4]
    values = [gap, thick, mask]
    # Derivatives and neighbourhood summaries let a shared patch model see shape.
    for field in (gap, thick):
        dy, dx = np.gradient(field, axis=(1,2))
        values += [dx, dy, dx*dx+dy*dy,
                   np.gradient(dx, axis=2)+np.gradient(dy, axis=1)]
        for sigma in (1., 2., 4.):
            values.append(gaussian_filter(field, sigma=(0,sigma,sigma)))
    overlap = np.maximum(-gap, 0)*mask
    for sigma in (1., 2., 4.):
        values.append(gaussian_filter(overlap, sigma=(0,sigma,sigma)))
    for scalar in (gap.min(axis=(1,2)), overlap.mean(axis=(1,2)),
                   (overlap>0).mean(axis=(1,2)), thick.mean(axis=(1,2)),
                   material[:,0]/40000, material[:,1]/.35):
        values.append(np.broadcast_to(scalar[:,None,None], gap.shape))
    yy, xx = np.meshgrid(np.linspace(-1,1,gap.shape[1]),
                         np.linspace(-1,1,gap.shape[2]), indexing='ij')
    values += [np.broadcast_to(xx,gap.shape), np.broadcast_to(yy,gap.shape)]
    return np.stack(values, axis=-1).reshape(len(c), -1, len(values))

def metrics(reference_p, predicted_p, reference_f, predicted_f, areas):
    numerator = np.sum(areas*(predicted_p-reference_p)**2, axis=1)
    denominator = np.sum(areas*reference_p**2, axis=1)
    if np.any(denominator <= 0) or np.any(reference_f <= 0):
        raise ValueError("Metrics require positive-loading frames.")
    error = 100*np.sqrt(numerator/denominator)
    return dict(
        pooled_pressure_error_pct=float(100*np.sqrt(numerator.sum()/denominator.sum())),
        mean_pressure_error_pct=float(error.mean()), worst_pressure_error_pct=float(error.max()),
        force_rmse_mn=float(np.sqrt(np.mean((predicted_f-reference_f)**2))*1000),
        mean_force_error_pct=float(100*np.mean(np.abs(predicted_f-reference_f)/reference_f)),
    )


def decode(model, x):
    raw = model.predict(x.reshape(-1,x.shape[-1]))
    return np.maximum(raw.reshape(x.shape[0],x.shape[1],2),0)*1000

def predict(artifact, channels, material):
    channels, material = np.asarray(channels), np.asarray(material)
    if tuple(channels.shape[1:]) != tuple(artifact['input_shape']):
        raise ValueError('Use the grid shape used in training.')
    if not np.allclose(material,artifact['fixed_material'],rtol=0,atol=1e-8):
        raise ValueError('Only the trained material is supported.')
    maps = decode(artifact['model'],features(channels,material))
    return maps[:,:,0], maps[:,:,1], maps[:,:,1]@artifact['reference_areas_m2']

def report(d, pred):
    force = pred[:,:,1] @ d['reference_areas_m2']
    result = metrics(d['pressure_pa'], pred[:,:,0], d['vertical_force_n'],
                     force, d['reference_areas_m2'])
    total = np.sum(pred[:,:,1]*d['reference_areas_m2'])
    result['false_contact_force_pct'] = float(100*np.sum(
        pred[:,:,1]*d['reference_areas_m2']*(d['pressure_pa']<=1))/max(total,1e-20))
    return result

def fit_candidate(name,x,y,depth):
    flat=x.reshape(-1,x.shape[-1])
    scale=np.repeat(depth, x.shape[1])[:,None]
    target=y.reshape(-1,2)/scale
    if name=='scaled_nn':
        reg=make_pipeline(StandardScaler(),MLPRegressor(hidden_layer_sizes=(32,32),
            max_iter=140,batch_size=512,alpha=.01,random_state=42,tol=1e-5,n_iter_no_change=15))
        reg.fit(flat,target)
        return dict(reg=reg,gate=None)
    reg=ExtraTreesRegressor(n_estimators=100,min_samples_leaf=2,max_features=.9,n_jobs=2,random_state=42)
    if name=='gated_trees':
        active=y.reshape(-1,2)[:,0]>.001
        gate=ExtraTreesClassifier(n_estimators=80,min_samples_leaf=2,n_jobs=2,random_state=42)
        gate.fit(flat,active)
        reg.fit(flat[active],target[active])
    else:
        gate=None
        reg.fit(flat,target)
    return dict(reg=reg,gate=gate)

def infer(a,x,depth):
    flat=x.reshape(-1,x.shape[-1])
    values=np.maximum(a['reg'].predict(flat),0)
    if a['gate'] is not None:
        probability=a['gate'].predict_proba(flat)[:,1]
        values*=probability[:,None]
    return values.reshape(len(x),x.shape[1],2)*depth[:,None,None]*1000

def detailed(d,p):
    result=report(d,p)
    area=d['reference_areas_m2']
    e=100*np.sqrt(np.sum(area*(p[:,:,0]-d['pressure_pa'])**2,axis=1)/np.sum(area*d['pressure_pa']**2,axis=1))
    result['shallow_mean_pressure_error_pct']=float(e[d['depth_mm']<=.05].mean())
    result['by_setup']={str(s):float(e[d['setup']==s].mean()) for s in np.unique(d['setup'])}
    return result

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    d=load('train'); x=features(d['geometry_channels'],d['material'])
    y=np.stack([d['pressure_pa'],d['vertical_traction_pa']],axis=-1)/1000
    results={}; saved={}
    for name in ('scaled_trees','gated_trees','scaled_nn'):
        pred=np.empty_like(y)
        for fold,(fit,val) in enumerate(LeaveOneGroupOut().split(x,y,d['shape_id']),1):
            a=fit_candidate(name,x[fit],y[fit],d['depth_mm'][fit])
            pred[val]=infer(a,x[val],d['depth_mm'][val])
            print(f'{name} {fold}/8',flush=True)
        results[name]=detailed(d,pred);saved[name]=pred
        print(json.dumps(results[name]),flush=True)
    # Fixed equal blend, assessed only on held-out training geometries.
    saved['blend']=(saved['scaled_nn']+saved['scaled_trees'])/2
    results['blend']=detailed(d,saved['blend'])
    winner=min(results,key=lambda n:results[n]['mean_pressure_error_pct'])
    names=['scaled_nn','scaled_trees'] if winner=='blend' else [winner]
    trained={n:fit_candidate(n,x,y,d['depth_mm']) for n in names}
    joblib.dump(dict(models=trained,winner=winner),OUT/'candidate.joblib')
    summary=dict(selection_metric='mean frame pressure error on geometry-held-out training folds',winner=winner,validation=results,evaluation={})
    for label,path in [('existing_test',DATA/'test_pressure.npz'),('three_bumps',ROOT/'models/phase_4/three_bumps/sofa_targets.npz'),('four_bumps',ROOT/'models/phase_4/four_bumps/sofa_targets.npz')]:
        if not path.exists(): continue
        with np.load(path) as f: t={k:f[k] for k in f.files}
        tx=features(t['geometry_channels'],t['material'])
        pred=sum(infer(a,tx,t['depth_mm']) for a in trained.values())/len(trained)
        summary['evaluation'][label]=detailed(t,pred)
        np.savez_compressed(OUT/f'{label}_predictions.npz',pressure_pa=pred[:,:,0],vertical_traction_pa=pred[:,:,1])
    old=joblib.load(ROOT/'models/phase_4/patch_pressure_model.joblib')
    # Single-frame feature preparation plus model prediction; no simulation or mesh sampling.
    tx=features(d['geometry_channels'][:1],d['material'][:1])
    timings={}
    for label in ['candidate','original_nn']:
        samples=[]
        for i in range(55):
            start=time.perf_counter()
            tx=features(d['geometry_channels'][:1],d['material'][:1])
            if label=='candidate':
                q=sum(infer(a,tx,d['depth_mm'][:1]) for a in trained.values())/len(trained)
            else: q=decode(old['model'],tx)
            if i>=5: samples.append((time.perf_counter()-start)*1000)
        timings[label]=dict(median_ms=float(np.median(samples)),p95_ms=float(np.percentile(samples,95)))
    summary['timing']=timings
    (OUT/'results.json').write_text(json.dumps(summary,indent=2))
    np.savez_compressed(OUT/'validation_predictions.npz',**saved)
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=2): main()
