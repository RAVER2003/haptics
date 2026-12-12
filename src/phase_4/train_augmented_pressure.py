"""Standalone neural-network training and test evaluation for Phase 4.

Run: python src/phase_4/train_neural_pressure.py
Requires prepared train_pressure.npz and test_pressure.npz, not other scripts.
"""
from pathlib import Path
import json
import argparse
import time
import joblib
import numpy as np
from scipy.ndimage import gaussian_filter
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

# Dataset and output folders, relative to this project's root.
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data/geometry_dataset/batch'
OUT = ROOT / 'models/phase_4/augmented_nn'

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

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--expanded',action='store_true');args=parser.parse_args()
    global OUT
    if args.expanded:
        OUT=ROOT/'models/phase_4/diverse_nn'
        with np.load(ROOT/'data/geometry_dataset/diverse_training/train_pressure.npz') as f:d={k:f[k] for k in f.files}
    else:d=load('train')
    xs=[];ys=[]
    for k in range(4):
        c=np.rot90(d['geometry_channels'],k,axes=(2,3)).copy()
        xs.append(features(c,d['material']))
        target=np.stack([d['pressure_pa'],d['vertical_traction_pa']],axis=-1).reshape(-1,19,19,2)
        ys.append(np.rot90(target,k,axes=(1,2)).reshape(-1,361,2)/1000)
    x=np.concatenate(xs);y=np.concatenate(ys)
    model=build_neural_network()
    model.fit(x.reshape(-1,28),y.reshape(-1,2))
    OUT.mkdir(parents=True,exist_ok=True)
    artifact=dict(model=model,method='neural_network',input_shape=d['geometry_channels'].shape[1:],fixed_material=d['material'][0],reference_areas_m2=d['reference_areas_m2'],feature_version=1)
    joblib.dump(artifact,OUT/'patch_pressure_model.joblib')
    results={}
    for label,path in [('existing_test',DATA/'test_pressure.npz'),('three_bumps',ROOT/'models/phase_4/three_bumps/sofa_targets.npz'),('four_bumps',ROOT/'models/phase_4/four_bumps/sofa_targets.npz')]:
        with np.load(path) as f:t={k:f[k] for k in f.files}
        pred=decode(model,features(t['geometry_channels'],t['material']))
        results[label]=report(t,pred)
        np.savez_compressed(OUT/f'{label}_predictions.npz',pressure_pa=pred[:,:,0],vertical_traction_pa=pred[:,:,1],vertical_force_n=pred[:,:,1]@t['reference_areas_m2'])
    (OUT/'results.json').write_text(json.dumps(results,indent=2));print(json.dumps(results,indent=2),flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=2): main()
