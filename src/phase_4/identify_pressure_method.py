"""Identify a pressure method using training-only geometry validation.

RBF uses the original whole-map representation; other methods use shared patch
features. This compares complete pipelines, not just estimator algorithms.
"""
from pathlib import Path
import json
import numpy as np
from scipy.ndimage import gaussian_filter
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneGroupOut
from threadpoolctl import threadpool_limits
from sklearn.kernel_ridge import KernelRidge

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


def rbf_features(channels, material):
    # Physical scales are fixed in advance, not estimated from test data.
    # Each map contributes its mean squared difference to RBF distances.
    x = np.asarray(channels, float)
    scales = np.array([.001, .001, .001, .008, 1.0])
    cells = x.shape[2]*x.shape[3]
    maps = (x/scales[None, :, None, None]).reshape(len(x), -1)/np.sqrt(cells)
    properties = np.asarray(material, float)/[40000., .35]
    return np.column_stack([maps, properties])



ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT/'data/geometry_dataset/batch'
OUT = ROOT/'models/phase_4'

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

def factory(name):
    if name == 'extra_trees':
        return ExtraTreesRegressor(n_estimators=120, min_samples_leaf=2,
                                   max_features=.9, n_jobs=4, random_state=42)
    if name == 'boosted_trees':
        return MultiOutputRegressor(HistGradientBoostingRegressor(
            max_iter=200, max_leaf_nodes=23, l2_regularization=1,
            early_stopping=False, random_state=42))
    if name != 'neural_network':
        raise ValueError(f'Unknown method: {name}')
    return make_pipeline(StandardScaler(), MLPRegressor(
        hidden_layer_sizes=(64,64), max_iter=180, batch_size=512,
        early_stopping=False, alpha=.01, learning_rate_init=.001,
        random_state=42, tol=1e-5, n_iter_no_change=20))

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
    d = load('train')
    x = features(d['geometry_channels'],d['material'])
    rx = rbf_features(d['geometry_channels'],d['material'])
    y = np.stack([d['pressure_pa'],d['vertical_traction_pa']],axis=-1)/1000
    results = {}
    folds = list(LeaveOneGroupOut().split(x,y,d['shape_id']))
    for name in ('rbf','extra_trees','boosted_trees','neural_network'):
        pred = np.empty_like(y)
        for fold,(fit,val) in enumerate(folds,1):
            if name == 'rbf':
                model = KernelRidge(alpha=1e-3,kernel='rbf',gamma=1.)
                model.fit(rx[fit],y[fit].reshape(len(fit),-1))
                pred[val] = np.maximum(model.predict(rx[val]).reshape(len(val),y.shape[1],2),0)*1000
            else:
                model = factory(name)
                model.fit(x[fit].reshape(-1,x.shape[-1]),y[fit].reshape(-1,2))
                pred[val] = decode(model,x[val])
            print(f'{name}: fold {fold}/{len(folds)}',flush=True)
        results[name] = report(d,pred)
        print(json.dumps(results[name],indent=2),flush=True)
    winner = min(results,key=lambda n: results[n]['pooled_pressure_error_pct'])
    summary = dict(validation=results,selection_metric='pooled_pressure_error_pct',
        winner=winner,scope='Training-only geometry validation; comparison of complete pipelines.')
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'pressure_method_selection.json').write_text(json.dumps(summary,indent=2))
    print(f'Selected method: {winner}. No final model trained or test data read.')

if __name__ == '__main__':
    with threadpool_limits(limits=2):
        main()
