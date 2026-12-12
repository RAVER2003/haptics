"""GPU pressure transformer with geometry-group validation and rotation augmentation.
Standalone: python src/phase_4/train_pressure_transformer.py
"""
from pathlib import Path
import json, time, argparse
import numpy as np
from scipy.ndimage import gaussian_filter
import torch
from torch import nn
from sklearn.model_selection import LeaveOneGroupOut
ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'data/geometry_dataset/batch'
OUT=ROOT/'models/phase_4/transformer'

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


class PressureTransformer(nn.Module):
    def __init__(self, mean, scale):
        super().__init__()
        self.register_buffer('mean',torch.as_tensor(mean,dtype=torch.float32))
        self.register_buffer('scale',torch.as_tensor(scale,dtype=torch.float32))
        self.embedding=nn.Linear(28,48)
        self.encoder=nn.TransformerEncoder(nn.TransformerEncoderLayer(
            d_model=48,nhead=4,dim_feedforward=96,dropout=0.,batch_first=True,
            norm_first=True,activation='gelu'),num_layers=2,enable_nested_tensor=False)
        self.head=nn.Sequential(nn.Linear(48,32),nn.GELU(),nn.Linear(32,2))
        nn.init.constant_(self.head[-1].bias,-3.)
    def forward(self,x):
        h=self.embedding((x-self.mean)/self.scale)
        return torch.nn.functional.softplus(self.head(self.encoder(h)))

def load(path):
    with np.load(path) as f:return {k:f[k] for k in f.files}

def augment(d,indices):
    xs=[];ys=[]
    for k in range(4):
        c=np.rot90(d['geometry_channels'][indices],k,axes=(2,3)).copy()
        xs.append(features(c,d['material'][indices]))
        y=np.stack([d['pressure_pa'][indices],d['vertical_traction_pa'][indices]],axis=-1)
        ys.append(np.rot90(y.reshape(-1,19,19,2),k,axes=(1,2)).reshape(-1,361,2)/1000)
    return np.concatenate(xs).astype('float32'),np.concatenate(ys).astype('float32')

def train(x,y,epochs,device):
    torch.manual_seed(42)
    mean=x.mean(axis=(0,1));scale=np.maximum(x.std(axis=(0,1)),.01)
    model=PressureTransformer(mean,scale).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,epochs,eta_min=.00005)
    x=torch.tensor(x,device=device);y=torch.tensor(y,device=device)
    for epoch in range(epochs):
        model.train();total=0.
        for ids in torch.randperm(len(x),device=device).split(32):
            pred=model(x[ids]);target=y[ids]
            # Relative per-frame loss gives shallow frames equal importance.
            loss=((pred-target).square().mean((1,2))/(target.square().mean((1,2))+.0001)).mean()
            optimizer.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
            total+=float(loss.detach())
        scheduler.step()
        if (epoch+1)%50==0: print(f'epoch {epoch+1}: loss {total/(len(x)/32):.5f}',flush=True)
    model.eval();return model

@torch.no_grad()
def infer(model,x,device):
    values=[]
    for chunk in np.array_split(x,max(1,int(np.ceil(len(x)/32)))):
        values.append(model(torch.as_tensor(chunk,dtype=torch.float32,device=device)).cpu().numpy()*1000)
    return np.concatenate(values)

def score(d,p):
    return metrics(d['pressure_pa'],p[:,:,0],d['vertical_force_n'],p[:,:,1]@d['reference_areas_m2'],d['reference_areas_m2'])

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--epochs',type=int,default=200);args=parser.parse_args()
    if not torch.cuda.is_available():raise RuntimeError('CUDA GPU is required for this training run.')
    torch.set_num_threads(2);device='cuda';print(torch.cuda.get_device_name(),flush=True)
    OUT.mkdir(parents=True,exist_ok=True)
    d=load(DATA/'train_pressure.npz');base=features(d['geometry_channels'],d['material'])
    oof=np.empty((len(base),361,2))
    for fold,(fit,val) in enumerate(LeaveOneGroupOut().split(base,groups=d['shape_id']),1):
        x,y=augment(d,fit);model=train(x,y,args.epochs,device)
        oof[val]=infer(model,base[val],device)
        print(f'Finished geometry fold {fold}/8',flush=True)
    result={'validation':score(d,oof),'epochs':args.epochs,'device':torch.cuda.get_device_name(),
            'scope':'Fixed material/grid, quasistatic loading; four rotations augment training only.'}
    np.savez_compressed(OUT/'validation_predictions.npz',pressure_pa=oof[:,:,0],vertical_traction_pa=oof[:,:,1])
    print(json.dumps(result),flush=True)
    x,y=augment(d,np.arange(len(base)));model=train(x,y,args.epochs,device)
    torch.save(model.state_dict(),OUT/'pressure_transformer.pt')
    for label,path in [('existing_test',DATA/'test_pressure.npz'),('three_bumps',ROOT/'models/phase_4/three_bumps/sofa_targets.npz'),('four_bumps',ROOT/'models/phase_4/four_bumps/sofa_targets.npz')]:
        t=load(path);pred=infer(model,features(t['geometry_channels'],t['material']),device)
        result[label]=score(t,pred)
        np.savez_compressed(OUT/f'{label}_predictions.npz',pressure_pa=pred[:,:,0],vertical_traction_pa=pred[:,:,1],vertical_force_n=pred[:,:,1]@t['reference_areas_m2'])
    (OUT/'results.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
