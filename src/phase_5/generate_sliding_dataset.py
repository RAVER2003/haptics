"""Parallel Phase 5 dataset: independent trajectories, whole-run splits, resumable runs.

Default writes dataset_v2. --plan does not initialize SOFA.
--check-startup initializes scenes and exits without solving any frames.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np
from regional_targets import save_regional_targets

PROJECT_ROOT=Path(__file__).resolve().parents[2]
SCRIPT_DIR=Path(__file__).resolve().parent
DATASET_DIR=PROJECT_ROOT/'data/phase_5/dataset_v2'
DT_S=.01
# Do not increase motion increments to obtain speed. These bounds are at or
# below the maxima in the earlier 0.01 s reference motion.
MAX_XY_INCREMENT_MM=.006
MAX_DEPTH_INCREMENT_MM=.003
YOUNG_MODULUS_PA=40000.
POISSON_RATIO=.35
PROFILES=('return','partial_reverse','turn','unload_slide')


def file_hash(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def atomic_json(path,value):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.pending')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')
    os.replace(tmp,path)


def write_csv(path,rows):
    if not rows:return
    path=Path(path);tmp=path.with_suffix('.pending.csv')
    with tmp.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    os.replace(tmp,path)


def planned_cases():
    # Stratified deterministic coverage, rather than a large Cartesian product.
    # Rotated or repeated frames are never split out of their parent trajectory.
    for split,n,seed in [('train',16,20261120),('validation',4,20261121),('test',4,20261122)]:
        rng=np.random.default_rng(seed)
        parameters=[(rng.permutation(n)+.5)/n for _ in range(3)]
        angles=(rng.permutation(n)%8)*45.
        for i in range(n):
            angle=float(angles[i]) if split=='train' else (i*90.+(22.5 if split=='validation' else 67.5))
            yield dict(split=split,trajectory_id=f'{split}_{i:03d}',
                mu=round(.15+.45*parameters[0][i],6),
                depth_mm=round(.06+.14*parameters[1][i],6),
                distance_mm=round(.12+.68*parameters[2][i],6),
                angle_deg=angle,profile=PROFILES[i%4],cycles=1)
    # Controls are separate from training/validation/test.
    for i,angle in enumerate((0.,90.)):
        yield dict(split='control',trajectory_id=f'control_{i:03d}',mu=0.,
            depth_mm=.15,distance_mm=.5,angle_deg=angle,profile='return',cycles=1)


def build_protocol(case):
    rows=[];current=np.zeros(3);clock=0.
    def append(stage,state,rate):
        rows.append(dict(time_s=round(clock,10),stage=stage,depth_mm=float(state[0]),
            x_offset_mm=float(state[1]),y_offset_mm=float(state[2]),
            depth_rate_mm_s=float(rate[0]),x_velocity_mm_s=float(rate[1]),y_velocity_mm_s=float(rate[2])))
    append('start',current,np.zeros(3))
    def segment(stage,target,hold=False):
        nonlocal current,clock
        target=np.asarray(target,float);change=target-current;start=current.copy()
        # Smoothstep's maximum derivative is 1.5. Five hold samples retain
        # numerical relaxation checks without fifty identical dwell commands.
        count=5 if hold else max(2,int(np.ceil(max(
            1.5*abs(change[0])/MAX_DEPTH_INCREMENT_MM,
            1.5*np.linalg.norm(change[1:])/MAX_XY_INCREMENT_MM))))
        duration=count*DT_S
        for step in range(1,count+1):
            u=step/count;s=3*u*u-2*u*u*u;rate=6*u*(1-u)/duration
            clock+=DT_S;append(stage,start+s*change,rate*change)
        current=target
    d=case['depth_mm'];a=case['distance_mm'];theta=np.deg2rad(case['angle_deg'])
    rotation=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
    def target(depth,u,v=0.):return np.r_[depth,rotation@np.array([u,v])]
    segment('press',target(d,0));segment('hold',current,True)
    segment('slide_out',target(d,a));segment('hold_out',current,True)
    profile=case['profile']
    if profile=='partial_reverse':
        segment('partial_reverse',target(d,.3*a))
        segment('short_reload',target(d,.6*a))
    elif profile=='turn':
        segment('turn',target(d,.5*a,.5*a))
    elif profile=='unload_slide':
        segment('unload_slide',target(.6*d,.5*a));d*=.6
    elif profile!='return':raise ValueError(profile)
    segment('slide_return',target(d,0));segment('hold_returned',current,True)
    segment('release',target(-.1,0))
    validate_protocol(rows)
    return rows


def validate_protocol(rows):
    values=np.array([[r[k] for k in ('time_s','depth_mm','x_offset_mm','y_offset_mm')] for r in rows])
    if not np.isfinite(values).all():raise ValueError('Nonfinite protocol')
    np.testing.assert_allclose(np.diff(values[:,0]),DT_S,atol=1e-9,rtol=0)
    if np.max(np.abs(np.diff(values[:,1])))>MAX_DEPTH_INCREMENT_MM+1e-10:raise ValueError('Depth increment too large')
    if np.max(np.linalg.norm(np.diff(values[:,2:],axis=0),axis=1))>MAX_XY_INCREMENT_MM+1e-10:raise ValueError('Sliding increment too large')
    if not np.allclose(values[0,1:],0) or not np.allclose(values[-1,1:],[-.1,0,0]):raise ValueError('Invalid start/release')


def check_result(npz_path,csv_path,protocol,case):
    with np.load(npz_path,allow_pickle=False) as f:d={k:f[k] for k in f.files}
    with Path(csv_path).open(newline='',encoding='utf-8') as f:rows=list(csv.DictReader(f))
    n=len(protocol);nodes=1575;patches=225
    if len(rows)!=n or str(d['schema_version'])!='phase5_sliding_v2':raise ValueError('Unexpected result schema/length')
    for key in ('time_s','depth_mm','x_offset_mm','y_offset_mm'):
        expected=np.array([r[key] for r in protocol])
        np.testing.assert_allclose(d[key],expected,atol=1e-9,rtol=0)
        np.testing.assert_allclose([float(r[key]) for r in rows],expected,atol=1e-9,rtol=0)
    if not np.array_equal(d['stage'],[r['stage'] for r in protocol]):raise ValueError('Stage labels differ')
    for key,value in [('mu',case['mu']),('young_modulus_pa',YOUNG_MODULUS_PA),('poisson_ratio',POISSON_RATIO),
                      ('normal_penalty_pa_per_m',1e9),('tangential_penalty_pa_per_m',1e8)]:
        np.testing.assert_allclose(d[key],value,rtol=1e-12,atol=1e-12)
    expected_shapes={'patch_force_xyz_n':(n,patches,3),'displacement_m':(n,nodes,3),
        'normal_pressure_pa':(n,patches),'slip_increment_xy_m':(n,patches,2),
        'elastic_tangential_displacement_xy_m':(n,patches,2),'sliding_dissipation_j':(n,patches)}
    for key,shape in expected_shapes.items():
        if d[key].shape!=shape or not np.isfinite(d[key]).all():raise ValueError(f'Invalid {key}')
    if d['tetrahedra'].shape!=(7056,4):raise ValueError('Wrong mesh')
    force=d['patch_force_xyz_n'];normal=force[:,:,2];tangent=np.linalg.norm(force[:,:,:2],axis=2);total=force.sum(axis=1)
    np.testing.assert_allclose(total,[[float(r[f'force_{axis}_n']) for axis in 'xyz'] for r in rows],atol=1e-12,rtol=1e-8)
    if normal.min() < -1e-12 or d['normal_pressure_pa'].min() < -1e-12:raise ValueError('Tensile contact')
    if np.any(tangent>case['mu']*normal+1e-10):raise ValueError('Coulomb violation')
    if d['sliding_dissipation_j'].min() < -1e-12:raise ValueError('Negative dissipation')
    np.testing.assert_allclose(d['sliding_dissipation_j'],-np.sum(force[:,:,:2]*d['slip_increment_xy_m'],axis=2),atol=1e-12,rtol=1e-8)
    kt=1e8*d['reference_patch_areas_m2']
    np.testing.assert_allclose(force[:,:,:2],-kt[None,:,None]*d['elastic_tangential_displacement_xy_m'],atol=1e-10,rtol=1e-8)
    audit=np.array([[float(r[k]) for k in ('free_residual_n','balance_error_n','minimum_j')] for r in rows])
    tolerance=np.maximum(1e-7,np.linalg.norm(total,axis=1)*1e-5)
    if not np.isfinite(audit).all() or np.any(audit[:,:2]>tolerance[:,None]) or np.any(audit[:,2]<=0):raise ValueError('Mechanical audit failed')
    if np.abs(d['displacement_m'][:,d['fixed_ids']]).max()>1e-12:raise ValueError('Backing moved')
    if np.linalg.norm(force[-1])>1e-7 or np.linalg.norm(d['displacement_m'][-1],axis=1).max()>1e-7:raise ValueError('Release failed')
    hold=np.array(['hold' in s for s in d['stage']])
    slipnorm=np.linalg.norm(d['slip_increment_xy_m'],axis=2)
    warnings=[]
    # A review flag, not a claim that this threshold establishes accuracy.
    holdmax=float(slipnorm[hold].max()*1e6) if hold.any() else 0.
    if holdmax>.1:warnings.append('hold_slip_above_0.1_um')
    return dict(frames=n,peak_normal_force_n=float(total[:,2].max()),
        peak_tangential_force_n=float(np.linalg.norm(total[:,:2],axis=1).max()),
        sliding_dissipation_j=float(d['sliding_dissipation_j'].sum()),
        hold_max_slip_um=holdmax,review_flags=';'.join(warnings),
        slide_frame_fraction=float(np.mean(np.any(slipnorm>1e-9,axis=1))),
        max_free_residual_n=float(audit[:,0].max()))


@contextmanager
def dataset_lock(folder):
    # OS-held lock is released even if the generator crashes; no stale lock removal needed.
    path=folder/'.generator.lock'
    with path.open('a+b') as f:
        if path.stat().st_size==0:f.write(b' ');f.flush()
        f.seek(0)
        try:
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as exc:raise RuntimeError('Another generator owns this dataset.') from exc
        try:yield
        finally:
            f.seek(0)
            if os.name=='nt':msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
            else:fcntl.flock(f,fcntl.LOCK_UN)


class Processes:
    def __init__(self,threads):
        self.threads=threads;self.stop=threading.Event();self.lock=threading.Lock();self.active={}
    def run(self,command,log):
        env=os.environ.copy()
        for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
            env[key]=str(self.threads)
        env['PYTHONUNBUFFERED']='1';env['MPLBACKEND']='Agg'
        with Path(log).open('w',encoding='utf-8') as output:
            with self.lock:
                if self.stop.is_set():raise RuntimeError('Batch stopped before launch')
                flags=(subprocess.CREATE_NEW_PROCESS_GROUP|subprocess.CREATE_NO_WINDOW) if os.name=='nt' else 0
                process=subprocess.Popen(command,cwd=PROJECT_ROOT,env=env,stdout=output,stderr=subprocess.STDOUT,
                    creationflags=flags,start_new_session=os.name!='nt')
                self.active[process.pid]=process
            try:
                code=process.wait()
                if code:
                    tail='\n'.join(Path(log).read_text(encoding='utf-8',errors='replace').splitlines()[-12:])
                    raise RuntimeError(f'SOFA exit {code}; see {log}\n{tail}')
            finally:
                with self.lock:self.active.pop(process.pid,None)
    def cancel(self):
        self.stop.set()
        with self.lock:processes=list(self.active.values())
        for process in processes:
            if process.poll() is not None:continue
            if os.name=='nt':
                subprocess.run(['taskkill','/PID',str(process.pid),'/T','/F'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            else:
                import signal
                try:os.killpg(process.pid,signal.SIGTERM)
                except ProcessLookupError:pass


def run_case(case,folder,sources,processes,startup=False):
    folder.mkdir(parents=True,exist_ok=True);protocol=build_protocol(case)
    specification=dict(**case,version=2,command_interval_s=DT_S,points=15,layers=7,
        young_modulus_pa=YOUNG_MODULUS_PA,poisson_ratio=POISSON_RATIO,
        normal_penalty_pa_per_m=1e9,tangential_penalty_pa_per_m=1e8,
        source_sha256=sources,protocol_sha256=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest())
    spec=folder/'case.json'
    if spec.exists() and json.loads(spec.read_text())!=specification:raise RuntimeError('Case/source changed; use a new dataset directory.')
    if not spec.exists() and (folder/'sliding_result.npz').exists():raise RuntimeError('Untracked output exists')
    atomic_json(spec,specification)
    write_csv(folder/'protocol.csv',protocol)
    atomic_json(folder/'settings.json',dict(young_modulus_pa=YOUNG_MODULUS_PA,poisson_ratio=POISSON_RATIO))
    npz=folder/'sliding_result.npz';csv_path=folder/'sliding_result.csv';receipt=folder/'complete.json'
    before=time.perf_counter()
    command=[sys.executable,str(SCRIPT_DIR/'run_sliding_case.py'),'--mu',str(case['mu']),
        '--protocol',str(folder/'protocol.csv'),'--settings',str(folder/'settings.json'),
        '--output-dir',str(folder),'--run-name','result']
    if startup:
        processes.run(command+['--startup-check'],folder/'simulation.log')
        if 'STARTUP_READY:' not in (folder/'simulation.log').read_text():raise RuntimeError('Scene did not reach startup marker')
        return dict(trajectory_id=case['trajectory_id'],startup_ready=True,solved_frames=0)
    reused=npz.exists() and csv_path.exists()
    if receipt.exists():
        old=json.loads(receipt.read_text())
        for name in ('sliding_result.npz','sliding_result.csv','regional_targets.npz'):
            if not (folder/name).exists() or file_hash(folder/name)!=old['output_sha256'][name]:raise RuntimeError(f'Completed output changed: {name}')
    if not reused:
        print(f"START {case['trajectory_id']}: {len(protocol)} frames, {case['profile']}, {case['angle_deg']} deg",flush=True)
        processes.run(command,folder/'simulation.log')
    quality=check_result(npz,csv_path,protocol,case)
    force_error=save_regional_targets(npz,folder/'regional_targets.npz')
    record=dict(**case,**quality,source_file=str(npz.resolve()),
        regional_file=str((folder/'regional_targets.npz').resolve()),
        elapsed_seconds=round(time.perf_counter()-before,3),reused=reused)
    atomic_json(receipt,dict(record=record,regional_force_error_n=force_error,
        output_sha256={name:file_hash(folder/name) for name in ('sliding_result.npz','sliding_result.csv','regional_targets.npz')}))
    return record


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=min(4,max(1,(os.cpu_count() or 2)//2)))
    parser.add_argument('--threads-per-worker',type=int,default=1)
    parser.add_argument('--split',choices=['all','train','validation','test','control'],default='all')
    parser.add_argument('--limit',type=int)
    parser.add_argument('--output-dir',type=Path,default=DATASET_DIR)
    parser.add_argument('--plan',action='store_true',help='Preview exact workloads; no SOFA simulation.')
    parser.add_argument('--check-startup',action='store_true',help='Initialize up to two scenes and exit, zero frames solved.')
    args=parser.parse_args()
    if args.workers<1 or args.threads_per_worker<1 or (args.limit is not None and args.limit<1):parser.error('Counts must be positive')
    cases=[c for c in planned_cases() if args.split=='all' or c['split']==args.split]
    if args.limit is not None:cases=cases[:args.limit]
    protocol_hashes=[hashlib.sha256(json.dumps(build_protocol(c),sort_keys=True).encode()).hexdigest()+str(c['mu']) for c in cases]
    if len(set(protocol_hashes))!=len(cases):raise RuntimeError('Duplicate trajectories in plan')
    print(f"Workers: {args.workers}; numerical threads/worker: {args.threads_per_worker}",flush=True)
    for split in sorted({c['split'] for c in cases}):
        selected=[c for c in cases if c['split']==split]
        print(f"{split}: {len(selected)} trajectories; {sum(len(build_protocol(c)) for c in selected)} command frames",flush=True)
    print('One main loading/reversal trajectory per case; no duplicated two-cycle runs.',flush=True)
    sources={str(path.relative_to(PROJECT_ROOT)):file_hash(path) for path in
        [Path(__file__),SCRIPT_DIR/'run_sliding_case.py',SCRIPT_DIR/'friction_contact.py',
         SCRIPT_DIR/'regional_targets.py',PROJECT_ROOT/'src/phase_4/run_geometry_case.py']}
    if args.plan:
        for c in cases:print(c['trajectory_id'],c['profile'],f"mu={c['mu']:.4f}",f"depth={c['depth_mm']:.4f}",f"distance={c['distance_mm']:.4f}",f"angle={c['angle_deg']}",f"frames={len(build_protocol(c))}")
        return
    processes=Processes(args.threads_per_worker)
    if args.check_startup:
        with tempfile.TemporaryDirectory(prefix='phase5_startup_') as temp:
            with ThreadPoolExecutor(max_workers=min(2,args.workers)) as pool:
                try:
                    futures=[pool.submit(run_case,c,Path(temp)/c['trajectory_id'],sources,processes,True) for c in cases[:min(2,args.workers)]]
                    for future in as_completed(futures):print(future.result(),flush=True)
                finally:processes.cancel()
        print('Startup check finished. No simulations or dataset jobs remain running.',flush=True)
        return
    output=args.output_dir.resolve();output.mkdir(parents=True,exist_ok=True)
    with dataset_lock(output):
        atomic_json(output/'plan.json',dict(version=2,cases=cases,source_sha256=sources,
            scope='Fixed flat pad/plate, fixed material, rate-independent friction; whole-trajectory splits.'))
        records=[];failures=[];finished=False;started=time.perf_counter()
        status_name=('status' + (f'_{args.split}' if args.split!='all' else '')
                     + ('_partial' if args.limit else '') + '.json')
        def save_status():
            atomic_json(output/status_name,dict(finished=finished,complete=finished and not failures and len(records)==len(cases),
                planned=len(cases),successful=len(records),failures=failures,elapsed_seconds=time.perf_counter()-started,
                workers=args.workers))
            suffix='_partial' if args.limit else ''
            for split in {c['split'] for c in cases}:
                selected=sorted([r for r in records if r['split']==split],key=lambda r:r['trajectory_id'])
                if selected:write_csv(output/f'{split}{suffix}.csv',selected)
        save_status()
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures={pool.submit(run_case,c,output/c['trajectory_id'],sources,processes):c for c in cases}
            try:
                for future in as_completed(futures):
                    c=futures[future]
                    try:
                        record=future.result();records.append(record)
                        print(f"DONE {c['trajectory_id']} ({len(records)}/{len(cases)}): {record['elapsed_seconds']/60:.1f} min; reused={record['reused']}",flush=True)
                    except Exception as exc:
                        failures.append(dict(trajectory_id=c['trajectory_id'],error=str(exc)))
                        print(f"FAILED {c['trajectory_id']}: {exc}",flush=True)
                    save_status()
            except BaseException:
                processes.cancel()
                for future in futures:future.cancel()
                save_status()
                raise
            finally:processes.cancel()
        finished=True;save_status()
        if failures:raise RuntimeError(f'{len(failures)} failed trajectories; inspect status and case logs. Dataset is incomplete.')
        print('All selected cases verified; raw and 6x6 regional labels saved. No model trained.',flush=True)

if __name__=='__main__':main()
