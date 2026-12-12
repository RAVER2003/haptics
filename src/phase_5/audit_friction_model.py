"""Check causal online use and command-step sensitivity on validation only.

These are surrogate consistency checks, not new physical convergence evidence.
"""
from pathlib import Path
import argparse
import json
import numpy as np
import torch
from train_friction_model import (DATA_DIR, MODEL_DIR, FrictionPredictor,
                                  load_sequences, predict_sequence)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DATA_DIR)
    parser.add_argument('--model', type=Path, default=MODEL_DIR/'friction_model.pt')
    parser.add_argument('--output', type=Path, default=MODEL_DIR/'consistency_audit.json')
    args = parser.parse_args()
    torch.set_num_threads(1)
    sequences, areas, metadata = load_sequences(args.data, 'validation')
    checkpoint = torch.load(args.model, map_location='cpu', weights_only=True)
    if checkpoint['data_files_sha256'] != metadata['files_sha256']:
        raise ValueError('Model/data version mismatch')
    predictor = FrictionPredictor(args.model)
    results = []
    for seq in sequences:
        predictor.reset()
        batch = predict_sequence(predictor.model, seq, 'cpu')
        online = np.stack([predictor.step(*c, seq['mu'])['traction_xyz_pa'].reshape(36,3)
                           for c in seq['command']])
        np.testing.assert_allclose(online, batch, rtol=2e-5, atol=.003)
        predictor.reset()
        doubled, held, hold_change = [], [], []
        # Separate predictors preserve each path's own history.
        hold_predictor = FrictionPredictor(args.model)
        for i,c in enumerate(seq['command']):
            if i:
                predictor.step(*((seq['command'][i-1]+c)/2), seq['mu'])
            doubled.append(predictor.step(*c,seq['mu'])['traction_xyz_pa'].reshape(36,3))
            first = hold_predictor.step(*c,seq['mu'])['traction_xyz_pa'].reshape(36,3)
            second = hold_predictor.step(*c,seq['mu'])['traction_xyz_pa'].reshape(36,3)
            hold_change.append(second-first)
            held.append(first)
        refined=np.asarray(doubled)
        denom=(online**2*areas[None,:,None]).sum()
        relative=100*np.sqrt(((refined-online)**2*areas[None,:,None]).sum()/max(denom,1e-20))
        force_change=((refined-online)*areas[None,:,None]).sum(axis=1)*1000
        changes=np.asarray(hold_change)
        results.append(dict(trajectory_id=seq['id'],
            online_batch_max_difference_pa=float(np.abs(online-batch).max()),
            halved_command_step_map_difference_pct=float(relative),
            halved_command_step_force_rmse_mn=np.sqrt(np.mean(force_change**2,axis=0)).tolist(),
            repeated_command_max_map_change_pa=float(np.abs(changes).max()),
            inserted_holds_max_map_change_pa=float(np.abs(np.asarray(held)-online).max())))
    report=dict(architecture=checkpoint['architecture'], results=results,
        note='Validation only. Step subdivision uses interpolated commands, not new SOFA labels. This tests model consistency, not physical accuracy.')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
