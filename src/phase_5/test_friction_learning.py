"""Small synthetic checks; no simulations or dataset training."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from train_friction_model import FrictionGRU, FrictionPredictor, INPUT_SCALES, history_features, rotate_training
from prepare_friction_dataset import verify_complete


class LearningChecks(unittest.TestCase):
    def test_normalized_and_local_memory(self):
        commands=np.array([[0,0,0],[.12,0,0],[.12,.08,.02],[.12,.08,.02],[.08,.03,-.01],[-.1,0,0]])
        raw=np.column_stack([commands,np.vstack([np.zeros(3),np.diff(commands,axis=0)]),np.full(len(commands),.3)])/INPUT_SCALES
        for version in (4,5,6,7):
            with self.subTest(version=version):
                model=FrictionGRU(version=version).eval()
                values,_=history_features(raw,version=version)
                altered=raw.copy(); altered[4:,4:6]+=1
                np.testing.assert_allclose(values[:4],history_features(altered,version=version)[0][:4])
                prediction=model(torch.tensor(values)[None])[0]
                prediction.square().mean().backward()
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad))
                with tempfile.TemporaryDirectory() as folder:
                    path=Path(folder)/'model.pt'
                    torch.save(dict(architecture=dict(version=version),model_state=model.state_dict(),region_areas_m2=[4e-6]*36),path)
                    predictor=FrictionPredictor(path)
                    online=np.stack([predictor.step(*c,.3)['traction_xyz_pa'].reshape(36,3) for c in commands])
                np.testing.assert_allclose(online,prediction.detach()[0].numpy()*1000,rtol=1e-5,atol=2e-4)
                self.assertEqual(float(np.abs(online[-1]).max()),0.)
                self.assertTrue(np.all(np.linalg.norm(online[...,:2],axis=-1)<=.3*online[...,2]+1e-4))
                if version in (6,7):
                    np.testing.assert_allclose(online[2],online[3],rtol=1e-6,atol=1e-4)

    def test_rotation_force_and_location(self):
        maps=np.zeros((2,36,3),dtype=np.float32)
        maps.reshape(2,6,6,3)[:,0,5]=[1,2,3]
        sequence=dict(id='train',x=np.zeros((2,7)),y=maps,force=maps.sum(axis=1))
        rotated=rotate_training([sequence])[1]
        np.testing.assert_allclose(rotated['y'].sum(axis=1),rotated['force'],atol=1e-6)
        np.testing.assert_allclose(rotated['y'].reshape(2,6,6,3)[:,5,5],np.tile([-2,1,3],(2,1)),atol=1e-6)

    def test_command_memory_online(self):
        torch.manual_seed(7)
        model = FrictionGRU(version=3).eval()
        commands = np.array([[0,0,0], [.1,0,0], [.1,.02,.01], [.1,-.01,.01], [-.1,0,0]])
        raw = np.column_stack([commands, np.vstack([np.zeros(3),np.diff(commands,axis=0)]), np.full(5,.4)]) / INPUT_SCALES
        features,_ = history_features(raw)
        altered=raw.copy(); altered[3:,4:6] += 2
        np.testing.assert_allclose(features[:3],history_features(altered)[0][:3])
        with torch.no_grad():
            expected=model(torch.tensor(features)[None])[0][0].numpy()*1000
        with tempfile.TemporaryDirectory() as folder:
            checkpoint=Path(folder)/'model.pt'
            torch.save(dict(architecture=dict(hidden_size=64,regions=36,version=3),model_state=model.state_dict(),region_areas_m2=[4e-6]*36),checkpoint)
            predictor=FrictionPredictor(checkpoint)
            online=np.stack([predictor.step(*c,.4)['traction_xyz_pa'].reshape(36,3) for c in commands])
        np.testing.assert_allclose(online,expected,rtol=1e-5,atol=1e-4)
        self.assertEqual(float(np.abs(online[-1]).max()),0.)
        self.assertTrue(np.all(np.linalg.norm(online[...,:2],axis=-1)<=.4*online[...,2]+1e-4))

    def test_causality_constraints_and_online_equivalence(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)
        model = FrictionGRU().eval()
        commands = np.array([[0,0,0], [.1,0,0], [.1,.003,.001], [.1,.001,0], [-.1,0,0]])
        delta = np.vstack([np.zeros(3), np.diff(commands, axis=0)])
        x = torch.tensor(np.column_stack([commands, delta, np.full(5,.4)]) / INPUT_SCALES, dtype=torch.float32)[None]
        with torch.no_grad():
            y = model(x)[0]
            altered = x.clone(); altered[:,3:,1] += 1
            torch.testing.assert_close(y[:,:3], model(altered)[0][:,:3])
            self.assertTrue(torch.all(y[...,2] >= 0))
            self.assertTrue(torch.all(torch.linalg.vector_norm(y[...,:2],dim=-1) <= .4*y[...,2]+1e-6))
            frictionless=x.clone(); frictionless[...,6]=0
            self.assertEqual(float(model(frictionless)[0][...,:2].abs().max()),0)
        with tempfile.TemporaryDirectory() as folder:
            checkpoint=Path(folder)/'model.pt'
            torch.save(dict(architecture=dict(hidden_size=64, regions=36), model_state=model.state_dict(), region_areas_m2=[4e-6]*36),checkpoint)
            predictor=FrictionPredictor(checkpoint)
            online=np.stack([predictor.step(*c,.4)['traction_xyz_pa'].reshape(36,3) for c in commands])
            np.testing.assert_allclose(online,y[0].numpy()*1000,rtol=1e-5,atol=1e-4)
        loss=model(x)[0].square().mean(); loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_incomplete_batch_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(RuntimeError):
                verify_complete(Path(folder))


if __name__ == '__main__':
    unittest.main()
