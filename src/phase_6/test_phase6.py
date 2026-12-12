"""Geometry and contact-law unit checks. No SOFA equilibrium runs."""
from pathlib import Path
import sys
import unittest
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from phase_6.build_geometry import create_geometry,FAMILIES
from phase_6.surface_friction import SurfaceFriction
from phase_6.run_geometry_sliding import protocol
from phase_4.triangle_contact import RigidTriangleSurface
from phase_5.friction_contact import TangentialFriction
from phase_5.regional_targets import build_transfer


class Phase6Checks(unittest.TestCase):
    def test_flat_matches_phase5(self):
        old=TangentialFriction(2,[100.,200.],.4);new=SurfaceFriction(2,[100.,200.],.4)
        normals=np.tile([0.,0.,1.],(2,1));fn=np.array([.1,.2])
        for dx in (0.,.0001,.002,-.0002,-.003,0.):
            inc=np.tile([dx,dx/2],(2,1))
            r=old.trial(fn,inc);s=new.trial(fn,normals,np.column_stack([inc,np.zeros(2)]))
            np.testing.assert_allclose(s['force_xyz_n'][:,:2],r['force_xy_n'],atol=1e-12)
            np.testing.assert_allclose(s['dissipation_j'],r['dissipated_energy_j'],atol=1e-12)
            old.commit(r);new.commit(s)

    def test_transport_and_trial_jacobian(self):
        f=SurfaceFriction(1,100.,.5);n=np.array([[0.,0.,1.]])
        f.commit(f.trial([1.],n,np.zeros((1,3))))
        f.commit(f.trial([1.],n,np.array([[.001,0,0]])))
        tilted=np.array([[.5,0,np.sqrt(.75)]])
        before=f.elastic.copy();r=f.trial([1.],tilted,np.zeros((1,3)))
        np.testing.assert_allclose(f.elastic,before)
        np.testing.assert_allclose(np.linalg.norm(r['elastic_m']),np.linalg.norm(before),rtol=1e-10)
        np.testing.assert_allclose(np.sum(r['force_xyz_n']*tilted),0.,atol=1e-12)
        for dx in (.0001,.02):
            inc=np.array([[dx,.002,0.]])
            r=f.trial([1.],tilted,inc)
            for j in range(3):
                step=np.zeros((1,3));step[0,j]=1e-8
                fd=(f.trial([1.],tilted,inc+step)['force_xyz_n']-f.trial([1.],tilted,inc-step)['force_xyz_n'])/(2e-8)
                np.testing.assert_allclose(fd[0],r['blocks'][0,:,j],atol=1e-5,rtol=1e-5)
        released=f.trial([0.],tilted,np.zeros((1,3)));f.commit(released)
        np.testing.assert_allclose(f.elastic,0.)

    def test_geometry_and_conservative_transfer(self):
        for setup in ('shaped_rigid','shaped_soft'):
            for family in FAMILIES:
                with self.subTest(setup=setup,family=family):
                    g=create_geometry(family,setup,points=7,layers=3,angle_deg=25.)
                    rest=g['reference_positions_m'];t=g['tetrahedra']
                    self.assertTrue(np.all(np.linalg.det((rest[t[:,1:]]-rest[t[:,:1]]).transpose(0,2,1))>0))
                    np.testing.assert_allclose(rest[g['fixed_ids'],2],.008)
                    rigid=RigidTriangleSurface(g['rigid_vertices_m'],g['rigid_triangles'])
                    gap,_,_=rigid.query(rest[g['surface_ids']])
                    self.assertGreaterEqual(gap.min(),-1e-12)
                    self.assertLess(np.abs(gap).min(),1e-10)
                    w,_=build_transfer(g,np.linspace(-.006,.006,7),np.linspace(-.006,.006,7))
                    transfer=w/g['reference_patch_areas_m2'][None]
                    force=np.random.default_rng(3).normal(size=(len(g['surface_ids']),3))
                    np.testing.assert_allclose((transfer@force).sum(axis=0),force.sum(axis=0),atol=1e-12)

    def test_protocol_bounds(self):
        for smoke in (False,True):
            commands,stages=protocol(smoke=smoke)
            self.assertLessEqual(np.abs(np.diff(commands[:,0])).max(),.003+1e-12)
            self.assertLessEqual(np.linalg.norm(np.diff(commands[:,1:],axis=0),axis=1).max(),.006+1e-12)
            self.assertTrue(commands[-1,0]<0)
            self.assertEqual(len(commands),len(stages))


if __name__=='__main__':unittest.main()
