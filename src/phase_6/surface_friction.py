"""Three-dimensional Coulomb history with tangent-plane transport.

Trial evaluations never change committed state. Intended for translating rigid
surfaces; arbitrary rigid spin and material anisotropy are outside this pilot.
"""
import numpy as np


class SurfaceFriction:
    def __init__(self, count, stiffness_n_m, mu):
        self.stiffness=np.broadcast_to(np.asarray(stiffness_n_m,float),(count,)).copy()
        if count<1 or not np.isfinite(self.stiffness).all() or np.any(self.stiffness<=0) or not np.isfinite(mu) or mu<0:
            raise ValueError('Invalid friction parameters')
        self.mu=float(mu)
        self.elastic=np.zeros((count,3))
        self.normals=np.tile([0.,0.,1.],(count,1))
        self.contacting=np.zeros(count,bool)

    def trial(self, normal_force, normals, relative_increment):
        fn=np.asarray(normal_force,float); n=np.asarray(normals,float); inc=np.asarray(relative_increment,float)
        if fn.shape!=self.stiffness.shape or n.shape!=self.elastic.shape or inc.shape!=n.shape:
            raise ValueError('Friction array shape mismatch')
        if not all(np.isfinite(v).all() for v in (fn,n,inc)) or np.any(fn<0):
            raise ValueError('Invalid friction state')
        np.testing.assert_allclose(np.linalg.norm(n,axis=1),1.,atol=1e-8)
        contact=fn>0; continuing=contact & self.contacting
        projection=np.eye(3)[None]-n[:,:,None]*n[:,None,:]
        # Minimal rotation transports elastic displacement without changing its norm.
        cross=np.cross(self.normals,n); cosine=np.sum(self.normals*n,axis=1)
        if np.any(continuing & (cosine<-.99)):
            raise ValueError('Abrupt normal reversal is outside the pilot scope')
        transported=self.elastic+np.cross(cross,self.elastic)+np.cross(cross,np.cross(cross,self.elastic))/np.maximum(1+cosine,1e-10)[:,None]
        trial=np.einsum('nij,nj->ni',projection,transported+inc)
        trial[~continuing]=0
        magnitude=np.linalg.norm(trial,axis=1)
        limit=self.mu*fn
        slip=continuing & (self.stiffness*magnitude>limit)
        force=-self.stiffness[:,None]*trial
        force[slip]*=(limit[slip]/(self.stiffness[slip]*magnitude[slip]))[:,None]
        elastic=-force/self.stiffness[:,None]
        slip_increment=trial-elastic
        dissipation=-np.sum(force*slip_increment,axis=1)
        blocks=np.zeros_like(projection)
        stick=continuing & ~slip
        blocks[stick]=-self.stiffness[stick,None,None]*projection[stick]
        unit=trial[slip]/magnitude[slip,None]
        blocks[slip]=-(limit[slip]/magnitude[slip])[:,None,None]*(projection[slip]-unit[:,:,None]*unit[:,None,:])
        return dict(force_xyz_n=force,elastic_m=elastic,slip_increment_m=slip_increment,
                    dissipation_j=dissipation,slipping=slip,contacting=contact,normals=n.copy(),blocks=blocks)

    def commit(self,result):
        self.elastic[:]=result['elastic_m']
        self.normals[:]=result['normals']
        self.contacting[:]=result['contacting']
