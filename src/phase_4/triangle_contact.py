"""Nearest-surface penalty contact against a closed, oriented rigid triangle mesh.

Only nodal contact is represented: no edge-edge collision, continuous collision
detection, friction, adhesion or self-contact. Small incremental normal presses
are the supported experiment. A signed-distance penalty permits finite overlap.
"""
import numpy as np
from scipy.spatial import cKDTree


class RigidTriangleSurface:
    def __init__(self, vertices, triangles):
        self.vertices = np.asarray(vertices, float).copy()
        self.faces = np.asarray(triangles)
        if (self.vertices.ndim != 2 or self.vertices.shape[1] != 3
                or not np.isfinite(self.vertices).all()):
            raise ValueError("Invalid rigid vertices.")
        if (self.faces.ndim != 2 or self.faces.shape[1] != 3
                or not np.issubdtype(self.faces.dtype, np.integer)
                or self.faces.size == 0 or self.faces.min() < 0
                or self.faces.max() >= len(self.vertices)):
            raise ValueError("Invalid rigid triangles.")
        self.faces = self.faces.copy()
        t = self.vertices[self.faces]
        volume6 = np.einsum('ij,ij->', t[:, 0], np.cross(t[:, 1], t[:, 2]))
        if volume6 < 0:
            self.faces = self.faces[:, [0, 2, 1]]
        self.triangles = self.vertices[self.faces]
        t = self.triangles
        cross = np.cross(t[:, 1]-t[:, 0], t[:, 2]-t[:, 0])
        lengths = np.linalg.norm(cross, axis=1)
        if np.any(lengths <= 1e-20) or abs(volume6) <= 1e-24:
            raise ValueError("Degenerate triangles or zero rigid volume.")
        self.normals = cross / lengths[:, None]
        self.vertex_normals = np.zeros_like(self.vertices)
        for j in range(3):
            e1, e2 = t[:, (j+1)%3]-t[:, j], t[:, (j+2)%3]-t[:, j]
            angle = np.arccos(np.clip(np.einsum('ij,ij->i', e1, e2) /
                (np.linalg.norm(e1, axis=1)*np.linalg.norm(e2, axis=1)), -1, 1))
            np.add.at(self.vertex_normals, self.faces[:, j], angle[:, None]*self.normals)
        edges = {}
        for face_id, ids in enumerate(self.faces):
            for j in range(3):
                a, b = int(ids[j]), int(ids[(j+1)%3])
                edges.setdefault(tuple(sorted((a, b))), []).append((face_id, a, b))
        self.edge_normals = {}
        for edge, uses in edges.items():
            if len(uses) != 2 or uses[0][1:] != uses[1][1:][::-1]:
                raise ValueError("Rigid mesh must be closed and consistently oriented (two opposite faces per edge).")
            self.edge_normals[edge] = self.normals[[u[0] for u in uses]].sum(axis=0)
        self.centers = t.mean(axis=1)
        self.tree = cKDTree(self.centers)
        self.max_radius = np.linalg.norm(t-self.centers[:, None], axis=2).max()

    def query(self, points):
        """Signed distance, outward direction and d(point-closest)/d(point).

        Triangle candidates are bounded conservatively using centroid distance
        plus the maximum triangle radius. Angle-weighted pseudonormals classify
        the sign at shared vertices and edge normals classify shared edges.
        """
        points = np.asarray(points, float)
        center_distance, _ = self.tree.query(points)
        candidates = self.tree.query_ball_point(points, center_distance + self.max_radius + 1e-12)
        distances = np.empty(len(points))
        directions = np.empty_like(points)
        hessians = np.empty((len(points), 3, 3))
        identity = np.eye(3)
        for i, (point, ids) in enumerate(zip(points, candidates)):
            ids = np.asarray(ids, int)
            t = self.triangles[ids]
            a, b, c = t[:, 0], t[:, 1], t[:, 2]
            ab, ac, ap = b-a, c-a, point-a
            d00 = np.einsum('ij,ij->i', ab, ab)
            d01 = np.einsum('ij,ij->i', ab, ac)
            d11 = np.einsum('ij,ij->i', ac, ac)
            d20 = np.einsum('ij,ij->i', ap, ab)
            d21 = np.einsum('ij,ij->i', ap, ac)
            denominator = d00*d11-d01*d01
            beta = (d11*d20-d01*d21)/denominator
            gamma = (d00*d21-d01*d20)/denominator
            closest = a + beta[:, None]*ab + gamma[:, None]*ac
            inside = (beta >= 0) & (gamma >= 0) & (beta+gamma <= 1)
            best = np.where(inside, np.sum((point-closest)**2, axis=1), np.inf)
            for j in range(3):
                start, end = t[:, j], t[:, (j+1)%3]
                edge = end-start
                alpha = np.clip(np.einsum('ij,ij->i', point-start, edge) /
                                np.einsum('ij,ij->i', edge, edge), 0, 1)
                q = start+alpha[:, None]*edge
                squared = np.sum((point-q)**2, axis=1)
                change = squared < best
                closest[change], best[change] = q[change], squared[change]
            chosen = int(np.argmin(best))
            face = int(ids[chosen])
            q = closest[chosen]
            delta = point-q
            length = float(np.linalg.norm(delta))
            normal = self.normals[face]
            derivative = np.outer(normal, normal)
            # Identify nearest feature for the distance derivative and inside test.
            tri = self.triangles[face]
            vertex_distances = np.linalg.norm(tri-q, axis=1)
            feature_tolerance = 1e-12
            if vertex_distances.min() <= feature_tolerance:
                vertex = self.faces[face, np.argmin(vertex_distances)]
                normal = self.vertex_normals[vertex]
                derivative = identity.copy()
            else:
                for j in range(3):
                    edge = tri[(j+1)%3]-tri[j]
                    tangent = edge/np.linalg.norm(edge)
                    if np.linalg.norm(np.cross(q-tri[j], tangent)) <= feature_tolerance:
                        key = tuple(sorted((int(self.faces[face, j]), int(self.faces[face, (j+1)%3]))))
                        normal = self.edge_normals[key]
                        derivative = identity-np.outer(tangent, tangent)
                        break
            sign = -1.0 if np.dot(delta, normal) < 0 else 1.0
            distances[i] = sign*length
            directions[i] = sign*delta/length if length > 1e-15 else normal/np.linalg.norm(normal)
            hessians[i] = derivative
        return distances, directions, hessians


def contact_response(surface, points, nodal_stiffness, z_shift=0):
    local = np.asarray(points).copy()
    local[:, 2] -= z_shift
    distance, normals, hessian = surface.query(local)
    penetration = np.maximum(-distance, 0)
    forces = nodal_stiffness[:, None]*penetration[:, None]*normals
    jacobian = -nodal_stiffness[:, None, None]*(distance < 0)[:, None, None]*hessian
    return forces, jacobian, distance, normals
