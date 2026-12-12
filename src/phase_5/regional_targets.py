"""Conservative 6x6 traction targets on the undeformed reference surface."""
from pathlib import Path
import os
import numpy as np

def surface_triangles(xy):
    """Reconstruct the same structured bottom-surface triangulation."""

    xs = np.unique(xy[:, 0])
    ys = np.unique(xy[:, 1])

    if len(xs) * len(ys) != len(xy):
        raise ValueError("Expected a complete rectangular surface grid.")

    grid = np.full((len(xs), len(ys)), -1, dtype=int)

    for node, (x, y) in enumerate(xy):
        i = np.searchsorted(xs, x)
        j = np.searchsorted(ys, y)

        if grid[i, j] != -1:
            raise ValueError("Duplicated surface coordinates.")

        grid[i, j] = node

    triangles = []

    for i in range(len(xs) - 1):
        for j in range(len(ys) - 1):
            a = grid[i, j]
            b = grid[i + 1, j]
            c = grid[i + 1, j + 1]
            d = grid[i, j + 1]

            triangles.extend([(a, c, b), (a, d, c)])

    return np.asarray(triangles, dtype=int)


def triangle_area(points):
    a, b, c = points
    return 0.5 * abs(
        (b[0] - a[0]) * (c[1] - a[1])
        - (b[1] - a[1]) * (c[0] - a[0])
    )


def clip_polygon(polygon, axis, bound, keep_greater):
    """Clip a polygon against one rectangle boundary.

    Each vertex contains:
        x, y, and three interpolated triangle basis weights.
    """

    if len(polygon) == 0:
        return polygon

    def inside(vertex):
        if keep_greater:
            return vertex[axis] >= bound
        return vertex[axis] <= bound

    result = []
    previous = polygon[-1]
    previous_inside = inside(previous)

    for current in polygon:
        current_inside = inside(current)

        if current_inside != previous_inside:
            fraction = (
                (bound - previous[axis])
                / (current[axis] - previous[axis])
            )

            result.append(
                previous + fraction * (current - previous)
            )

        if current_inside:
            result.append(current)

        previous = current
        previous_inside = current_inside

    return np.asarray(result)


def build_transfer(run, x_edges, y_edges):
    """Build region-by-node integration weights, measured in m²."""

    xy = run["reference_positions_m"][run["surface_ids"], :2]
    triangles = surface_triangles(xy)

    nx = len(x_edges) - 1
    ny = len(y_edges) - 1

    weights = np.zeros((ny * nx, len(xy)))
    reconstructed_nodal_areas = np.zeros(len(xy))

    for nodes in triangles:
        points = xy[nodes]
        area = triangle_area(points)

        reconstructed_nodal_areas[nodes] += area / 3

        # Basis weights identify contributions of the three nodes.
        original_polygon = np.column_stack([points, np.eye(3)])

        for iy in range(ny):
            y0, y1 = y_edges[iy:iy + 2]

            if points[:, 1].max() < y0 or points[:, 1].min() > y1:
                continue

            for ix in range(nx):
                x0, x1 = x_edges[ix:ix + 2]

                if points[:, 0].max() < x0 or points[:, 0].min() > x1:
                    continue

                polygon = original_polygon.copy()

                for axis, bound, keep_greater in (
                    (0, x0, True),
                    (0, x1, False),
                    (1, y0, True),
                    (1, y1, False),
                ):
                    polygon = clip_polygon(
                        polygon, axis, bound, keep_greater
                    )

                    if len(polygon) < 3:
                        break

                if len(polygon) < 3:
                    continue

                # Integrate linear basis functions over the clipped
                # polygon by splitting it into a triangle fan.
                integral = np.zeros(3)

                for k in range(1, len(polygon) - 1):
                    triangle = polygon[[0, k, k + 1]]
                    piece_area = triangle_area(triangle[:, :2])

                    integral += (
                        piece_area * triangle[:, 2:].mean(axis=0)
                    )

                region = iy * nx + ix
                weights[region, nodes] += integral

    stored_areas = run["reference_patch_areas_m2"]

    np.testing.assert_allclose(
        reconstructed_nodal_areas,
        stored_areas,
        rtol=1e-8,
        atol=1e-14,
        err_msg="Reconstructed surface areas differ from saved areas.",
    )

    np.testing.assert_allclose(
        weights.sum(axis=0),
        stored_areas,
        rtol=1e-8,
        atol=1e-14,
        err_msg="Transfer does not preserve nodal force integrals.",
    )

    region_areas = (
        np.diff(y_edges)[:, None] * np.diff(x_edges)[None, :]
    ).ravel()

    np.testing.assert_allclose(
        weights.sum(axis=1),
        region_areas,
        rtol=1e-8,
        atol=1e-14,
        err_msg="Output regions are not completely covered.",
    )

    return weights, region_areas



def save_regional_targets(raw_path, output_path, bins=6):
    with np.load(raw_path, allow_pickle=False) as f:
        run={k:f[k] for k in f.files}
    xy=run['reference_positions_m'][run['surface_ids'],:2]
    x_edges=np.linspace(xy[:,0].min(),xy[:,0].max(),bins+1)
    y_edges=np.linspace(xy[:,1].min(),xy[:,1].max(),bins+1)
    weights,areas=build_transfer(run,x_edges,y_edges)
    nodal_traction=run['patch_force_xyz_n']/run['reference_patch_areas_m2'][None,:,None]
    regional_force=np.einsum('rn,tnc->trc',weights,nodal_traction)
    total=run['patch_force_xyz_n'].sum(axis=1)
    np.testing.assert_allclose(regional_force.sum(axis=1),total,atol=1e-11,rtol=1e-8)
    traction=regional_force/areas[None,:,None]
    if np.any(np.linalg.norm(traction[:,:,:2],axis=2)>float(run['mu'])*traction[:,:,2]+1e-5):
        raise ValueError('Regional transfer violated the Coulomb bound')
    # Commands are inputs; forces and friction state are labels, not future inputs.
    command=np.column_stack([run['depth_mm'],run['x_offset_mm'],run['y_offset_mm']])
    delta=np.vstack([np.zeros((1,3)),np.diff(command,axis=0)])
    temporary=Path(output_path).with_suffix('.pending.npz')
    np.savez_compressed(temporary, schema_version='phase5_regions_v2',
        time_s=run['time_s'],stage=run['stage'],mu=run['mu'],command_mm=command,
        command_increment_mm=delta,region_areas_m2=areas,
        x_edges_m=x_edges,y_edges_m=y_edges,traction_xyz_pa=traction,
        regional_force_xyz_n=regional_force,total_force_xyz_n=total,
        definition='Force per undeformed reference area, not deformed-area pressure')
    os.replace(temporary,output_path)
    return float(np.max(np.abs(regional_force.sum(axis=1)-total)))
