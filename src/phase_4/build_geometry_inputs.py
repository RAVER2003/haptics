"""Sample a rigid mesh onto the fixed pad's reference grid (all API lengths in m).

The rigid object approaches from below along +z. Its upper vertical envelope is
sampled at each reference (x, y). This is a height-field input representation,
not collision response or a deformed contact map. Side wrapping, undercuts and
arbitrary hand geometry are outside this first representation.
"""

from pathlib import Path
import argparse
import json
import time

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def transform_vertices(vertices_m, transform=None):
    vertices = np.asarray(vertices_m, dtype=float)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
        raise ValueError("vertices_m must be a finite (N, 3) array.")
    if transform is None:
        return vertices.copy()
    matrix = np.asarray(transform, dtype=float)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError("Pose must be a finite 4x4 rigid transform.")
    rotation = matrix[:3, :3]
    if (
        not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-10, rtol=0)
        or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-8, rtol=0)
        or not np.isclose(np.linalg.det(rotation), 1, atol=1e-8, rtol=0)
    ):
        raise ValueError("Pose must contain a proper rotation and translation in metres.")
    return vertices @ rotation.T + matrix[:3, 3]


def sample_geometry(vertices_m, triangles, pad_xy_m, pad_surface_z_m,
                    backing_z_m, transform=None):
    """Return geometry arrays with explicit coverage, without any mechanics solve.

    gap = undeformed pad z - upper rigid-object z.
    Positive: separated in the undeformed geometry. Negative: requested overlap.
    Neither sign determines the final contact set after deformation.
    Invalid object heights and gaps are NaN; network channels use zero fill AND
    an explicit mask. Never infer contact from the filled values alone.
    """
    vertices = transform_vertices(vertices_m, transform)
    faces = np.asarray(triangles)
    if (
        faces.ndim != 2 or faces.shape[1] != 3 or len(faces) == 0
        or not np.issubdtype(faces.dtype, np.integer)
        or np.any(faces < 0) or np.any(faces >= len(vertices))
    ):
        raise ValueError("triangles must be valid integer vertex indices of shape (M, 3).")
    xy = np.asarray(pad_xy_m, dtype=float)
    if xy.ndim != 3 or xy.shape[2] != 2 or not np.isfinite(xy).all():
        raise ValueError("pad_xy_m must be a finite (rows, columns, 2) array.")
    shape = xy.shape[:2]
    pad_z = np.broadcast_to(np.asarray(pad_surface_z_m, float), shape).copy()
    backing = np.broadcast_to(np.asarray(backing_z_m, float), shape)
    thickness = backing - pad_z
    if not np.isfinite(pad_z).all() or not np.isfinite(thickness).all() or np.any(thickness <= 0):
        raise ValueError("Pad geometry must be finite with strictly positive thickness.")

    query = xy.reshape(-1, 2)
    height = np.full(len(query), -np.inf)
    normals = np.full((len(query), 3), np.nan)
    # Keep the first face at shared edges when heights differ only by roundoff.
    # Otherwise pure translation can switch faces and change a sampled normal.
    height_tolerance = 64 * np.finfo(float).eps * max(float(np.ptp(vertices, axis=0).max()), 1e-12)
    for ids in faces:
        a, b, c = vertices[ids]
        ab, ac = b - a, c - a
        denominator = ab[0] * ac[1] - ab[1] * ac[0]
        scale = np.linalg.norm(ab[:2]) * np.linalg.norm(ac[:2])
        if scale == 0 or abs(denominator) <= 32 * np.finfo(float).eps * scale:
            continue  # A vertical triangle has no finite projected footprint.
        delta = query - a[:2]
        beta = (delta[:, 0] * ac[1] - delta[:, 1] * ac[0]) / denominator
        gamma = (ab[0] * delta[:, 1] - ab[1] * delta[:, 0]) / denominator
        inside = (beta >= -1e-10) & (gamma >= -1e-10) & (beta + gamma <= 1 + 1e-10)
        z = a[2] + beta * ab[2] + gamma * ac[2]
        update = inside & (z > height + height_tolerance)
        if np.any(update):
            height[update] = z[update]
            normal = np.cross(ab, ac)
            normal /= np.linalg.norm(normal)
            if normal[2] < 0:
                normal = -normal
            normals[update] = normal

    covered = np.isfinite(height).reshape(shape)
    object_z = np.where(covered, height.reshape(shape), np.nan)
    gap = pad_z - object_z
    names = ["soft_surface_z_m", "rigid_surface_z_m", "initial_gap_m",
             "soft_thickness_m", "rigid_coverage_mask"]
    channels = np.stack([
        pad_z, np.where(covered, object_z, 0), np.where(covered, gap, 0),
        thickness, covered.astype(float),
    ]).astype(np.float32)
    return {
        "pad_xy_m": xy,
        "soft_surface_z_m": pad_z,
        "rigid_surface_z_m": object_z,
        "initial_gap_m": gap,
        "soft_thickness_m": thickness,
        "rigid_coverage_mask": covered,
        "rigid_normal_xyz": normals.reshape(*shape, 3),
        "channels": channels,
        "channel_names": np.asarray(names),
    }


def advance_rigid_z(geometry, distance_m):
    """Cheap cached update for +z translation only, with the pad unchanged.

    Re-sample the mesh for rotation, sideways motion, or a changed rigid shape.
    The input dictionary is not modified. Unchanged arrays are shared read-only
    by convention; the returned height, gap and channel arrays are new arrays.
    """
    if not np.isfinite(distance_m):
        raise ValueError("Translation must be finite.")
    updated = dict(geometry)
    updated["rigid_surface_z_m"] = geometry["rigid_surface_z_m"] + distance_m
    updated["initial_gap_m"] = geometry["initial_gap_m"] - distance_m
    updated["channels"] = geometry["channels"].copy()
    mask = geometry["rigid_coverage_mask"]
    updated["channels"][1] = np.where(mask, updated["rigid_surface_z_m"], 0)
    updated["channels"][2] = np.where(mask, updated["initial_gap_m"], 0)
    return updated


def load_mesh(path, units):
    """Read triangulated OBJ, or NPZ with vertices and triangles; no new dependencies."""
    path = Path(path)
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as data:
            vertices, triangles = data["vertices"].copy(), data["triangles"].copy()
    elif path.suffix.lower() == ".obj":
        vertices, triangles = [], []
        for line in path.read_text(encoding="utf-8").splitlines():
            words = line.split("#", 1)[0].split()
            if not words:
                continue
            if words[0] == "v":
                vertices.append([float(v) for v in words[1:4]])
            elif words[0] == "f":
                if len(words) != 4:
                    raise ValueError("Export the OBJ with triangulated faces.")
                face = []
                for item in words[1:]:
                    index = int(item.split("/")[0])
                    if index == 0:
                        raise ValueError("OBJ indices cannot be zero.")
                    face.append(index - 1 if index > 0 else len(vertices) + index)
                triangles.append(face)
        vertices, triangles = np.asarray(vertices, float), np.asarray(triangles, int)
    else:
        raise ValueError("Supported mesh formats: triangulated .obj or .npz.")
    return np.asarray(vertices, float) * (0.001 if units == "mm" else 1), triangles


def demo_mesh():
    """Two raised bumps on a closed rigid tile, in metres."""
    n = 41
    x, y = np.meshgrid(np.linspace(-0.005, 0.005, n),
                       np.linspace(-0.005, 0.005, n), indexing="ij")
    z = 0.0006 * (
        np.exp(-((x - 0.002)**2 + y**2) / (2 * 0.0012**2))
        + np.exp(-((x + 0.002)**2 + y**2) / (2 * 0.0012**2))
    )
    z -= z.max()
    top = np.column_stack([x.ravel(), y.ravel(), z.ravel()])
    bottom = top.copy()
    bottom[:, 2] = z.min() - 0.001
    vertices = np.vstack([top, bottom])
    triangles = []
    offset = n * n
    for i in range(n - 1):
        for j in range(n - 1):
            a, b, c, d = i*n+j, (i+1)*n+j, (i+1)*n+j+1, i*n+j+1
            triangles.extend([[a, b, c], [a, c, d],
                              [a+offset, c+offset, b+offset], [a+offset, d+offset, c+offset]])
    border = ([i*n for i in range(n)] + [(n-1)*n+j for j in range(1, n)]
              + [i*n+n-1 for i in range(n-2, -1, -1)] + [j for j in range(n-2, 0, -1)])
    for a, b in zip(border, border[1:] + border[:1]):
        triangles.extend([[a, a+offset, b+offset], [a, b+offset, b]])
    return vertices, np.asarray(triangles, dtype=int)


def plot_geometry_3d(geometry):
    """Full 3D scene and a magnified sampled cross-section, without deformation."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    xy = geometry["pad_xy_m"] * 1000
    x, y = xy[..., 0], xy[..., 1]
    pad_z = geometry["soft_surface_z_m"] * 1000
    backing = pad_z + geometry["soft_thickness_m"] * 1000
    vertices = geometry["rigid_vertices_m"] * 1000
    triangles = geometry["rigid_triangles"]
    figure = plt.figure(figsize=(13, 6), constrained_layout=True)
    scene = figure.add_subplot(121, projection="3d")
    section = figure.add_subplot(122)

    mesh = Poly3DCollection(vertices[triangles], facecolor="#d89430",
                            edgecolor="#75430f", linewidth=0.08, alpha=0.9)
    scene.add_collection3d(mesh)
    scene.plot_surface(x, y, pad_z, color="#469bd1", alpha=0.15)
    scene.plot_wireframe(x, y, pad_z, color="#3079a7", linewidth=0.35,
                         rstride=max(1, len(x)//6), cstride=max(1, x.shape[1]//6))
    scene.plot_surface(x, y, backing, color="#555b67", alpha=0.22)
    for i, j in [(0, 0), (0, -1), (-1, 0), (-1, -1)]:
        scene.plot([x[i, j]]*2, [y[i, j]]*2, [pad_z[i, j], backing[i, j]],
                   color="#3079a7", alpha=0.6)
    xlo, xhi = min(x.min(), vertices[:, 0].min()), max(x.max(), vertices[:, 0].max())
    ylo, yhi = min(y.min(), vertices[:, 1].min()), max(y.max(), vertices[:, 1].max())
    zlo, zhi = min(pad_z.min(), vertices[:, 2].min()), max(backing.max(), vertices[:, 2].max())
    scene.set(xlim=(xlo, xhi), ylim=(ylo, yhi), zlim=(zlo-0.3, zhi+0.5),
              xlabel="x (mm)", ylabel="y (mm)", zlabel="z (mm)",
              title="Full geometry - rotate with the mouse")
    scene.set_box_aspect((xhi-xlo, yhi-ylo, zhi-zlo+0.8))
    scene.view_init(elev=18, azim=-65)
    scene.legend(handles=[
        Patch(facecolor="#d89430", label="Rigid pressing object"),
        Patch(facecolor="#469bd1", alpha=0.4, label="Original soft-pad surface"),
        Patch(facecolor="#555b67", alpha=0.4, label="Fixed backing"),
    ], loc="upper left", fontsize=8)

    column = int(np.argmin(np.abs(y[0])))
    sx = x[:, column]
    sz = pad_z[:, column]
    rz = geometry["rigid_surface_z_m"][:, column] * 1000
    covered = geometry["rigid_coverage_mask"][:, column]
    covered_heights = rz[covered]
    if len(covered_heights):
        low = min(float(covered_heights.min()), float(sz.min())) - 0.25
        high = max(float(covered_heights.max()), float(sz.max())) + 0.25
        section.fill_between(sx, sz, high, color="#469bd1", alpha=0.12)
        section.fill_between(sx, low, rz, where=covered, color="#d89430", alpha=0.2)
        section.fill_between(sx, sz, rz, where=covered & (rz > sz), interpolate=True,
                             color="#db4f4f", alpha=0.6,
                             label="Requested overlap (negative gap)")
        section.fill_between(sx, rz, sz, where=covered & (rz <= sz), interpolate=True,
                             color="#60b59a", alpha=0.25,
                             label="Separation (positive gap)")
        section.plot(sx, rz, "o-", color="#a56611", markersize=3, label="Sampled rigid surface")
        section.plot(sx, sz, color="#2274aa", linewidth=2, label="Original soft surface")
        section.set_ylim(low, high)
        section.annotate("Object advances in +z", xy=(0.91, 0.75), xytext=(0.91, 0.3),
                         xycoords="axes fraction", textcoords="axes fraction", ha="center",
                         rotation=90, arrowprops={"arrowstyle": "->", "color": "#a56611"})
    else:
        section.text(0.5, 0.5, "No object coverage in this section", transform=section.transAxes,
                     ha="center")
        section.plot(sx, sz, color="#2274aa", label="Original soft surface")
    section.set(title=f"Contact-region zoom at y = {y[0, column]:.3f} mm\n"
                      "Backing is above this zoom; vertical axis is magnified",
                xlabel="x (mm)", ylabel="z (mm)")
    section.grid(alpha=0.2)
    section.legend(loc="lower left", fontsize=8)
    metadata = json.loads(str(geometry.get("metadata_json", "{}")))
    setup = {
        "flat_soft_pad_shaped_rigid_object": "Shaped rigid object / flat soft pad",
        "shaped_soft_pad_flat_rigid_object": "Flat rigid plate / shaped soft pad",
    }.get(metadata.get("setup"), "Geometry preview")
    figure.suptitle(f"{setup}\nBefore deformation: overlap is an input, not a solved contact state")
    return figure


def flat_rigid_box(bounds, top=0.0, height=0.001):
    """Closed rectangular pressing plate with outward triangle orientation."""
    xmin, xmax, ymin, ymax = bounds
    bottom = top-height
    vertices = np.array([
        [xmin, ymin, bottom], [xmax, ymin, bottom],
        [xmax, ymax, bottom], [xmin, ymax, bottom],
        [xmin, ymin, top], [xmax, ymin, top],
        [xmax, ymax, top], [xmin, ymax, top],
    ])
    faces = np.array([
        [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
        [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
    ], dtype=int)
    return vertices, faces


def prepare_setup(xy, bottom, thickness, rigid_vertices, rigid_faces, setup):
    """Mirror sampled gap geometry onto the soft pad for the paired experiment.

    Matches initial vertical gaps on the rectangular tool footprint and keeps
    backing coordinates fixed. The soft-pad volume and local thickness change;
    that is a physical difference between these two setups, not controlled away.
    Outside the finite tool footprint the soft profile continues at the largest
    sampled gap. Arbitrary nonrectangular footprints are not supported here.
    """
    backing = bottom+thickness
    initial = sample_geometry(rigid_vertices, rigid_faces, xy, bottom, backing)
    if setup == "shaped-rigid":
        return bottom, thickness, rigid_vertices, rigid_faces, initial
    if setup != "shaped-soft":
        raise ValueError("Unknown setup.")
    xmin, ymin = rigid_vertices[:, :2].min(axis=0)
    xmax, ymax = rigid_vertices[:, :2].max(axis=0)
    rectangle = ((xy[..., 0] >= xmin-1e-12) & (xy[..., 0] <= xmax+1e-12)
                 & (xy[..., 1] >= ymin-1e-12) & (xy[..., 1] <= ymax+1e-12))
    mask = initial["rigid_coverage_mask"]
    if not mask.any() or not np.array_equal(mask, rectangle):
        raise ValueError("Paired shaped-soft setup currently requires a rectangular covered footprint.")
    gap = initial["initial_gap_m"]
    if np.nanmin(gap) < -1e-10:
        raise ValueError("Expected geometry aligned to sampled first contact.")
    soft_bottom = np.where(mask, gap, np.nanmax(gap))
    soft_thickness = backing-soft_bottom
    if np.any(soft_thickness <= 0):
        raise ValueError("Mirrored soft surface reaches the fixed backing.")
    plate_vertices, plate_faces = flat_rigid_box((xmin, xmax, ymin, ymax))
    paired = sample_geometry(plate_vertices, plate_faces, xy, soft_bottom, backing)
    if not np.array_equal(paired["rigid_coverage_mask"], mask):
        raise ValueError("Paired rigid footprints differ.")
    if not np.allclose(paired["initial_gap_m"][mask], gap[mask], atol=1e-12, rtol=0):
        raise ValueError("Paired initial gaps differ.")
    return soft_bottom, soft_thickness, plate_vertices, plate_faces, paired


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup", choices=["shaped-rigid", "shaped-soft"], default="shaped-rigid")
    parser.add_argument("--mesh", type=Path, help="OBJ or NPZ; default is a generated two-bump tile")
    parser.add_argument("--mesh-units", choices=["m", "mm"], default="mm")
    parser.add_argument("--pose", type=Path, help="JSON 4x4 rigid transform, translation in metres")
    parser.add_argument("--depth-mm", type=float, default=0.25,
                        help="Advance in +z after sampled first-contact alignment")
    parser.add_argument("--points", type=int, default=19)
    parser.add_argument("--width-mm", type=float, default=12)
    parser.add_argument("--thickness-mm", type=float, default=8)
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--show-3d", action="store_true", help="Open a rotatable 3D scene and gap cross-section")
    parser.add_argument("--output", type=Path, help="Default filename depends on --setup")
    args = parser.parse_args()
    if args.output is None:
        name = "geometry_inputs.npz" if args.setup == "shaped-rigid" else "soft_geometry_inputs.npz"
        args.output = PROJECT_ROOT / "data" / "geometry_dataset" / name
    if args.points < 2 or not np.isfinite([args.width_mm, args.thickness_mm, args.depth_mm]).all():
        parser.error("Use at least two points and finite dimensions/depth.")
    if min(args.width_mm, args.thickness_mm) <= 0:
        parser.error("Width and thickness must be positive.")
    vertices, triangles = load_mesh(args.mesh, args.mesh_units) if args.mesh else demo_mesh()
    pose = np.eye(4) if args.pose is None else np.asarray(json.loads(args.pose.read_text()), float)
    vertices = transform_vertices(vertices, pose)
    axis = np.linspace(-args.width_mm/2000, args.width_mm/2000, args.points)
    x, y = np.meshgrid(axis, axis, indexing="ij")
    xy = np.stack([x, y], axis=-1)
    start = time.perf_counter()
    initial = sample_geometry(vertices, triangles, xy, 0, args.thickness_mm/1000)
    sampling_ms = (time.perf_counter() - start) * 1000
    if not initial["rigid_coverage_mask"].any():
        raise ValueError("The mesh does not cover any pad sample. Check units, pose and location.")
    # First contact is approximate at this sampling resolution, not exact continuous contact.
    alignment = float(np.nanmin(initial["initial_gap_m"]))
    vertices[:, 2] += alignment
    soft_z = np.zeros(x.shape)
    soft_thickness = np.full(x.shape, args.thickness_mm/1000)
    if args.setup == "shaped-soft":
        soft_z, soft_thickness, vertices, triangles, initial = prepare_setup(
            xy, soft_z, soft_thickness, vertices, triangles, args.setup)
    else:
        initial = advance_rigid_z(initial, alignment)
    shift = args.depth_mm / 1000
    vertices[:, 2] += shift
    start = time.perf_counter()
    result = advance_rigid_z(initial, shift)
    update_ms = (time.perf_counter() - start) * 1000
    if args.setup == "shaped-rigid":
        effective_pose = pose.copy()
        effective_pose[2, 3] += alignment + shift
    else:
        # The paired rigid plate is generated in pad coordinates, not obtained
        # by applying the source object's pose to a plate mesh.
        effective_pose = np.eye(4)
        effective_pose[2, 3] = shift
    result.update({
        "rigid_vertices_m": vertices, "rigid_triangles": triangles,
        "effective_pose": effective_pose,
        "metadata_json": np.asarray(json.dumps({
            "schema": "contact_geometry_v1",
            "setup": "flat_soft_pad_shaped_rigid_object" if args.setup == "shaped-rigid" else "shaped_soft_pad_flat_rigid_object",
            "length_units": "m", "depth_mm": args.depth_mm,
            "sampled_alignment_shift_m": alignment,
            "meaning": "Undeformed geometry inputs only; no SOFA solve or pressure prediction",
        })),
    })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **result)

    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
    fields = [result["rigid_surface_z_m"] * 1000,
              result["initial_gap_m"] * 1000, result["rigid_coverage_mask"].astype(float)]
    titles = ["Rigid surface height (mm)", "Undeformed gap (mm)", "Rigid footprint coverage"]
    for ax, field, title in zip(axes, fields, titles):
        artist = ax.pcolormesh(x*1000, y*1000, field, shading="nearest",
                              cmap="coolwarm" if "gap" in title else "viridis")
        ax.set(title=title, xlabel="Pad x (mm)", ylabel="Pad y (mm)", aspect="equal")
        figure.colorbar(artist, ax=ax)
    figure.suptitle(f"{args.setup}: geometry inputs only; negative gap requests compression")
    figure.savefig(args.output.with_suffix(".png"), dpi=150)
    geometry_figure = plot_geometry_3d(result)
    geometry_image = args.output.with_name(args.output.stem + "_3d.png")
    geometry_figure.savefig(geometry_image, dpi=150)
    print("Saved:", args.output)
    print("Saved 3D preview:", geometry_image)
    print("Channel order:", result["channel_names"].tolist())
    print("Channel shape:", result["channels"].shape)
    print("Covered samples:", np.count_nonzero(result["rigid_coverage_mask"]), "/", x.size)
    print(f"Initial mesh sampling: {sampling_ms:.2f} ms")
    print(f"Cached normal-translation update: {update_ms:.3f} ms (not model inference)")
    print("No contact pressures have been computed.")
    if not args.show:
        plt.close(figure)
    if not args.show_3d:
        plt.close(geometry_figure)
    if args.show or args.show_3d:
        plt.show()


if __name__ == "__main__":
    main()
