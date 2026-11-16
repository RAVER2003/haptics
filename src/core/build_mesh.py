import numpy as np
import matplotlib.pyplot as plt
from itertools import permutations
from itertools import combinations

from pathlib import Path
import json
import os

#PART - 1 setting up points in the 3d space
##############################################

project_root = Path(__file__).resolve().parents[2]
default_config = project_root / "config.json"

config_path = Path(
    os.environ.get("PAD_CONFIG_FILE", str(default_config))
)

with config_path.open(encoding="utf-8") as file:
    config = json.load(file)

width = config["width_mm"] / 1000
backing_height = config["backing_height_mm"] / 1000
# Support either the original circular radius or two oval radii.
has_u = "curvature_radius_u_mm" in config
has_v = "curvature_radius_v_mm" in config

if has_u != has_v:
    raise ValueError("Provide both oval curvature radii.")

if has_u:
    radius_u = config["curvature_radius_u_mm"] / 1000
    radius_v = config["curvature_radius_v_mm"] / 1000
else:
    radius_u = config["curvature_radius_mm"] / 1000
    radius_v = radius_u

rotation_deg = float(config.get("rotation_deg", 0.0))

if (
    not np.isfinite([radius_u, radius_v, rotation_deg]).all()
    or radius_u <= 0
    or radius_v <= 0
):
    raise ValueError("Curvature radii must be positive and finite.")

angle = np.deg2rad(rotation_deg)
cos_angle = np.cos(angle)
sin_angle = np.sin(angle)

points_per_side = config["points_per_side"]
layers = config["layers"]


# Horizontal coordinates across the pad.
x_coordinates = np.linspace(-width / 2, width / 2, points_per_side)
y_coordinates = np.linspace(-width / 2, width / 2, points_per_side)

# Fractions from the curved underside to the flat backing.
layer_fractions = np.linspace(0.0, 1.0, layers)

vertices = []
surface_ids = []
fixed_ids = []


for x in x_coordinates:
    for y in y_coordinates:

        # Height of the rounded underside at this x, y.
        # Measure position along the pad's rotated curvature directions.
        u = x * cos_angle + y * sin_angle
        v = -x * sin_angle + y * cos_angle

        if radius_u == radius_v:
            # Preserve the circular geometry exactly at every angle.
            bottom_height = (x**2 + y**2) / (2 * radius_u)
        else:
            bottom_height = (
                u**2 / (2 * radius_u)
                + v**2 / (2 * radius_v)
            )

        if bottom_height >= backing_height:
            raise ValueError("The underside reaches the backing.")

        for layer_index, fraction in enumerate(layer_fractions):

            # Interpolate vertically from underside to backing.
            z = bottom_height + fraction * (
                backing_height - bottom_height
            )

            vertex_id = len(vertices)
            vertices.append([x, y, z])

            if layer_index == 0:
                surface_ids.append(vertex_id)

            if layer_index == layers - 1:
                fixed_ids.append(vertex_id)


vertices = np.array(vertices, dtype=float)
surface_ids = np.array(surface_ids, dtype=int)
fixed_ids = np.array(fixed_ids, dtype=int)




#PART - 2 setting up points in the 3d space
##############################################

# Convert grid coordinates into a vertex ID.
def vertex_id(i, j, k):
    return (i * points_per_side + j) * layers + k


tetrahedra = []

# Visit every cell between neighboring grid points.
for i in range(points_per_side - 1):
    for j in range(points_per_side - 1):
        for k in range(layers - 1):

            # Each axis order creates one of the six tetrahedra.
            for axis_order in permutations((0, 1, 2)):

                corner = [i, j, k]
                ids = [vertex_id(*corner)]

                for axis in axis_order:
                    corner[axis] += 1
                    ids.append(vertex_id(*corner))

                # Give each tetrahedron a positive orientation.
                positions = vertices[ids]

                edges = np.column_stack([
                    positions[1] - positions[0],
                    positions[2] - positions[0],
                    positions[3] - positions[0],
                ])

                if np.linalg.det(edges) < 0:
                    ids[1], ids[2] = ids[2], ids[1]

                tetrahedra.append(ids)


tetrahedra = np.array(tetrahedra, dtype=int)


# Check the volume of every tetrahedron.
positions = vertices[tetrahedra]

edge_matrices = np.stack(
    [
        positions[:, 1] - positions[:, 0],
        positions[:, 2] - positions[:, 0],
        positions[:, 3] - positions[:, 0],
    ],
    axis=2,
)

volumes = np.linalg.det(edge_matrices) / 6

if np.any(volumes <= 0):
    raise ValueError("The mesh contains an invalid tetrahedron.")

print("Total tetrahedra:", len(tetrahedra))
print("Smallest tetrahedron volume:", volumes.min(), "m³")
print("First tetrahedron's vertex IDs:", tetrahedra[0])


# Count how many tetrahedra share a chosen interior vertex.
center_id = vertex_id(
    points_per_side // 2,
    points_per_side // 2,
    layers // 2,
)

connected_count = np.count_nonzero(
    np.any(tetrahedra == center_id, axis=1)
)

print("Center vertex ID:", center_id)
print("Tetrahedra sharing it:", connected_count)

################################################################################
#Print block for visualizing the points in 3d space

print("Total vertices:", len(vertices))
print("Contact-surface vertices:", len(surface_ids))
print("Fixed-backing vertices:", len(fixed_ids))
print("Vertices array shape:", vertices.shape)

if __name__ == "__main__":
    # Convert metres to millimetres for display.
    positions_mm = vertices * 1000

    figure = plt.figure(figsize=(9, 7))
    axes = figure.add_subplot(111, projection="3d")

    axes.scatter(
        *positions_mm.T,
        color="gray",
        alpha=0.2,
        s=10,
    )

    axes.scatter(
        *positions_mm[surface_ids].T,
        color="orange",
        s=25,
        label="Rounded contact surface",
    )

    axes.scatter(
        *positions_mm[fixed_ids].T,
        color="blue",
        s=25,
        label="Fixed backing",
    )

    # Highlight one tetrahedron near the center.
    selected_index = np.flatnonzero(
        np.any(tetrahedra == center_id, axis=1)
    )[0]

    selected_ids = tetrahedra[selected_index]

    for first, second in combinations(selected_ids, 2):
        edge = positions_mm[[first, second]]

        axes.plot(
            edge[:, 0],
            edge[:, 1],
            edge[:, 2],
            color="red",
            linewidth=2,
        )

    for index in selected_ids:
        x, y, z = positions_mm[index]
        axes.text(x, y, z, str(index), color="red")

    axes.set_xlabel("x (mm)")
    axes.set_ylabel("y (mm)")
    axes.set_zlabel("z (mm)")
    axes.set_title("Undeformed pad vertices")
    axes.set_box_aspect((width, width, backing_height))
    axes.legend()

    plt.show()

####################################################################