#!/usr/bin/env python3
"""
Generate the cabbage meshes for the work cell (meshes/*.stl).

  cabbage_head.stl    a drumhead cabbage: 150 mm tall, 190 mm across
  cabbage_leaves.stl  six loose outer leaves cupped round the lower half of the head

Origin at the centre of the base, z up, metres. The two meshes are separate so
the URDF can colour the pale head and the darker leaves differently.

The head's top is exactly flat (z = HEIGHT) out to FLAT_RADIUS. The inspected
cabbage sits under the sensor bracket, and its beams land up to ~51 mm from the
bracket's centre line: on a flat top every beam sees the same height as the
ground-truth ray, just as on the old carton. All the leaf relief is outside that
disc and the leaves stay below it, so nothing is ever nearer to the sensors.

Run it again after changing the shape:

  python3 src/ur_fusion_description/scripts/make_cabbage_meshes.py
"""

import argparse
import pathlib
import struct

import numpy as np

HEIGHT = 0.150        # head height = part_height in workcell.urdf.xacro [m]
FLAT_RADIUS = 0.060   # the top is exactly flat out to here [m]
MAX_RADIUS = 0.095    # widest point of the head [m]
BULGE_Z = 0.065       # height of the widest point [m]
BASE_RADIUS = 0.030   # flat patch the head stands on [m]

SEGMENTS = 64         # around the head
LEAVES = 6
LEAF_THICKNESS = 0.0015


def head_radius(z):
    """Radius of the smooth (relief-free) head at height z."""
    z = np.clip(z, 0.0, HEIGHT)
    lower = BASE_RADIUS + (MAX_RADIUS - BASE_RADIUS) * np.sqrt(
        np.clip(1 - (1 - z / BULGE_Z) ** 2, 0, 1))
    upper = FLAT_RADIUS + (MAX_RADIUS - FLAT_RADIUS) * np.sqrt(
        np.clip(1 - ((z - BULGE_Z) / (HEIGHT - BULGE_Z)) ** 2, 0, 1))
    return np.where(z <= BULGE_Z, lower, upper)


def head_profile():
    """
    Sample the head outline as (r, z, s) from the top pole down to the bottom pole.

    s runs 0 -> 1 over the curved side (flat-top edge to base edge) and is NaN on
    the flat top and the base, which get no relief.
    """
    top = [(r, HEIGHT) for r in np.linspace(0, FLAT_RADIUS, 7)]
    a = np.linspace(0, np.pi / 2, 25)[1:]
    shoulder = list(zip(FLAT_RADIUS + (MAX_RADIUS - FLAT_RADIUS) * np.sin(a),
                        BULGE_Z + (HEIGHT - BULGE_Z) * np.cos(a)))
    lower = list(zip(BASE_RADIUS + (MAX_RADIUS - BASE_RADIUS) * np.cos(a),
                     BULGE_Z * (1 - np.sin(a))))
    base = [(r, 0.0) for r in np.linspace(BASE_RADIUS, 0, 4)[1:]]
    side = shoulder + lower
    s = np.linspace(0, 1, len(side) + 1)[1:]
    rows = ([(r, z, np.nan) for r, z in top]
            + [(r, z, si) for (r, z), si in zip(side, s)]
            + [(r, z, np.nan) for r, z in base])
    return np.array(rows)


def head_relief(theta, s):
    """Outward bump [m]: seven overlapping leaves spiralling up, each with a midrib."""
    weight = np.sin(np.pi * s) ** 0.6
    phase = (7 * (theta + 0.9 * s) / (2 * np.pi)) % 1.0   # 0 -> 1 across one leaf
    step = 0.004 * phase                                  # leaf edge lies on the next leaf
    rib = 0.002 * np.exp(-((phase - 0.5) / 0.07) ** 2)
    return weight * (step + rib)


def revolve(profile):
    """Triangles of the head, outward-facing (counter-clockwise seen from outside)."""
    theta = np.linspace(0, 2 * np.pi, SEGMENTS, endpoint=False)
    rings = []
    for r, z, s in profile:
        if r < 1e-9:
            rings.append([np.array([0.0, 0.0, z])])
            continue
        rr = r + (0 if np.isnan(s) else head_relief(theta, s))
        rings.append(list(np.stack([rr * np.cos(theta), rr * np.sin(theta),
                                    np.full_like(theta, z)], axis=1)))
    tris = []
    for upper, lower in zip(rings, rings[1:]):
        for j in range(SEGMENTS):
            k = (j + 1) % SEGMENTS
            if len(upper) == 1:
                tris.append((upper[0], lower[j], lower[k]))
            elif len(lower) == 1:
                tris.append((upper[j], lower[0], upper[k]))
            else:
                tris.append((upper[j], lower[j], lower[k]))
                tris.append((upper[j], lower[k], upper[k]))
    return np.array(tris)


def leaf_grid(index):
    """Outer surface of one leaf as a (v, u, 3) grid of points."""
    v = np.linspace(0, 1, 22)[:, None]          # base -> tip
    u = np.linspace(-1, 1, 17)[None, :]         # across the leaf
    outer = index % 2                            # alternate leaves overlap the others
    phi = 2 * np.pi * index / LEAVES + 0.25 * np.sin(3.1 * index)

    width = np.where(v < 0.65, np.sin(np.pi / 2 * np.minimum(v / 0.65, 1)) ** 0.6,
                     np.clip(1 - ((v - 0.65) / 0.35) ** 2, 0, 1) ** 0.3)   # broad, round tip
    half_angle = 0.74 * width

    z_mid = 0.006 + (0.100 - 0.008 * outer) * v - 0.010 * v ** 4
    gap = 0.007 + 0.007 * outer + 0.020 * v ** 3
    r = (head_radius(z_mid) + gap
         + 0.010 * u ** 2 * v ** 1.5                            # edges curl outward
         + 0.0025 * np.exp(-(u / 0.1) ** 2) * np.sqrt(1 - v)    # midrib
         + 0.003 * np.sin(9 * np.pi * u + 6 * v) * u ** 2 * v)  # frilly edge
    z = z_mid - 0.006 * u ** 2 * v
    theta = phi + u * half_angle
    return np.stack([r * np.cos(theta), r * np.sin(theta), z + 0 * u], axis=-1)


def grid_triangles(grid, flip):
    a, b = grid[:-1, :-1], grid[1:, :-1]
    c, d = grid[1:, 1:], grid[:-1, 1:]
    first = np.stack([a, b, c], axis=-2).reshape(-1, 3, 3)
    second = np.stack([a, c, d], axis=-2).reshape(-1, 3, 3)
    tris = np.concatenate([first, second])
    return tris[:, ::-1] if flip else tris


def leaves():
    """Both faces of every leaf, each facing away from the other."""
    tris = []
    for i in range(LEAVES):
        outer = leaf_grid(i)
        dv = np.gradient(outer, axis=0)
        du = np.gradient(outer, axis=1)
        normal = np.cross(dv, du)
        normal /= np.linalg.norm(normal, axis=-1, keepdims=True) + 1e-12
        radial = outer.copy()
        radial[..., 2] = 0
        if np.sum(normal * radial) < 0:          # make the normals point away from the head
            normal = -normal
        inner = outer - LEAF_THICKNESS * normal
        front = grid_triangles(outer, flip=False)
        if np.sum(facet_normals(front) * front.mean(axis=1) * [1, 1, 0]) < 0:
            front = front[:, ::-1]
        back = grid_triangles(inner, flip=False)
        if np.sum(facet_normals(back) * back.mean(axis=1) * [1, 1, 0]) > 0:
            back = back[:, ::-1]
        tris += [front, back]
    return np.concatenate(tris)


def facet_normals(tris):
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)


def drop_degenerate(tris):
    area = np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)
    return tris[area > 1e-12]


def write_stl(path, tris, name):
    tris = drop_degenerate(tris)
    normals = facet_normals(tris)
    with open(path, 'wb') as f:
        f.write(name.encode().ljust(80, b' '))
        f.write(struct.pack('<I', len(tris)))
        for n, t in zip(normals, tris):
            f.write(struct.pack('<12fH', *n, *t.reshape(-1), 0))
    return tris


def main():
    here = pathlib.Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument('--output-dir', type=pathlib.Path, default=here / 'meshes')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    head = write_stl(args.output_dir / 'cabbage_head.stl', revolve(head_profile()),
                     'cabbage head (ur_fusion_description)')
    leaf = write_stl(args.output_dir / 'cabbage_leaves.stl', leaves(),
                     'cabbage outer leaves (ur_fusion_description)')

    # The sensors rely on these; fail loudly rather than ship a mesh that biases them.
    volume = np.einsum('ij,ij->i', head[:, 0], np.cross(head[:, 1], head[:, 2])).sum() / 6
    assert volume > 0, 'head triangles face inward'
    pts = head.reshape(-1, 3)
    assert abs(pts[:, 2].max() - HEIGHT) < 1e-9
    under_top = (np.hypot(pts[:, 0], pts[:, 1]) <= FLAT_RADIUS + 1e-9) & (pts[:, 2] > BULGE_Z)
    assert np.allclose(pts[under_top, 2], HEIGHT), 'top is not flat'
    assert leaf[..., 2].max() < HEIGHT - 0.03, 'leaves reach the top face'

    for label, tris in (('head', head), ('leaves', leaf)):
        p = tris.reshape(-1, 3)
        print(f'{label:7s} {len(tris):6d} triangles, '
              f'{2000 * np.hypot(p[:, 0], p[:, 1]).max():.0f} mm across, '
              f'{1000 * p[:, 2].max():.0f} mm tall')


if __name__ == '__main__':
    main()
