"""dump_points.py <db> <poses.txt> <out.npz> [res [z_min z_max r_max]]: a map database's local grids as 2-D cells.

For overlay_drawing.py on the laptop (8 Dec 2026). poses.txt: rtabmap-export --poses --poses_format 11, which holds
only the key nodes (weight >= 0). Every other node is placed by chaining its odometry onto the nearest key node of the
same session: T_opt(n) = T_opt(k) * inv(T_odom(k)) * T_odom(n).

Obstacle cells can be filtered in the node's local frame before merging: keep z_min < z < z_max (m, local z; the
floor is at about -0.27 near the car) and range sqrt(x^2 + y^2) < r_max. This drops floor that the tilted ground
segmentation marked as obstacle (8 Dec: lots of it beyond ~2 m). Defaults: no filter.

Cells are merged onto a `res` grid (default 0.05 m), one row per (cell, session, key) with a hit count, so the file
stays small. Saved arrays:
  free, obst      (N, 2) float32 cell centres
  free_n, obst_n  hits per row;  free_s, obst_s  session (map_id);  free_k, obst_k  1 if from a key node
  path            (id, x, y, yaw, session, stamp, key) for every node, sorted by id
"""
import math
import sqlite3
import struct
import sys
import zlib

import numpy as np


def dec(b, z_min=-np.inf, z_max=np.inf, r_max=np.inf):
    if not b:
        return np.zeros((0, 2), np.float32)
    rows, cols, typ = struct.unpack('3i', b[-12:])
    ch = (typ >> 3) + 1
    a = np.frombuffer(zlib.decompress(b[:-12]), np.float32).reshape(-1, ch)
    keep = np.hypot(a[:, 0], a[:, 1]) < r_max
    if ch > 2:
        keep &= (a[:, 2] > z_min) & (a[:, 2] < z_max)
    return a[keep, :2]


def se2_from_pose_blob(b):
    m = struct.unpack('12f', b)  # 3x4 row-major
    return m[3], m[7], math.atan2(m[4], m[0])


def compose(a, b):
    x, y, t = a
    c, s = math.cos(t), math.sin(t)
    return x + c * b[0] - s * b[1], y + s * b[0] + c * b[1], t + b[2]


def inverse(a):
    x, y, t = a
    c, s = math.cos(t), math.sin(t)
    return -c * x - s * y, s * x - c * y, -t


def read_key_poses(poses_txt):
    P = {}
    for ln in open(poses_txt):
        if ln.startswith('#'):
            continue
        t, x, y, z, qx, qy, qz, qw, i = ln.split()
        qx, qy, qz, qw = map(float, (qx, qy, qz, qw))
        P[int(i)] = (float(x), float(y), math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz)))
    return P


def all_poses(key, nodes):
    """key: {id: opt SE2}; nodes: {id: (map_id, stamp, odom SE2)} -> {id: (opt SE2, is_key)} for every placeable id."""
    out = {i: (p, 1) for i, p in key.items()}
    by_sess = {}
    for i in key:
        if i in nodes:
            by_sess.setdefault(nodes[i][0], []).append(i)
    for i, (m, _, odom) in nodes.items():
        if i in out or m not in by_sess:
            continue
        k = min(by_sess[m], key=lambda j: abs(j - i))
        out[i] = (compose(key[k], compose(inverse(nodes[k][2]), odom)), 0)
    return out


def merge(pts, sess, keyf, res):
    q = np.floor(pts / res).astype(np.int64)
    rows = np.c_[q, sess, keyf]
    u, n = np.unique(rows, axis=0, return_counts=True)
    return ((u[:, :2] + 0.5) * res).astype(np.float32), n.astype(np.int32), u[:, 2].astype(np.int16), \
        u[:, 3].astype(np.int8)


def main():
    db, poses_txt, out = sys.argv[1:4]
    res = float(sys.argv[4]) if len(sys.argv) > 4 else 0.05
    filt = tuple(map(float, sys.argv[5:8])) if len(sys.argv) > 7 else (-np.inf, np.inf, np.inf)
    key = read_key_poses(poses_txt)
    c = sqlite3.connect(f'file:{db}?mode=ro', uri=True)
    nodes = {i: (m, s, se2_from_pose_blob(p)) for i, m, s, p in c.execute('select id, map_id, stamp, pose from Node')}
    P = all_poses(key, nodes)
    acc = {'free': ([], [], []), 'obst': ([], [], [])}
    for i, g, o, e in c.execute('select id, ground_cells, obstacle_cells, empty_cells from Data'):
        if i not in P:
            continue
        (x, y, yaw), k = P[i]
        cs, sn = math.cos(yaw), math.sin(yaw)
        for name, arr in (('free', np.vstack([dec(g), dec(e)])), ('obst', dec(o, *filt))):
            if len(arr):
                pts, ss, kk = acc[name]
                pts.append(np.c_[x + cs * arr[:, 0] - sn * arr[:, 1], y + sn * arr[:, 0] + cs * arr[:, 1]])
                ss.append(np.full(len(arr), nodes[i][0], np.int64))
                kk.append(np.full(len(arr), k, np.int64))
    save = {}
    for name, (pts, ss, kk) in acc.items():
        save[name], save[name + '_n'], save[name + '_s'], save[name + '_k'] = merge(
            np.vstack(pts), np.concatenate(ss), np.concatenate(kk), res)
    save['path'] = np.array([(i, *P[i][0], nodes[i][0], nodes[i][1], P[i][1]) for i in sorted(P)], np.float64)
    np.savez_compressed(out, **save)
    print(f'{len(P)} nodes ({len(key)} key), {len(save["free"])} free / {len(save["obst"])} obstacle rows -> {out}')


if __name__ == '__main__':
    main()
