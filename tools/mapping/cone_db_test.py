"""cone_db_test.py <db> <poses.txt> <floor_calib.json> <out.json> [thumb_dir]: cone sightings in a premap database.

Run ON THE CAR (the database is too big to pull). For every node with an exported pose (rtabmap-export --poses
--poses_format 11, map frame): decode its colour image, detect red cones (sar_mission.cone_landmarks), and write each
sighting with the node's pose converted to the arena frame. Analyse on the laptop (cone_db_eval.py).
Map -> arena: the laps 1-2 fit of 8 Dec (CLAUDE.md): arena = t + s R(theta) (-y, x), heading + 90 deg + theta.
Camera: K from the image size (the ZED's 640x360 calibration, scaled).
"""
import json
import math
import os
import sqlite3
import sys

import cv2
import numpy as np

from sar_mission.cone_landmarks import cone_ok, detect_cones
from sar_mission.depth_scan import FloorPlane

T, S, TH = (2.81, -4.325), 0.989, math.radians(3.6)
K360 = [266.2994689941406, 0.0, 318.40936279296875, 0.0, 266.2994689941406, 185.9602508544922, 0.0, 0.0, 1.0]


def map_to_arena(x, y, yaw):
    u, v = -y, x
    c, s = math.cos(TH), math.sin(TH)
    return T[0] + S * (c * u - s * v), T[1] + S * (s * u + c * v), yaw + math.pi / 2 + TH


def main():
    db, poses_txt, floor_file, out = sys.argv[1:5]
    thumbs = sys.argv[5] if len(sys.argv) > 5 else ''
    P = {}
    for ln in open(poses_txt):
        if ln.startswith('#'):
            continue
        t, x, y, z, qx, qy, qz, qw, i = ln.split()
        qx, qy, qz, qw = map(float, (qx, qy, qz, qw))
        P[int(i)] = (float(t), map_to_arena(float(x), float(y), math.atan2(2 * (qw * qz + qx * qy),
                                                                           1 - 2 * (qy * qy + qz * qz))))
    floor = FloorPlane.from_dict(json.load(open(floor_file)))
    c = sqlite3.connect(f'file:{db}?mode=ro', uri=True)
    rows, n_img, shape = [], 0, None
    if thumbs:
        os.makedirs(thumbs, exist_ok=True)
    for i, blob in c.execute('select id, image from Data'):
        if i not in P or not blob:
            continue
        img = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        n_img += 1
        shape = img.shape
        k = img.shape[1] / 640.0
        K = [K360[0] * k, 0, K360[2] * k, 0, K360[4] * k, K360[5] * k, 0, 0, 1]
        ss = detect_cones(img, K, floor)
        if not ss:
            continue
        t, (ax, ay, ayaw) = P[i]
        rows.append({'id': i, 't': t, 'pose': [ax, ay, ayaw], 'cones': [
            {'fwd': s.fwd, 'left': s.left, 'range_top': s.range_top, 'range_base': s.range_base, 'u': s.u,
             'v_top': s.v_top, 'v_base': s.v_base, 'complete': bool(s.complete), 'ok': cone_ok(s)[0],
             'why': cone_ok(s)[1]} for s in ss]})
        if thumbs and len(rows) % 6 == 1:
            vis = img.copy()
            for s in ss:
                col = (0, 255, 0) if cone_ok(s)[0] else (0, 200, 255)
                cv2.line(vis, (int(s.u), int(s.v_top)), (int(s.u), int(s.v_base)), col, 2)
                cv2.putText(vis, f'{s.range:.2f}', (int(s.u) - 20, max(12, int(s.v_top) - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45 * k, col, 1)
            cv2.imwrite(os.path.join(thumbs, f'node{i:04d}.jpg'), cv2.resize(vis, (320, 180)),
                        [cv2.IMWRITE_JPEG_QUALITY, 70])
    json.dump({'db': db, 'n_images': n_img, 'image_shape': shape, 'frames': rows}, open(out, 'w'))
    print(f'{n_img} images ({shape}), {len(rows)} with cones, '
          f'{sum(sum(c["ok"] for c in r["cones"]) for r in rows)} clean sightings -> {out}')


if __name__ == '__main__':
    main()
