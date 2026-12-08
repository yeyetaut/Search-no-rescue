"""cone_loc_overlay.py <db> <cones.json> <arena_geometry.json> <floor_calib.json> <out_dir> [scan_points.npz]: check of cone
localisation on premap frames (8 Dec). For each frame with 2+ clean cones (cone_db_test.py's output): the car pose
from the cones alone (localise_from_cones, the premap's pose only picks between fitting candidates), then the arena's
walls, court lines and obstacle outlines drawn into the image from that pose (green) and from the premap's pose
(blue). Green on the real wall bases / boxes = the cone fix is right. Run on the car.
With scan_points.npz (the arena scan's own points, arena frame): each frame becomes two panels, the scan points
drawn from the cone pose (left) and from the premap pose (right), coloured by height (blue low -> red 1 m+), so
every obstacle shows with its real shape, height and orientation.
"""
import json, math, os, sqlite3, sys
import cv2, numpy as np
from sar_mission.cone_landmarks import DEFAULT_CONES, ConeSighting, cone_ok, detect_cones, localise_from_cones, project
from sar_mission.depth_scan import FloorPlane

db, cones_json, geo_json, floor_file, out = sys.argv[1:6]
SP = np.load(sys.argv[6]) if len(sys.argv) > 6 else None
os.makedirs(out, exist_ok=True)
floor = FloorPlane.from_dict(json.load(open(floor_file)))
G = json.load(open(geo_json))
K = [266.2994689941406, 0.0, 318.40936279296875, 0.0, 266.2994689941406, 185.9602508544922, 0.0, 0.0, 1.0]
frames = {f['id']: f for f in json.load(open(cones_json))['frames'] if sum(c['ok'] for c in f['cones']) >= 2}
c = sqlite3.connect(f'file:{db}?mode=ro', uri=True)


def draw_seg(img, pose, a, b, za, zb, col, th):
    x, y, yaw = pose
    cs, sn = math.cos(yaw), math.sin(yaw)
    pts = []
    for t in np.linspace(0, 1, 60):
        X, Y, Z = a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), za + t * (zb - za)
        f, l = cs * (X - x) + sn * (Y - y), -sn * (X - x) + cs * (Y - y)
        p = project(f, l, Z, K, floor) if f > 0.15 else None
        pts.append(p)
    for p, q in zip(pts[:-1], pts[1:]):
        if p and q and max(abs(p[0]), abs(q[0])) < 4000 and max(abs(p[1]), abs(q[1])) < 4000:
            cv2.line(img, (int(p[0]), int(p[1])), (int(q[0]), int(q[1])), col, th)


def overlay(img, pose, col, th):
    for a, b in G['walls']:
        draw_seg(img, pose, a, b, 0, 0, col, th)
        draw_seg(img, pose, a, a, 0, 1.5, col, th)
    for a, b in G['floor_lines']:
        draw_seg(img, pose, a, b, 0, 0, col, th)
    for o in G['obstacles']:
        cs = o['corners']
        for i in range(4):
            draw_seg(img, pose, cs[i], cs[(i + 1) % 4], 0, 0, col, th)
            draw_seg(img, pose, cs[i], cs[(i + 1) % 4], o['h'], o['h'], col, th)
            draw_seg(img, pose, cs[i], cs[i], 0, o['h'], col, th)


def draw_points(img, pose):
    x, y, yaw = pose
    cs, sn = math.cos(yaw), math.sin(yaw)
    for name, size in (('walls', 1), ('obstacles', 2)):
        P = SP[name]
        f = cs * (P[:, 0] - x) + sn * (P[:, 1] - y)
        l = -sn * (P[:, 0] - x) + cs * (P[:, 1] - y)
        keep = f > 0.2
        order = np.argsort(-f[keep])                       # far first: near points end up on top
        for fw, lf, z in zip(f[keep][order], l[keep][order], P[keep][order, 2]):
            p = project(float(fw), float(lf), float(z), K, floor)
            if p is None or not (0 <= p[0] < img.shape[1] and 0 <= p[1] < img.shape[0]):
                continue
            hue = int(120 * (1 - min(z, 1.0)))             # OpenCV hue: 120 blue (floor) -> 0 red (1 m+)
            col = cv2.cvtColor(np.uint8([[[hue, 255, 255]]]), cv2.COLOR_HSV2BGR)[0, 0].tolist()
            if name == 'walls':
                col = (255, 255, 255)
            cv2.circle(img, (int(p[0]), int(p[1])), size, col, -1)


report = []
for i, blob in c.execute('select id, image from Data'):
    if i not in frames:
        continue
    img = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
    ss = [s for s in detect_cones(img, K, floor) if cone_ok(s)[0]]
    prior = tuple(frames[i]['pose'])
    r = localise_from_cones(ss, DEFAULT_CONES, prior)
    vis = img.copy()
    overlay(vis, prior, (255, 120, 0), 1)
    if r:
        x, y, yaw, rms, m = r
        overlay(vis, (x, y, yaw), (0, 255, 0), 2)
        txt = f'node {i}: cones {",".join(n for _, n, _ in m)} -> ({x:+.2f},{y:+.2f}) {math.degrees(yaw):+.0f}deg rms {rms:.2f}; premap ({prior[0]:+.2f},{prior[1]:+.2f}) {math.degrees(prior[2]):+.0f}'
    else:
        txt = f'node {i}: {len(ss)} clean cones, no consistent fit'
    for s in ss:
        cv2.line(vis, (int(s.u), int(s.v_top)), (int(s.u), int(s.v_base)), (0, 0, 255), 2)
    if SP is not None:
        a, b = img.copy(), img.copy()
        if r:
            draw_points(a, (x, y, yaw))
        draw_points(b, prior)
        for im in (a, b):
            for s in ss:
                cv2.line(im, (int(s.u), int(s.v_top)), (int(s.u), int(s.v_base)), (0, 0, 255), 2)
        cv2.putText(a, 'scan from the CONE pose', (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.putText(b, 'scan from the PREMAP pose', (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 160, 0), 1)
        vis = np.hstack([a, b])
    cv2.putText(vis, txt, (4, 352), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1)
    cv2.imwrite(os.path.join(out, f'node{i:04d}.jpg'), vis, [cv2.IMWRITE_JPEG_QUALITY, 75])
    report.append(txt)
print('\n'.join(report))
print(len(report), 'frames with 2+ clean cones')
