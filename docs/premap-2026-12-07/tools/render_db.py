"""render_db.py <db> <poses.txt> <out.png>: top-down map from each node's stored local grid at the exported (optimized) pose."""
import sqlite3, struct, sys, zlib, math
import numpy as np, cv2
db, poses_txt, out = sys.argv[1:4]
P = {}
for ln in open(poses_txt):
    if ln.startswith('#'): continue
    t, x, y, z, qx, qy, qz, qw, i = ln.split()
    qx, qy, qz, qw = map(float, (qx, qy, qz, qw))
    P[int(i)] = (float(x), float(y), math.atan2(2*(qw*qz+qx*qy), 1-2*(qy*qy+qz*qz)))
c = sqlite3.connect(f'file:{db}?mode=ro', uri=True)
def dec(b):
    if not b: return np.zeros((0, 2), np.float32)
    rows, cols, typ = struct.unpack('3i', b[-12:])
    ch = (typ >> 3) + 1
    return np.frombuffer(zlib.decompress(b[:-12]), np.float32).reshape(-1, ch)[:, :2]
R = 0.05; free = {}; occ = {}
pts_f, pts_o = [], []
for i, g, o, e in c.execute('select id, ground_cells, obstacle_cells, empty_cells from Data'):
    if i not in P: continue
    x, y, yaw = P[i]; cs, sn = math.cos(yaw), math.sin(yaw)
    for arr, lst in ((np.vstack([dec(g), dec(e)]), pts_f), (dec(o), pts_o)):
        if len(arr):
            lst.append(np.c_[x + cs*arr[:, 0] - sn*arr[:, 1], y + sn*arr[:, 0] + cs*arr[:, 1]])
F = np.vstack(pts_f); O = np.vstack(pts_o)
allp = np.vstack([F, O]); lo = allp.min(0) - 0.3; hi = allp.max(0) + 0.3
W, H = int((hi[1]-lo[1])/R)+1, int((hi[0]-lo[0])/R)+1
def grid(p):
    g = np.zeros((H, W), np.int32)
    r = ((hi[0]-p[:, 0])/R).astype(int); cl = ((hi[1]-p[:, 1])/R).astype(int)   # up=+x, left=+y
    np.add.at(g, (r, cl), 1); return g
gf, go = grid(F), grid(O)
img = np.full((H, W, 3), 140, np.uint8)
img[gf > 0] = 255
img[(go >= 2) & (go >= 0.5*gf)] = 0
for k in range(math.ceil(lo[0]), math.floor(hi[0])+1): img[int((hi[0]-k)/R), :] = (200, 200, 200) if k else (0, 170, 0)
for k in range(math.ceil(lo[1]), math.floor(hi[1])+1): img[:, int((hi[1]-k)/R)] = (200, 200, 200) if k else (0, 170, 0)
path = np.array([[int((hi[1]-P[i][1])/R), int((hi[0]-P[i][0])/R)] for i in sorted(P)], np.int32)
img = cv2.resize(img, (W*2, H*2), interpolation=cv2.INTER_NEAREST)
cv2.polylines(img, [path*2], False, (220, 120, 0), 1)
cv2.putText(img, out.split('/')[-1], (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 200), 1)
cv2.imwrite(out, img); print(out, img.shape, len(P), 'nodes')
