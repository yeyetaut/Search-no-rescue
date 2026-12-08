"""overlay_drawing.py <pts.npz> <target> <out_dir> [refpoints...]: fit an RTAB-Map map onto the arena drawing or scan.

pts.npz comes from dump_points.py. target is either
  - the user's obstacle drawing (.png): black = walls and obstacles, white = free, top = front wall, right = the
    yellow/blue side, court interior 6.38 x 9.72 m; or
  - the arena scan (.ply, binary little-endian, x y z first; 8 Dec Blender export, floor removed): court interior
    x 0..6.38, y 0..9.72 m, +y towards the front wall. Points 0.05-0.6 m high are the target surfaces.

Arena frame: origin at the court centre, +x right, +y towards the front wall (metres). Map -> arena:
    [ax, ay] = t + s * R(theta) * [[0, -1], [1, 0]] * [mx, my]
starting from t = (2.81, -4.325), s = 1, theta = 0 (yellow zone centre at the map origin, map +x up the right wall).
The fit minimises the clipped distance from the map's obstacle cells to the EDGES of the drawing's black areas (not
to the filled black, or the map could shrink into the walls). Writes fit.txt and overlay.png into out_dir.

Reference points: 'HH:MM:SS=zone' (zone in yellow, blue, red, green), local time (+08:00) on the map's day. The path
position at each time is drawn and its distance to the zone centre reported.
"""
import datetime as dt
import math
import os
import sys

import numpy as np
from PIL import Image
from scipy import ndimage, optimize

COURT_W, COURT_H = 6.38, 9.72
ZONES = {'yellow': (0.0, 0.0), 'blue': (8.65, 0.0), 'red': (0.0, 5.62), 'green': (8.65, 5.62)}  # nominal, map frame
T0 = np.array([2.81, -4.325])
CLIP = 0.35  # m: cells further than this from any edge count as CLIP (outliers, people, clutter)
TZ = dt.timezone(dt.timedelta(hours=8))
SESSION_COLOURS = ['#1f77b4', '#d62728', '#2ca02c', '#9467bd', '#ff7f0e']


def load_ply(path):
    """-> (N, 3) float32 vertices of a binary little-endian PLY whose vertex rows are floats starting x y z."""
    b = open(path, 'rb').read()
    end = b.index(b'end_header\n') + len(b'end_header\n')
    head = b[:end].decode('ascii').splitlines()
    assert 'format binary_little_endian 1.0' in head, 'binary little-endian PLY only'
    nv, props, in_vertex = 0, 0, False
    for ln in head:
        if ln.startswith('element'):
            in_vertex = ln.split()[1] == 'vertex'
            nv = int(ln.split()[2]) if in_vertex else nv
        elif ln.startswith('property') and in_vertex:
            assert ln.split()[1] == 'float', 'float vertex properties only'
            props += 1
    return np.frombuffer(b[end:end + nv * props * 4], np.float32).reshape(nv, props)[:, :3].copy()


def load_scan(path, px_per_m=100.0, z_lo=0.05, z_hi=0.6, margin=1.0):
    """-> surface mask (scan points z_lo..z_hi rasterised), origin, info, and the 2-D surface points in arena frame."""
    v = load_ply(path)
    v = v[(v[:, 2] > z_lo) & (v[:, 2] < z_hi)]
    a = np.c_[v[:, 0] - COURT_W / 2, v[:, 1] - COURT_H / 2]
    x0, y1 = -COURT_W / 2 - margin, COURT_H / 2 + margin
    nx, ny = int((COURT_W + 2 * margin) * px_per_m), int((COURT_H + 2 * margin) * px_per_m)
    m = np.zeros((ny, nx), bool)
    r, c = ((y1 - a[:, 1]) * px_per_m).astype(int), ((a[:, 0] - x0) * px_per_m).astype(int)
    ok = (r >= 0) & (r < ny) & (c >= 0) & (c < nx)
    m[r[ok], c[ok]] = True
    m = ndimage.binary_dilation(m, iterations=2)
    return m, (x0, y1), (len(v), z_lo, z_hi), a


def load_drawing(path, px_per_m=100.0):
    """-> black mask resampled to px_per_m, plus (x0, y1) arena coords of pixel (0, 0) centre."""
    Image.MAX_IMAGE_PIXELS = None
    im = np.asarray(Image.open(path).convert('L')) < 128
    # court interior = bounding box of the white region connected to the image centre
    lab, _ = ndimage.label(~im)
    inner = lab == lab[im.shape[0] // 2, im.shape[1] // 2]
    ys, xs = np.nonzero(inner)
    x_lo, x_hi, y_lo, y_hi = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    sx, sy = (x_hi - x_lo) / COURT_W, (y_hi - y_lo) / COURT_H
    # resample the whole image to px_per_m in arena coordinates
    W, H = im.shape[1] / sx, im.shape[0] / sy  # metres
    nx, ny = int(W * px_per_m), int(H * px_per_m)
    small = np.asarray(Image.fromarray(im.astype(np.uint8) * 255).resize((nx, ny), Image.BILINEAR)) > 127
    cx, cy = (x_lo + x_hi) / 2 / sx, (y_lo + y_hi) / 2 / sy  # court centre, metres from image top-left
    return small, (-cx, cy), (sx, sy, x_lo, x_hi, y_lo, y_hi)


class Field:
    """Clipped distance (m) to the nearest black/white edge, sampled in arena coordinates."""

    def __init__(self, black, origin, px_per_m, edge=None):
        if edge is None:
            edge = black & ~ndimage.binary_erosion(black)
            edge |= ~black & ndimage.binary_dilation(black)
        self.d = np.minimum(ndimage.distance_transform_edt(~edge) / px_per_m, CLIP)
        self.black, self.ox, self.oy, self.k = black, origin[0], origin[1], px_per_m

    def ij(self, a):
        return (self.oy - a[:, 1]) * self.k, (a[:, 0] - self.ox) * self.k

    def __call__(self, a):
        r, c = self.ij(a)
        return ndimage.map_coordinates(self.d, [r, c], order=1, mode='constant', cval=CLIP)

    def in_black(self, a):
        r, c = self.ij(a)
        return ndimage.map_coordinates(self.black.astype(np.float32), [r, c], order=0, mode='constant', cval=1) > 0.5


def to_arena(p, m):
    tx, ty, s, th = p
    c, sn = math.cos(th), math.sin(th)
    u, v = -m[:, 1], m[:, 0]  # [[0,-1],[1,0]] * [mx, my]
    return np.c_[tx + s * (c * u - sn * v), ty + s * (sn * u + c * v)]


def fit(field, pts, w, p0):
    cost = lambda p: float(np.sum(w * field(to_arena(p, pts))) / np.sum(w))
    bounds = [(p0[0] - 1.5, p0[0] + 1.5), (p0[1] - 1.5, p0[1] + 1.5), (0.85, 1.10), (math.radians(-15), math.radians(15))]
    best = None
    for th in np.radians(np.arange(-6, 6.1, 1.5)):  # coarse start over heading and scale
        for s in (0.90, 0.95, 1.00):
            r = optimize.minimize(cost, [p0[0], p0[1], s, th], method='Powell', bounds=bounds,
                                  options={'xtol': 1e-4, 'ftol': 1e-6, 'maxfev': 4000})
            if best is None or r.fun < best.fun:
                best = r
    return best.x, best.fun, cost


def stats(field, a, w):
    d = field(a)
    return {'mean_d': float(np.sum(w * d) / np.sum(w)), 'within_10cm': float(np.sum(w * (d < 0.10)) / np.sum(w)),
            'in_free': float(np.sum(w * ~field.in_black(a) * (d >= 0.15)) / np.sum(w))}


def path_at(path, t):
    i = np.searchsorted(path[:, 5], t)
    i = min(max(i, 1), len(path) - 1)
    a, b = path[i - 1], path[i]
    f = 0.0 if b[5] == a[5] else np.clip((t - a[5]) / (b[5] - a[5]), 0, 1)
    return a[1:3] + f * (b[1:3] - a[1:3]), min(abs(t - a[5]), abs(t - b[5]))


def main():
    npz, drawing, out = sys.argv[1:4]
    refs = [r.split('=') for r in sys.argv[4:]]
    os.makedirs(out, exist_ok=True)
    D = np.load(npz)
    obst, n, sess, key = D['obst'], D['obst_n'], D['obst_s'], D['obst_k']
    path = D['path']
    w = np.sqrt(n.astype(np.float64))
    K = 100.0
    if drawing.lower().endswith('.ply'):
        surf, origin, sinfo, scan_pts = load_scan(drawing, K)
        black = ndimage.binary_dilation(surf, iterations=3)  # 'inside an obstacle' = within ~5 cm of a scan surface
        field = Field(black, origin, K, edge=surf)
        head = f'scan: {sinfo[0]} points {sinfo[1]}-{sinfo[2]} m high'
    else:
        black, origin, dinfo = load_drawing(drawing, K)
        field = Field(black, origin, K)
        scan_pts = None
        head = (f'drawing: court interior px x {dinfo[2]}-{dinfo[3]}, y {dinfo[4]}-{dinfo[5]}; '
                f'{dinfo[0]:.1f} x {dinfo[1]:.1f} px/m')

    p_init = np.array([T0[0], T0[1], 1.0, 0.0])
    p, f, cost = fit(field, obst.astype(np.float64), w, p_init)
    lines = [head,
             f'cells: {len(obst)} obstacle rows ({int(n.sum())} hits), {len(D["free"])} free rows; '
             f'{len(path)} nodes ({int(path[:, 6].sum())} key)',
             f'start: t=({T0[0]:.3f}, {T0[1]:.3f}) s=1 theta=0  cost {cost(p_init):.4f}  {stats(field, to_arena(p_init, obst), w)}',
             f'fit:   t=({p[0]:.3f}, {p[1]:.3f}) s={p[2]:.4f} theta={math.degrees(p[3]):+.2f} deg  cost {f:.4f}  '
             f'{stats(field, to_arena(p, obst), w)}', '']
    lines.append('per session under the global fit, and fitted alone (from the global fit):')
    for m in np.unique(sess):
        sel = sess == m
        st = stats(field, to_arena(p, obst[sel]), w[sel])
        pm, fm, _ = fit(field, obst[sel].astype(np.float64), w[sel], p[:2])
        lines.append(f'  session {m}: {sel.sum()} rows  mean_d {st["mean_d"]:.3f} within_10cm {st["within_10cm"]:.2f}  |'
                     f'  alone t=({pm[0]:.3f}, {pm[1]:.3f}) s={pm[2]:.4f} theta={math.degrees(pm[3]):+.2f} cost {fm:.4f}')
    sel = key == 1
    lines.append(f'  key-node cells only: {stats(field, to_arena(p, obst[sel]), w[sel])}')
    lines.append(f'  intermediate-node cells only: {stats(field, to_arena(p, obst[~sel]), w[~sel])}')

    lines += ['', 'zones (fit applied to nominal map-frame zone centres -> arena):']
    zones_arena = {z: to_arena(p, np.array([xy]))[0] for z, xy in ZONES.items()}
    for z, a in zones_arena.items():
        lines.append(f'  {z:6s} map {ZONES[z]} -> arena ({a[0]:+.2f}, {a[1]:+.2f})')
    day = dt.datetime.fromtimestamp(path[0, 5], TZ).date()
    ref_marks = []
    if refs:
        lines += ['', 'reference points (path position at the time, fitted, vs nominal zone in arena):']
    for hhmmss, zone in refs:
        t = dt.datetime.combine(day, dt.time.fromisoformat(hhmmss), TZ).timestamp()
        xy, gap = path_at(path, t)
        a = to_arena(p, np.array([xy]))[0]
        za = to_arena(p_init, np.array([ZONES[zone]]))[0]  # nominal zone position in the arena (unfitted layout)
        ref_marks.append((a, zone, hhmmss))
        lines.append(f'  {hhmmss} {zone:6s} map ({xy[0]:+.2f}, {xy[1]:+.2f}) -> arena ({a[0]:+.2f}, {a[1]:+.2f}); '
                     f'nominal ({za[0]:+.2f}, {za[1]:+.2f}); off {np.hypot(*(a - za)):.2f} m; nearest node {gap:.1f} s')
    txt = '\n'.join(lines)
    print(txt)
    open(os.path.join(out, 'fit.txt'), 'w').write(txt + '\n')
    render(os.path.join(out, 'overlay.png'), black, origin, K, D, p, zones_arena, ref_marks, scan_pts)


def render(fn, black, origin, K, D, p, zones_arena, ref_marks, scan_pts=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ny, nx = black.shape
    ext = [origin[0], origin[0] + nx / K, origin[1] - ny / K, origin[1]]
    fig, ax = plt.subplots(figsize=(9, 13), dpi=130)
    if scan_pts is None:
        ax.imshow(np.where(black, 0.72, 1.0), cmap='gray', vmin=0, vmax=1, extent=ext, interpolation='nearest')
    # map obstacle hits as a log-density image (floor false positives show as faint streaks, real surfaces as dark)
    o = to_arena(p, D['obst'])
    h, xe, ye = np.histogram2d(o[:, 0], o[:, 1], weights=D['obst_n'],
                               bins=[np.arange(-COURT_W / 2 - 0.6, COURT_W / 2 + 0.6, 0.05),
                                     np.arange(-COURT_H / 2 - 0.6, COURT_H / 2 + 0.6, 0.05)])
    ax.imshow(np.ma.masked_equal(np.log1p(h.T), 0), origin='lower', extent=[xe[0], xe[-1], ye[0], ye[-1]],
              cmap='Oranges', alpha=0.75, interpolation='nearest')
    if scan_pts is not None:
        ax.scatter(scan_pts[:, 0], scan_pts[:, 1], s=0.3, c='k', lw=0, rasterized=True, label='arena scan')
    path = D['path']
    for m in np.unique(path[:, 4]):
        sel = path[:, 4] == m
        a = to_arena(p, path[sel, 1:3])
        ax.plot(a[:, 0], a[:, 1], '-', lw=1.0, c=SESSION_COLOURS[int(m) % 5], alpha=0.9, label=f'path, lap {int(m) + 1}')
        ax.plot(*a[0], 'o', ms=5, mfc='none', mec=SESSION_COLOURS[int(m) % 5])
    for z, a in zones_arena.items():
        ax.add_patch(plt.Circle(a, 0.3, fill=False, ec=z if z != 'yellow' else 'gold', lw=2))
    for a, z, hh in ref_marks:
        ax.plot(*a, 'x', ms=10, mew=2.5, c=z if z != 'yellow' else 'gold')
        ax.annotate(hh, a, xytext=(6, 6), textcoords='offset points', fontsize=7)
    ax.set_xlim(-COURT_W / 2 - 0.6, COURT_W / 2 + 0.6)
    ax.set_ylim(-COURT_H / 2 - 0.6, COURT_H / 2 + 0.6)
    ax.set_aspect('equal')
    ax.grid(alpha=0.25)
    ax.set_title(f'map -> arena: t=({p[0]:.2f}, {p[1]:.2f}) m, s={p[2]:.3f}, theta={math.degrees(p[3]):+.1f} deg')
    ax.legend(loc='upper left', markerscale=12, fontsize=8)
    fig.tight_layout()
    fig.savefig(fn)


if __name__ == '__main__':
    main()
