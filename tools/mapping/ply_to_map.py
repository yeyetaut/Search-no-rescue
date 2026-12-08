"""ply_to_map.py <scan.ply> <out_prefix> [res] [z_lo z_hi]: arena scan -> map_server map (PGM + YAML) for AMCL.

The scan (8 Dec Blender export, ~/Downloads/Floor.ply) has the court interior at x 0..6.38, y 0..9.72 m, +y towards
the front wall. The map is drawn in the ARENA frame (origin = court centre, +x right, +y front), as
png_map.launch.py expects (map frame = arena frame). Occupied = scan points z_lo..z_hi m high (walls, the notch,
obstacles; default 0.03-1.0), plus everything outside the court interior. Free = the rest.
"""
import sys

import numpy as np
from scipy import ndimage

sys.path.insert(0, __file__.rsplit('/', 1)[0])
from overlay_drawing import COURT_H, COURT_W, load_ply  # noqa: E402


def main():
    ply, out = sys.argv[1:3]
    res = float(sys.argv[3]) if len(sys.argv) > 3 else 0.025
    z_lo, z_hi = (float(sys.argv[4]), float(sys.argv[5])) if len(sys.argv) > 5 else (0.03, 1.0)
    v = load_ply(ply)
    v = v[(v[:, 2] > z_lo) & (v[:, 2] < z_hi)]
    margin = 0.5
    x0, y0 = -COURT_W / 2 - margin, -COURT_H / 2 - margin          # map origin (bottom-left), arena frame
    nx, ny = int(round((COURT_W + 2 * margin) / res)), int(round((COURT_H + 2 * margin) / res))
    occ = np.zeros((ny, nx), bool)                                  # row 0 = lowest y here
    c = ((v[:, 0] - COURT_W / 2 - x0) / res).astype(int)
    r = ((v[:, 1] - COURT_H / 2 - y0) / res).astype(int)
    ok = (r >= 0) & (r < ny) & (c >= 0) & (c < nx)
    occ[r[ok], c[ok]] = True
    occ = ndimage.binary_closing(occ, iterations=1)                 # close pinholes in the scanned surfaces
    xs, ys = x0 + (np.arange(nx) + 0.5) * res, y0 + (np.arange(ny) + 0.5) * res
    outside = (np.abs(xs)[None, :] > COURT_W / 2) | (np.abs(ys)[:, None] > COURT_H / 2)
    occ |= outside
    img = np.where(occ, 0, 254).astype(np.uint8)[::-1]               # PGM row 0 = highest y
    with open(out + '.pgm', 'wb') as f:
        f.write(b'P5\n%d %d\n255\n' % (nx, ny))
        f.write(img.tobytes())
    name = out.rsplit('/', 1)[-1]
    with open(out + '.yaml', 'w') as f:
        f.write(f'image: {name}.pgm\nresolution: {res}\norigin: [{x0:.4f}, {y0:.4f}, 0.0]\nnegate: 0\n'
                f'occupied_thresh: 0.65\nfree_thresh: 0.196\nmode: trinary\n')
    inner = ~outside
    print(f'{nx} x {ny} px at {res} m, origin ({x0:.3f}, {y0:.3f}); {occ[inner].mean() * 100:.1f} % of the court '
          f'occupied; {len(v)} scan points {z_lo}-{z_hi} m -> {out}.pgm/.yaml')


if __name__ == '__main__':
    main()
