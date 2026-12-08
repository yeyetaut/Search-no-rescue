"""List the arena's obstacles from a top-down render of the scan only (render_topdown.py, floor planes hidden) (8 Dec).

  python3 tools/mapping/scan_obstacles.py <render_dir>/topdown.json [topdown_texture.png] [out.json]

The scan has no floor, so the background renders black: every coloured blob inside the court (away from the walls)
is an obstacle seen from above. For each: centre, footprint (minAreaRect), area, and its colour (median HSV of its
pixels, plus the share of strongly red/orange pixels: cones). Coordinates: court frame (x 0..6.38, y 0..9.72) and the
arena-centred frame of the AMCL map / zone_fix (origin = court centre). Writes out.json (default obstacles.json
beside the render) and obstacles_check.png.
"""
import json
import os
import sys

import cv2
import numpy as np

COURT = (6.38, 9.72)
CENTRE = (COURT[0] / 2, COURT[1] / 2)


def main():
    meta_path = sys.argv[1]
    meta = json.load(open(meta_path))
    d = os.path.dirname(os.path.abspath(meta_path))
    img_path = sys.argv[2] if len(sys.argv) > 2 else os.path.join(d, 'topdown_texture.png')
    out_path = sys.argv[3] if len(sys.argv) > 3 else os.path.join(d, 'obstacles.json')
    bgr = cv2.imread(img_path)
    res, x0, y1 = meta['res_m'], meta['x0'], meta['y1']
    to_m = lambda c, r: (float(x0 + (c + 0.5) * res), float(y1 - (r + 0.5) * res))      # noqa: E731
    to_px = lambda x, y: (int(round((x - x0) / res - 0.5)), int(round((y1 - y) / res - 0.5)))  # noqa: E731

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    fg = (bgr.max(axis=2) > 25).astype(np.uint8) * 255                     # not the black background
    margin = 0.25                                                           # walls (and their scan fringe) out
    inside = np.zeros_like(fg)
    a, b = to_px(margin, COURT[1] - margin), to_px(COURT[0] - margin, margin)
    inside[a[1]:b[1] + 1, a[0]:b[0] + 1] = 255
    fg = cv2.morphologyEx(fg & inside, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    red = (((hsv[..., 0] <= 12) | (hsv[..., 0] >= 165)) & (hsv[..., 1] >= 110) & (hsv[..., 2] >= 70))

    obs = []
    for i in range(1, n):
        area = st[i, cv2.CC_STAT_AREA] * res ** 2
        if area < 0.01:                                                    # < 10 x 10 cm: scan crumbs
            continue
        ys, xs = np.nonzero(lab == i)
        (cx, cy), (w, h), ang = cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32))
        mx, my = to_m(cx, cy)
        hv = np.median(hsv[ys, xs], axis=0)
        red_share = float(red[ys, xs].mean())
        size = sorted([w * res, h * res])
        kind = 'cone' if red_share > 0.3 and size[1] < 0.5 else 'object'
        obs.append({'kind': kind, 'centre_court': [round(mx, 3), round(my, 3)],
                    'centre_arena': [round(mx - CENTRE[0], 3), round(my - CENTRE[1], 3)],
                    'size_m': [round(v, 3) for v in size], 'area_m2': round(area, 3),
                    'yaw_deg': round(-ang % 180, 1), 'hsv_median': [int(v) for v in hv],
                    'red_share': round(red_share, 2),
                    'corners_court': [[round(v, 3) for v in to_m(*p)] for p in cv2.boxPoints(((cx, cy), (w, h), ang))]})
    obs.sort(key=lambda o: (-o['centre_court'][1], o['centre_court'][0]))
    for k, o in enumerate(obs):
        o['id'] = f"{o['kind']}{k}"
    json.dump({'image': img_path, 'res_m': res, 'court_m': COURT, 'arena_origin_in_court': CENTRE, 'obstacles': obs},
              open(out_path, 'w'), indent=1)

    vis = bgr.copy()
    for o in obs:
        pts = np.array([to_px(*p) for p in o['corners_court']], np.int32)
        cv2.polylines(vis, [pts], True, (0, 255, 255) if o['kind'] == 'cone' else (255, 255, 0), 3)
        c = to_px(*o['centre_court'])
        cv2.putText(vis, o['id'], (c[0] + 25, c[1]), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
    cv2.imwrite(os.path.join(os.path.dirname(out_path), 'obstacles_check.png'), vis)
    for o in obs:
        print(f"{o['id']:8s} court ({o['centre_court'][0]:5.2f}, {o['centre_court'][1]:5.2f})  arena "
              f"({o['centre_arena'][0]:5.2f}, {o['centre_arena'][1]:5.2f})  size {o['size_m'][0]:.2f} x "
              f"{o['size_m'][1]:.2f} m  hsv {o['hsv_median']}  red {o['red_share']:.2f}")
    print('wrote', out_path)


if __name__ == '__main__':
    main()
