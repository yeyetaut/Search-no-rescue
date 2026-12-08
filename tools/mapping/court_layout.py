"""Measure the court's red floor lines and the zone mats from a top-down render (render_topdown.py) (8 Dec 2026).

  python3 tools/mapping/court_layout.py <render_dir>/topdown.json [image.png] [out.json]

Finds:
  - the red floor lines: straight segments (Hough on the red mask's centre lines), each as its two ends in metres;
    axis-aligned ones are also given as a single coordinate (e.g. the short line at y = ...)
  - the zone mats (green, blue, red, yellow): centre, size and corners from the largest blob of each colour
Coordinates out: the court frame of the scan (x 0..6.38 right, y 0..9.72 to the front wall) AND the arena-centred
frame the AMCL map and zone_fix use (origin = court centre, same axes). Writes out.json (default
<render_dir>/court_layout.json) and a check image court_layout_check.png beside it.
"""
import json
import math
import os
import sys

import cv2
import numpy as np

COURT = (6.38, 9.72)
CENTRE = (COURT[0] / 2, COURT[1] / 2)

MAT_HSV = {                       # wider than the camera's: the render's colours are flat
    'green': [((40, 60, 60), (90, 255, 255))],
    'blue': [((95, 80, 60), (130, 255, 255))],
    'yellow': [((18, 60, 100), (35, 255, 255))],
    'red': [((0, 120, 80), (10, 255, 255)), ((170, 120, 80), (179, 255, 255))],
}


def colour_mask(hsv, ranges):
    m = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in ranges:
        m |= cv2.inRange(hsv, np.array(lo), np.array(hi))
    return m


class Grid:
    def __init__(self, meta):
        self.res, self.x0, self.y1 = meta['res_m'], meta['x0'], meta['y1']

    def to_m(self, col, row):
        return float(self.x0 + (col + 0.5) * self.res), float(self.y1 - (row + 0.5) * self.res)

    def to_px(self, x, y):
        return (x - self.x0) / self.res - 0.5, (self.y1 - y) / self.res - 0.5


def find_mats(hsv, g, min_area_m2=0.2):
    mats = {}
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    for name, ranges in MAT_HSV.items():
        m = cv2.morphologyEx(colour_mask(hsv, ranges), cv2.MORPH_OPEN, k)
        if name == 'red':                                    # mats are wide; lines are ~5 cm: open them away
            w = max(3, int(round(0.15 / g.res)) | 1)
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (w, w)))
        n, lab, st, cen = cv2.connectedComponentsWithStats(m, connectivity=4)
        if n < 2:
            continue
        i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        area = st[i, cv2.CC_STAT_AREA] * g.res ** 2
        if area < min_area_m2:
            continue
        ys, xs = np.nonzero(lab == i)
        (cx, cy), (w, h), ang = cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32))
        box = cv2.boxPoints(((cx, cy), (w, h), ang))
        mx, my = g.to_m(cx, cy)
        mats[name] = {'centre_court': [round(mx, 3), round(my, 3)],
                      'centre_arena': [round(mx - CENTRE[0], 3), round(my - CENTRE[1], 3)],
                      'size_m': sorted([round(w * g.res, 3), round(h * g.res, 3)]), 'area_m2': round(area, 3),
                      'corners_court': [[round(v, 3) for v in g.to_m(*p)] for p in box]}
    return mats


def find_lines(hsv, g, min_len_m=0.4):
    red = colour_mask(hsv, MAT_HSV['red'])
    w = max(3, int(round(0.15 / g.res)) | 1)                 # drop the red mat (wider than any line)
    mat = cv2.dilate(cv2.morphologyEx(red, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (w, w))),
                     cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
    lines = cv2.morphologyEx(red & ~mat, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    segs = cv2.HoughLinesP(lines, 1, np.pi / 360, threshold=int(min_len_m / g.res / 2),
                           minLineLength=int(min_len_m / g.res), maxLineGap=int(0.1 / g.res))
    out = []
    for x1, y1, x2, y2 in ([] if segs is None else segs[:, 0]):
        a, b = g.to_m(x1, y1), g.to_m(x2, y2)
        out.append((a, b))
    return merge_segments(out), lines


def merge_segments(segs, ang_tol=math.radians(3), off_tol=0.06):
    """Hough gives each painted line as several overlapping segments: merge collinear ones (same direction, within
    off_tol of the same line) into one, end to end."""
    groups = []
    for a, b in segs:
        d = np.subtract(b, a)
        th = math.atan2(d[1], d[0]) % math.pi
        n = np.array([-math.sin(th), math.cos(th)])
        off = float(np.dot(n, a))
        for gr in groups:
            dth = abs((th - gr['th'] + math.pi / 2) % math.pi - math.pi / 2)
            # distance of this segment's middle from the group's line (not from itself)
            mid = (np.add(a, b)) / 2
            if dth < ang_tol and abs(float(np.dot(gr['n'], mid)) - gr['off']) < off_tol:
                gr['pts'] += [a, b]
                break
        else:
            groups.append({'th': th, 'n': n, 'off': off, 'pts': [a, b]})
    merged = []
    for gr in groups:
        P = np.array(gr['pts'])
        u = np.array([math.cos(gr['th']), math.sin(gr['th'])])
        t = P @ u
        c = P.mean(0)
        a, b = c + u * (t.min() - c @ u), c + u * (t.max() - c @ u)
        merged.append((tuple(map(float, a)), tuple(map(float, b))))
    return merged


def describe_line(a, b):
    d = math.hypot(b[0] - a[0], b[1] - a[1])
    th = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])) % 180
    rec = {'from_court': [round(a[0], 3), round(a[1], 3)], 'to_court': [round(b[0], 3), round(b[1], 3)],
           'length_m': round(d, 3), 'angle_deg': round(th, 2)}
    if min(th, 180 - th) < 3:
        rec['across_at_y'] = round((a[1] + b[1]) / 2, 3)
        rec['from_front_wall_m'] = round(COURT[1] - rec['across_at_y'], 3)
    elif abs(th - 90) < 3:
        rec['lengthwise_at_x'] = round((a[0] + b[0]) / 2, 3)
    return rec


def main():
    meta_path = sys.argv[1]
    meta = json.load(open(meta_path))
    d = os.path.dirname(os.path.abspath(meta_path))
    img_path = sys.argv[2] if len(sys.argv) > 2 else os.path.join(d, 'topdown_eevee.png')
    out_path = sys.argv[3] if len(sys.argv) > 3 else os.path.join(d, 'court_layout.json')
    bgr = cv2.imread(img_path)
    if bgr is None:
        raise SystemExit(f'cannot read {img_path}')
    g = Grid(meta)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mats = find_mats(hsv, g)
    segs, _ = find_lines(hsv, g)
    lines = sorted((describe_line(a, b) for a, b in segs), key=lambda r: -r['length_m'])
    json.dump({'image': img_path, 'res_m': g.res, 'court_m': COURT, 'arena_origin_in_court': CENTRE,
               'mats': mats, 'lines': lines}, open(out_path, 'w'), indent=1)
    vis = bgr.copy()
    for r in lines:
        p, q = g.to_px(*r['from_court']), g.to_px(*r['to_court'])
        cv2.line(vis, tuple(map(int, p)), tuple(map(int, q)), (255, 0, 255), 2)
    for name, m in mats.items():
        c = tuple(map(int, g.to_px(*m['centre_court'])))
        cv2.drawMarker(vis, c, (0, 0, 0), cv2.MARKER_CROSS, 30, 3)
        cv2.putText(vis, name, (c[0] + 8, c[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    cv2.imwrite(os.path.join(os.path.dirname(out_path), 'court_layout_check.png'), vis)
    for name, m in mats.items():
        print(f"mat {name:6s} centre court {m['centre_court']}  arena {m['centre_arena']}  size {m['size_m']} m")
    for r in lines:
        where = (f"across, {r['from_front_wall_m']:.3f} m from the front wall" if 'across_at_y' in r else
                 f"lengthwise at x = {r['lengthwise_at_x']:.3f}" if 'lengthwise_at_x' in r else f"at {r['angle_deg']} deg")
        print(f"line {r['length_m']:5.2f} m {where}: {r['from_court']} -> {r['to_court']}")
    print('wrote', out_path)


if __name__ == '__main__':
    main()
