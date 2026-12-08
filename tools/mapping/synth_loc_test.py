"""synth_loc_test.py <views_dir> <poses.json> [cones.json]: score the cone localisation on rendered views (8 Dec).

render_view.py renders the ZED's view at known arena poses; this runs sar_mission.cone_landmarks on each render and
compares with the truth:
  - each clean cone sighting -> distance error to the true cone (in the car frame)
  - 2+ clean cones: localise_from_cones from a prior 0.8 m and 15 deg off -> position / heading error
  - 1 clean cone:  match_cones + pose_from_cones from a prior 0.3 m off, heading 3 deg off -> position error
Prints a summary and writes results.json beside the views.
"""
import json
import math
import os
import sys

import cv2
import numpy as np

from sar_mission.cone_landmarks import (DEFAULT_CONES, cone_ok, detect_cones, load_cones, localise_from_cones,
                                        match_cones, pose_from_cones)
from sar_mission.depth_scan import FloorPlane


def main():
    views, poses_file = sys.argv[1], sys.argv[2]
    cones = load_cones(sys.argv[3]) if len(sys.argv) > 3 else DEFAULT_CONES
    cam = json.load(open(os.path.join(views, 'cam.json')))
    K = [cam['fx'], 0, cam['cx'], 0, cam['fx'], cam['cy'], 0, 0, 1]
    th, ro = math.radians(cam['pitch_up_deg']), math.radians(cam.get('roll_deg', 0.0))
    floor = FloorPlane(np.array([math.sin(ro) * math.cos(th), -math.cos(ro) * math.cos(th), math.sin(th)]),
                       cam['height'])
    rng = np.random.default_rng(0)
    res, range_err, two, one = [], [], [], []
    for p in json.load(open(poses_file)):
        img = cv2.imread(os.path.join(views, p['name'] + '.png'))
        x, y, yaw = p['x'], p['y'], math.radians(p['yaw_deg'])
        c, s = math.cos(yaw), math.sin(yaw)
        truth_car = {n: (c * (cx - x) + s * (cy - y), -s * (cx - x) + c * (cy - y)) for n, (cx, cy) in cones.items()}
        ss = detect_cones(img, K, floor)
        good = [q for q in ss if cone_ok(q)[0]]
        for q in good:
            n, (tf, tl) = min(truth_car.items(), key=lambda kv: math.hypot(kv[1][0] - q.fwd, kv[1][1] - q.left))
            range_err.append((math.hypot(tf - q.fwd, tl - q.left), math.hypot(tf, tl), n))
        out = {'name': p['name'], 'truth': [x, y, p['yaw_deg']], 'detected': len(ss), 'clean': len(good)}
        a = rng.uniform(0, 2 * math.pi)
        if len(good) >= 2:
            prior = (x + 0.8 * math.cos(a), y + 0.8 * math.sin(a), yaw + math.radians(15) * rng.choice([-1, 1]))
            r = localise_from_cones(good, cones, prior)
            if r:
                ex, ey, eyaw, rms, m = r
                out.update(kind='two', err_m=math.hypot(ex - x, ey - y),
                           err_deg=abs(math.degrees(math.atan2(math.sin(eyaw - yaw), math.cos(eyaw - yaw)))),
                           cones=[n for _, n, _ in m])
                two.append(out)
            else:
                out.update(kind='two', err_m=None)
                two.append(out)
        elif len(good) == 1:
            prior = (x + 0.3 * math.cos(a), y + 0.3 * math.sin(a), yaw + math.radians(3))
            m = match_cones(good, prior, cones, pos_sd=0.3)
            if m:
                ex, ey, _, _, _ = pose_from_cones(m, prior[2])
                out.update(kind='one', err_m=math.hypot(ex - x, ey - y), cones=[m[0][1]])
            else:
                out.update(kind='one', err_m=None)
            one.append(out)
        res.append(out)
    json.dump(res, open(os.path.join(views, 'results.json'), 'w'), indent=1)
    n = len(res)
    print(f'{n} views: a cone detected in {sum(r["detected"] > 0 for r in res)}, a clean cone in '
          f'{sum(r["clean"] > 0 for r in res)}, 2+ clean in {sum(r["clean"] >= 2 for r in res)}')
    if range_err:
        e = np.array([r[0] for r in range_err]); d = np.array([r[1] for r in range_err])
        print(f'clean sightings: {len(e)}; position error of the cone: median {np.median(e)*100:.0f} cm, '
              f'p90 {np.percentile(e, 90)*100:.0f} cm (ranges {d.min():.1f}-{d.max():.1f} m); '
              f'<2 m: median {np.median(e[d < 2])*100 if (d < 2).any() else float("nan"):.0f} cm, '
              f'>=2 m: median {np.median(e[d >= 2])*100 if (d >= 2).any() else float("nan"):.0f} cm')
    for lab, L in (('2+ cones (prior 0.8 m, 15 deg off)', two), ('1 cone (prior 0.3 m, 3 deg off)', one)):
        ok = [r for r in L if r.get('err_m') is not None]
        if not L:
            continue
        em = np.array([r['err_m'] for r in ok]) if ok else np.array([np.nan])
        extra = ''
        if ok and 'err_deg' in ok[0]:
            ed = np.array([r['err_deg'] for r in ok])
            extra = f', heading median {np.median(ed):.1f} deg, worst {ed.max():.1f} deg'
        print(f'{lab}: {len(L)} views, fix in {len(ok)}; position error median {np.nanmedian(em)*100:.0f} cm, '
              f'p90 {np.nanpercentile(em, 90)*100:.0f} cm, worst {np.nanmax(em)*100:.0f} cm{extra}')
        bad = [r for r in ok if r['err_m'] > 0.5]
        for r in bad[:6]:
            print('   >0.5 m:', r)


if __name__ == '__main__':
    main()
