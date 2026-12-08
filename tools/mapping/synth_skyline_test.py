"""synth_skyline_test.py <views_dir> <poses.json> [n]: score the skyline fix on rendered views (render_view.py) (8 Dec).
Each view: observe -> search from a prior 0.35 m and 6 deg off the truth -> error vs the truth, skyline_ok verdict."""
import json, math, os, sys, time
import cv2, numpy as np
from sar_mission.depth_scan import FloorPlane
from sar_mission.skyline import load_heightmap, observe, search, skyline_ok

views, poses_file = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 10 ** 6
cam = json.load(open(os.path.join(views, 'cam.json')))
K = [cam['fx'], 0, cam['cx'], 0, cam['fx'], cam['cy'], 0, 0, 1]
th, ro = math.radians(cam['pitch_up_deg']), math.radians(cam.get('roll_deg', 0.0))
floor = FloorPlane(np.array([math.sin(ro) * math.cos(th), -math.cos(ro) * math.cos(th), math.sin(th)]), cam['height'])
hm = load_heightmap()
rng = np.random.default_rng(0)
rows, times = [], []
for p in json.load(open(poses_file))[:n]:
    img = cv2.imread(os.path.join(views, p['name'] + '.png'))
    x, y, yaw = p['x'], p['y'], math.radians(p['yaw_deg'])
    a = rng.uniform(0, 2 * math.pi)
    prior = (x + 0.35 * math.cos(a), y + 0.35 * math.sin(a), yaw + math.radians(6) * rng.choice([-1, 1]))
    t = time.time()
    obs = observe(img, K, floor)
    r = search(hm, obs, prior, K, floor)
    times.append(time.time() - t)
    ok, why = skyline_ok(r)
    e = math.hypot(r['x'] - x, r['y'] - y) if r else float('nan')
    ed = abs(math.degrees(math.atan2(math.sin(r['yaw'] - yaw), math.cos(r['yaw'] - yaw)))) if r else float('nan')
    rows.append((p['name'], ok, e, ed, r['score'] if r else float('nan'), r['runner_up'] if r else float('nan'), obs.n_valid, why))
E = np.array([(r[2], r[3]) for r in rows]); okm = np.array([r[1] for r in rows])
print(f'{len(rows)} views, {np.median(times):.2f} s per search on this machine')
print(f'all views: position error median {np.nanmedian(E[:, 0])*100:.0f} cm, p90 {np.nanpercentile(E[:, 0], 90)*100:.0f} cm; heading median {np.nanmedian(E[:, 1]):.1f} deg')
if okm.any():
    print(f'passed skyline_ok: {okm.sum()} ({okm.mean()*100:.0f} %): position median {np.median(E[okm, 0])*100:.0f} cm, p90 {np.percentile(E[okm, 0], 90)*100:.0f} cm, worst {E[okm, 0].max()*100:.0f} cm; heading median {np.median(E[okm, 1]):.1f}, worst {E[okm, 1].max():.1f} deg')
    bad = [r for r in rows if r[1] and r[2] > 0.25]
    print(f'passed but > 25 cm off: {len(bad)}', [(r[0], round(r[2], 2), round(r[4], 1), round(r[5], 1)) for r in bad[:8]])
from collections import Counter
print('rejected because:', Counter(r[7].split(':')[0].split(' (')[0][:26] for r in rows if not r[1]).most_common(5))
json.dump(rows, open(os.path.join(views, 'skyline_results.json'), 'w'))
