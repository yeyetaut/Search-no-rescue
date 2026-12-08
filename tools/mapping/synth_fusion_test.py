"""Simulated drive for landmark_fusion (8 Dec 2026): EKF + cone and skyline fixes along a route rendered from the
arena scan, with odometry errors, late skyline fixes, and a lost car.

  python3 synth_fusion_test.py route <route.json>                    plan the route (A* on the height map)
  blender -b --factory-startup -P render_view.py -- <glb> <views> <route.json> - <ideal_cones.json>
  python3 synth_fusion_test.py run <views> <route.json> [scenario ...]

Scenarios: clean (start on the truth), start_off (placed 0.8 m / 20 deg off, but sure), kidnap (mid-route the EKF
is knocked 1 m / 30 deg off, unnoticed), jump (the same, but signalled as a ZED jump). Each runs three ways:
dead (odometry only), force (gated fixes; 3 agreeing rejections -> take the fix: the old pose_ekf way), hyps
(the lost monitor + multi-hypothesis recovery). Renders are perfect images: this tests the logic and geometry, not
the camera.
"""
import json, math, os, sys, time
import numpy as np

from sar_mission.skyline import load_heightmap

SPEED, STEP, MIN_R, SUB = 0.3, 0.08, 0.5, 4          # m/s, m per frame, min turn radius, odometry steps per frame
GOALS = [(0.0, -4.2), (2.4, -4.0), (2.4, 1.8), (1.0, 4.2), (-2.4, 4.2), (-2.5, -0.5), (-0.6, -1.4), (0.6, 2.0),
         (-1.0, -3.9), (0.3, -4.2)]


def plan_route(out):
    import cv2, heapq
    hm = load_heightmap()
    occ = (hm.H > 0.03).astype(np.uint8)
    r = int(round(0.32 / hm.res))
    free = cv2.dilate(occ, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) == 0
    ny, nx = free.shape
    cell = lambda p: (int((p[1] - hm.y0) / hm.res), int((p[0] - hm.x0) / hm.res))
    pt = lambda c: (hm.x0 + (c[1] + 0.5) * hm.res, hm.y0 + (c[0] + 0.5) * hm.res)

    def snap(c):
        ys, xs = np.nonzero(free)
        k = np.argmin((ys - c[0]) ** 2 + (xs - c[1]) ** 2)
        return int(ys[k]), int(xs[k])

    def astar(a, b):
        dist, prev, pq = {a: 0.0}, {}, [(0.0, a)]
        while pq:
            _, u = heapq.heappop(pq)
            if u == b:
                break
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    v = (u[0] + dy, u[1] + dx)
                    if (dy or dx) and 0 <= v[0] < ny and 0 <= v[1] < nx and free[v]:
                        nd = dist[u] + math.hypot(dy, dx)
                        if nd < dist.get(v, 1e9):
                            dist[v], prev[v] = nd, u
                            heapq.heappush(pq, (nd + math.hypot(v[0] - b[0], v[1] - b[1]), v))
        path = [b]
        while path[-1] != a:
            path.append(prev[path[-1]])
        return path[::-1]

    cs = [snap(cell(g)) for g in GOALS]
    path = []
    for a, b in zip(cs, cs[1:]):
        path += astar(a, b)[(1 if path else 0):]
    P = np.array([pt(c) for c in path])
    # pure pursuit with a minimum turning radius (the car steers, it can't turn on the spot)
    x, y = P[0]
    yaw = math.atan2(P[5][1] - y, P[5][0] - x)
    k, out_poses = 0, []
    while k < len(P) - 1:
        while k < len(P) - 1 and math.hypot(P[k][0] - x, P[k][1] - y) < 0.35:
            k += 1
        a = math.atan2(P[k][1] - y, P[k][0] - x)
        err = math.atan2(math.sin(a - yaw), math.cos(a - yaw))
        dyaw = max(-STEP / MIN_R, min(STEP / MIN_R, 2 * STEP * math.sin(err) / 0.35))
        yaw += dyaw
        x += STEP * math.cos(yaw)
        y += STEP * math.sin(yaw)
        out_poses.append(dict(name=f'r{len(out_poses):04d}', x=round(x, 4), y=round(y, 4),
                              yaw_deg=round(math.degrees(yaw), 3), t=round(len(out_poses) * STEP / SPEED, 3)))
        if len(out_poses) > 3000:
            break
    clear = min(float(np.min(np.hypot(*(np.array(np.nonzero(occ))[::-1].T * hm.res + [hm.x0, hm.y0] - [p['x'], p['y']]).T)))
                for p in out_poses[::5])
    json.dump(out_poses, open(out, 'w'))
    print(f'route: {len(out_poses)} frames, {len(out_poses) * STEP:.1f} m, {out_poses[-1]["t"]:.0f} s; '
          f'closest approach to an obstacle or wall {clear:.2f} m -> {out}')


def run(views, route_file, scenarios):
    import cv2
    from sar_mission.cone_landmarks import (DEFAULT_CONES, cone_ok, detect_cones, localise_from_cones, match_cones,
                                            pose_from_cones)
    from sar_mission.depth_scan import FloorPlane
    from sar_mission.landmark_fusion import Fix, LandmarkFusion, LostParams, compose, relative
    from sar_mission.pose_ekf import X, Y, YAW, PoseEKF, wrap
    from sar_mission.skyline import add_boards, expected, inlier_fraction, observe, score, search, skyline_ok

    route = json.load(open(route_file))
    cam = json.load(open(os.path.join(views, 'cam.json')))
    K = [cam['fx'], 0, cam['cx'], 0, cam['fx'], cam['cy'], 0, 0, 1]
    th = math.radians(cam['pitch_up_deg'])
    floor = FloorPlane(np.array([0, -math.cos(th), math.sin(th)]), cam['height'])
    hm = load_heightmap()
    cones = DEFAULT_CONES
    # per-frame observations (cached: they don't depend on the filter)
    cache = os.path.join(views, 'obs_cache.npz')
    t0 = time.time()
    sightings, skyobs = [], []
    for p in route:
        img = cv2.imread(os.path.join(views, p['name'] + '.png'))
        sightings.append([q for q in detect_cones(img, K, floor) if cone_ok(q)[0]])
        skyobs.append(observe(img, K, floor))
    truth = np.array([(p['x'], p['y'], math.radians(p['yaw_deg'])) for p in route])
    T = np.array([p['t'] for p in route])
    sky_at_truth = np.array([float(score(o, *expected(hm, truth[i:i + 1], o.bearing, K, floor))[0])
                             for i, o in enumerate(skyobs)])
    print(f'{len(route)} frames observed in {time.time() - t0:.0f} s; clean cones: 0 in '
          f'{sum(len(s) == 0 for s in sightings)}, 1 in {sum(len(s) == 1 for s in sightings)}, 2+ in '
          f'{sum(len(s) >= 2 for s in sightings)}; skyline mismatch at the true pose: median '
          f'{np.median(sky_at_truth):.1f} px, p90 {np.percentile(sky_at_truth, 90):.1f}, max {sky_at_truth.max():.1f}')

    # LEARN=standees.json: the standees become boards in the skyline map once 'seen' (truth within 2.5 m and 40 deg of
    # the view), placed with the registry's typical errors (BOARD_POS_SD m, BOARD_YAW_SD deg) at the guessed size
    # (BOARD_W x BOARD_H), as mission_node.standee_boards() does from the recognised posters
    learn = json.load(open(os.environ['LEARN'])) if os.environ.get('LEARN') else []
    pos_sd, yaw_sd = float(os.environ.get('BOARD_POS_SD', 0.1)), math.radians(float(os.environ.get('BOARD_YAW_SD', 15)))
    bw, bh = float(os.environ.get('BOARD_W', 0.6)), float(os.environ.get('BOARD_H', 1.5))

    def one(scenario, mode, seed=0):
        rng = np.random.default_rng(seed)
        brng = np.random.default_rng(100 + seed)
        noisy = [(sx + brng.normal(0, pos_sd), sy + brng.normal(0, pos_sd),
                  math.radians(syaw) + math.pi / 2 + brng.normal(0, yaw_sd)) for sx, sy, _, _, syaw, _ in learn]
        known, hm_cur = set(), [hm]
        scenario, _, at = scenario.partition('@')
        start = tuple(truth[0])
        if scenario == 'start_off':
            start = (start[0] + 0.8 * math.cos(1.0), start[1] + 0.8 * math.sin(1.0), start[2] + math.radians(20))
        e = PoseEKF()
        e.init(start, 0.0)
        e.P[X, X] = e.P[Y, Y] = 0.05 ** 2
        e.P[YAW, YAW] = math.radians(2) ** 2
        F = LandmarkFusion(e, LostParams(recover='force' if mode == 'force' else 'hyps'))
        bias = math.radians(0.4) * rng.choice([-1, 1])
        kid = int(at) if at else len(route) // 2
        pending = []                                     # skyline results waiting for their 1.5 s
        errs, states = [], []
        last_sky = -99.0
        for i in range(len(route)):
            t = T[i]
            if i:
                d = relative(tuple(truth[i - 1]), tuple(truth[i]))
                dt = (T[i] - T[i - 1]) / SUB
                for k in range(SUB):
                    ts = T[i - 1] + (k + 1) * dt
                    vx = d[0] / (dt * SUB) * 0.88 + rng.normal(0, 0.01)        # the ZED reads ~12 % short
                    vy = d[1] / (dt * SUB) * 0.88 + rng.normal(0, 0.01)
                    w = d[2] / (dt * SUB)
                    gz = w * 1.01 + bias + rng.normal(0, 0.02)
                    wz = w + rng.normal(0, 0.05)
                    F.motion(lambda f, ts=ts, vx=vx, vy=vy, gz=gz, wz=wz: (f.predict(ts), f.update_gyro(gz, 3),
                                                                            f.update_odom(vx, vy, wz, ts)))
            if scenario in ('kidnap', 'jump') and i == kid:
                for f in F.ekfs():
                    f.s[X] += 1.0 * math.cos(2.0)
                    f.s[Y] += 1.0 * math.sin(2.0)
                    f.s[YAW] = wrap(f.s[YAW] + math.radians(30))
                if scenario == 'jump' and mode != 'dead':
                    F.event('ZED tracking jump', t)
            F.tick(t)
            for k, (sx, sy, _, _, _, _) in enumerate(learn):
                d = math.hypot(sx - truth[i][0], sy - truth[i][1])
                a = abs(wrap(math.atan2(sy - truth[i][1], sx - truth[i][0]) - truth[i][2]))
                if k not in known and d < 2.5 and a < math.radians(40):
                    known.add(k)
                    hm_cur[0] = add_boards(hm, [(*noisy[j], bw, bh) for j in sorted(known)])
            if mode != 'dead':
                # cones: fast, every frame, no delay
                ss = sightings[i]
                priors = [F.pose()] + ([h.ekf.pose for h in F.hyps] if F.lost else [])
                if len(ss) >= 2:
                    fits = []
                    for pr in priors:
                        r = localise_from_cones(ss, cones, pr)
                        if r and not any(math.dist(r[:2], q[:2]) < 0.1 for q in fits):
                            fits.append(tuple(r[:3]))
                    if fits:
                        F.fix(Fix(t, 'cones', fits), t)
                elif len(ss) == 1:
                    if F.lost:                           # any of the 4 cones, at the best hypothesis' heading
                        yaw = F.pose()[2]
                        c = [pose_from_cones([(ss[0], n, xy)], yaw)[:3] for n, xy in cones.items()]
                        F.fix(Fix(t, 'cone', c), t)
                    else:                                # ok or unsure: match within the EKF's own spread
                        m = match_cones(ss, F.pose(), cones, pos_sd=max(0.3, F.ekf.std()[0]))
                        if m:
                            F.fix(Fix(t, 'cone', [pose_from_cones(m, F.pose()[2])[:3]]), t)
                # skyline: one image every 1.5 s, its result 1.5 s later (Jetson)
                if t - last_sky >= 1.5:
                    last_sky = t
                    obs = skyobs[i]
                    seeds = [F.pose()] + ([h.ekf.pose for h in sorted(F.hyps, key=lambda h: -h.logw)[:3]]
                                          if F.lost else [])
                    found = []
                    for sd in seeds:
                        r = search(hm_cur[0], obs, sd, K, floor)
                        if skyline_ok(r)[0] and not any(math.dist((r['x'], r['y']), q[:2]) < 0.1 for q in found):
                            found.append((r['x'], r['y'], r['yaw']))
                    then_main = F.pose()
                    pending.append((t + 1.5, t, obs, found, then_main))
                while pending and pending[0][0] <= t + 1e-9:
                    _, t_img, obs, found, _ = pending.pop(0)
                    then = F.hist.at(t_img)
                    if found:
                        F.fix(Fix(t_img, 'skyline', found), t)
                    if then is not None and obs.n_valid >= 30:
                        back = relative(F.hist.q[-1][1], then)          # now -> image time, by the odometry
                        def scorer(P, obs=obs, back=back, hmc=hm_cur[0]):
                            Pt = np.array([compose(tuple(q), back) for q in P])
                            return inlier_fraction(obs, *expected(hmc, Pt, obs.bearing, K, floor))
                        F.skyline_mismatch(scorer, t)
            p = F.pose()
            errs.append((math.dist(p[:2], truth[i][:2]), abs(math.degrees(wrap(p[2] - truth[i][2])))))
            states.append(F.state())
        E = np.array(errs)
        json.dump(dict(err=E[:, 0].tolist(), state=states, t=T.tolist()), open(os.path.join(views, f'trace_{scenario}_{mode}.json'), 'w'))
        k0 = kid if scenario in ('kidnap', 'jump') else 0
        after = E[k0:, 0]
        rec = next((j for j in range(len(after)) if (after[j:j + 8] < 0.3).all()), None)
        return dict(med=np.median(E[:, 0]), p90=np.percentile(E[:, 0], 90), mx=E[:, 0].max(),
                    yaw_med=np.median(E[:, 1]), bad=(E[:, 0] > 0.3).mean(),
                    rec=None if rec is None else (T[k0 + rec] - T[k0]), stats=F.stats, log=F.log,
                    lost_frac=np.mean([s == 'lost' for s in states]))

    seeds = [int(v) for v in os.environ.get('SEEDS', '0').split(',')]
    if len(seeds) > 1:                                   # summary over seeds x scenarios
        print(f'\n{len(seeds)} seeds; median over runs of: median error, % of time > 30 cm, recovery time')
        for mode in ('force', 'hyps'):
            rows = [one(sc, mode, sd) for sc in scenarios for sd in seeds]
            recs = [r['rec'] for r in rows]
            print(f'{mode:6s} median err {np.median([r["med"] for r in rows])*100:4.0f} cm, >30 cm '
                  f'{np.median([r["bad"] for r in rows])*100:3.0f} % (worst run {max(r["bad"] for r in rows)*100:.0f} %), '
                  f'recovered in {sum(x is not None for x in recs)}/{len(recs)} runs, recovery median '
                  f'{np.median([x for x in recs if x is not None]) if any(x is not None for x in recs) else float("nan"):.0f} s, '
                  f'worst {max((x for x in recs if x is not None), default=float("nan")):.0f} s')
        return
    print(f'\n{"scenario":10s} {"mode":6s} {"median":>7s} {"p90":>6s} {"max":>6s} {"head":>5s} {">30cm":>6s} '
          f'{"recover":>8s}  lost/recovered/fixes ok/gated')
    for sc in scenarios:
        for mode in ('dead', 'force', 'hyps'):
            r = one(sc, mode)
            rec = '-' if sc == 'clean' else ('never' if r['rec'] is None else f"{r['rec']:.0f} s")
            st = r['stats']
            print(f'{sc:10s} {mode:6s} {r["med"]*100:6.0f}cm {r["p90"]*100:5.0f}cm {r["mx"]*100:5.0f}cm '
                  f'{r["yaw_med"]:4.1f}° {r["bad"]*100:5.0f}% {rec:>8s}  {st["lost"]}/{st["recovered"]}/'
                  f'{st["accepted"]}/{st["gated"]}')
            if mode == 'hyps' and r['log']:
                print('           ', ' | '.join(r['log'][:6]))


if __name__ == '__main__':
    if sys.argv[1] == 'route':
        plan_route(sys.argv[2])
    else:
        run(sys.argv[2], sys.argv[3], sys.argv[4:] or ['clean', 'start_off', 'kidnap', 'jump'])
