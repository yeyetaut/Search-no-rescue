#!/usr/bin/env python3
"""Numbers from a localisation test session (9 Dec 2026).

loc_viz records the test (launch viz:=true, on in ~/maps/start_loc_test.sh) to ~/maps/loc_sessions/<time>/:
session.jsonl + frames/. Pull it with tools/mapping/pull_session.sh <car-ip>, then:

  python3 tools/mapping/loc_report.py <session dir> [--expected posters_expected.json] [--skyline [--draw]]

Prints: time in each fusion state and every LOST (how long, how it ended); per landmark kind how many fixes came
in, what became of them and how far they were from the EKF; the fused pose vs AMCL; the skyline 'am I lost'
check; poster targets vs the expected positions. Writes <session>/report.png (map + timeline) if matplotlib is
there. --skyline replays the skyline on the saved frames at the fused pose (how well real frames match the map);
--draw also writes <session>/skyline/<frame>.jpg with the observed (green) and expected (red) skyline.
"""
import argparse
import json
import math
import os
import sys
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'sar_mission'))


def load(session):
    recs = []
    with open(os.path.join(session, 'session.jsonl')) as f:
        for line in f:
            try:
                recs.append(json.loads(line))
            except ValueError:
                pass                                  # a line cut off when the recorder was killed
    return recs


def pct(a, q):
    return float(np.percentile(a, q)) if len(a) else float('nan')


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def states_section(recs, out):
    st = [r for r in recs if r['type'] == 'state']
    if len(st) < 2:
        out.append('No fusion states recorded (was the mission node running with landmarks on?)')
        return st
    dur = st[-1]['wall'] - st[0]['wall']
    tally = Counter()
    for a, b in zip(st, st[1:]):
        tally[a['state']] += min(b['wall'] - a['wall'], 2.0)      # a gap (node restart) doesn't count
    out.append(f"Session {dur / 60:.1f} min, {len(st)} fusion states. Time "
               + ', '.join(f'{k} {v / max(dur, 1e-6):.0%}' for k, v in tally.most_common()))
    std = np.array([r['std'] for r in st])
    out.append(f'EKF position sd: median {np.median(std) * 100:.0f} cm, p90 {pct(std, 90) * 100:.0f} cm')
    # LOST episodes
    events = [r for r in recs if r['type'] == 'result' and r.get('what') == 'event']
    eps, start = [], None
    for r in st:
        if r['state'] == 'lost' and start is None:
            start = r['wall']
        elif r['state'] != 'lost' and start is not None:
            eps.append((start, r['wall']))
            start = None
    if start is not None:
        eps.append((start, None))
    out.append(f'LOST {len(eps)} time(s)' + (':' if eps else ''))
    t0 = st[0]['wall']
    for a, b in eps:
        why = [e['text'] for e in events if a - 1 <= e['wall'] <= a + 1]
        how = [e['text'] for e in events if b is not None and b - 1.5 <= e['wall'] <= b + 1]
        out.append(f'  at {a - t0:6.0f} s for {"(still lost at the end)" if b is None else f"{b - a:.0f} s"}'
                   f'{": " + why[0] if why else ""}{" -> " + how[-1] if how else ""}')
    return st


def fixes_section(recs, out):
    sent = Counter(r.get('kind', '?') for r in recs if r['type'] == 'fix')
    res = [r for r in recs if r['type'] == 'result' and r.get('what') == 'fix']
    by = defaultdict(list)
    for r in res:
        by[r['kind']].append(r)
    out.append('')
    out.append('Fixes (from zone_fix + AMCL) and what the fusion did with them:')
    out.append(f"  {'kind':8s} {'sent':>5s} {'used':>5s}  outcomes{'':22s} {'off EKF: median':>15s} {'p90':>6s}"
               f" {'age':>6s}")
    for kind in sorted(set(sent) | set(by)):
        rs = by.get(kind, [])
        oc = Counter(r['res'] for r in rs)
        off = []
        for r in rs:
            b = r['before']
            off.append(min(math.dist(b[:2], p[:2]) for p in r['poses']) if r['poses'] else float('nan'))
        age = [r['t'] - r['t_img'] for r in rs]
        used = oc.get('accepted', 0)
        out.append(f"  {kind:8s} {sent.get(kind, len(rs)):5d} {used:5d}  "
                   f"{', '.join(f'{k} {v}' for k, v in oc.most_common()):30s} "
                   f"{np.nanmedian(off) * 100 if off else float('nan'):13.0f} cm {pct(off, 90) * 100:4.0f} cm"
                   f" {np.median(age) if age else float('nan'):5.1f}s")
        if len(rs) >= 5 and used / len(rs) < 0.5 and kind != 'amcl':
            out.append(f'    ^ most {kind} fixes were not used: they disagree with the EKF '
                       f'(calibration? wrong landmark positions?) - look at the frames')
    resets = [r for r in recs if r['type'] == 'result' and r.get('what') == 'amcl_reset']
    out.append(f'AMCL reset from the EKF: {len(resets)} time(s)')


def amcl_section(st, recs, out):
    """Fused pose vs AMCL, each /amcl_pose message against the fused pose at that message's own time. (The 'amcl'
    copied into the state records is the LAST message, which AMCL publishes only after the car has moved or turned
    enough, sometimes 6-12 s apart while turning. 9 Dec loc test: position p90 59 cm that way, 34 cm at the
    updates; the heading gap is real either way, p90 25 deg.)"""
    am = [r for r in recs if r['type'] == 'amcl' and r.get('stamp')]
    ts = np.array([float(r['t']) for r in st])
    d, dy = [], []
    for r in am:
        k = int(np.searchsorted(ts, float(r['stamp'])))
        if k == 0 or k >= len(ts) or ts[k] - ts[k - 1] > 1.5:
            continue
        p = st[k - 1]['pose'] if float(r['stamp']) - ts[k - 1] < ts[k] - float(r['stamp']) else st[k]['pose']
        d.append(math.dist(p[:2], r['pose'][:2]))
        dy.append(abs(math.degrees(wrap(p[2] - r['pose'][2]))))
    if not d:
        out.append('No AMCL poses recorded')
        return
    d = np.array(d)
    out.append(f'Fused pose vs AMCL (at each of {len(d)} AMCL updates): median {np.median(d) * 100:.0f} cm, p90 '
               f'{pct(d, 90) * 100:.0f} cm, max {d.max() * 100:.0f} cm; > 0.5 m {np.mean(d > 0.5):.0%} of them; heading '
               f'median {np.median(dy):.1f} deg, p90 {pct(dy, 90):.1f} deg')


def skyline_checks(recs, out):
    sc = [r for r in recs if r['type'] == 'result' and r.get('what') == 'skyline_check']
    if not sc:
        return
    fr = np.array([r['frac'] for r in sc if r.get('frac') is not None and np.isfinite(r['frac'])])
    oc = Counter(r['res'] for r in sc)
    out.append(f"Skyline 'am I lost' check: {len(sc)} checks ({', '.join(f'{k} {v}' for k, v in oc.most_common())});"
               f" columns matching at the fused pose: median {np.median(fr) if len(fr) else float('nan'):.2f}, "
               f"p10 {pct(fr, 10):.2f} (renders: 0.40 at the true pose, ~0.05 at 1 m off; < 0.15 three times = LOST)")


def posters_section(recs, expected, out):
    dets = [r for r in recs if r['type'] == 'det']
    n = Counter(d['label'] for r in dets for d in r.get('dets', []))
    notes = Counter(d.get('note', '') or 'added' for r in dets for d in r.get('dets', []))
    out.append('')
    out.append(f"Posters: {len(dets)} frames with posters, {sum(n.values())} detections "
               f"({', '.join(f'{k} {v}' for k, v in n.most_common())}); "
               f"{', '.join(f'{k}: {v}' for k, v in notes.most_common())}")
    tg = [r for r in recs if r['type'] == 'targets']
    targets = tg[-1]['targets'] if tg else []
    from sar_mission.loc_viz import nearest_target, target_xy
    for t in targets:
        x, y = target_xy(t)
        out.append(f"  target {t.get('id')}: {t.get('class')} at ({x:+.2f}, {y:+.2f}), {t.get('observations')} sightings")
    if expected:
        errs = []
        out.append('Expected posters vs targets (same class, nearest):')
        for e in expected:
            nt = nearest_target(e, targets)
            if nt is None:
                out.append(f"  {e.get('class')} at ({e['x']:+.2f}, {e['y']:+.2f}) {e.get('name', '')}: NOT FOUND")
            else:
                errs.append(nt[1])
                out.append(f"  {e.get('class')} at ({e['x']:+.2f}, {e['y']:+.2f}) {e.get('name', '')}: target "
                           f"{nt[0].get('id')} {nt[1] * 100:.0f} cm away")
        if errs:
            out.append(f'  found {len(errs)}/{len(expected)}, error median {np.median(errs) * 100:.0f} cm, max '
                       f'{max(errs) * 100:.0f} cm (answers within 0.5 m score)')
    return targets


def skyline_replay(session, recs, draw, out):
    import cv2
    from sar_mission.landmark_fusion import obs_from_json
    from sar_mission.skyline import expected, inlier_fraction, load_heightmap, observe, search, skyline_ok
    sk = [r for r in recs if r['type'] == 'skyobs']
    if not sk:
        out.append('Skyline replay: no skyline observations recorded (K / floor unknown)')
        return
    _, _, K, floor = obs_from_json(json.dumps({k: v for k, v in sk[-1].items() if k not in ('type', 'wall')}))
    hm = load_heightmap()
    frames = [r for r in recs if r['type'] == 'frame' and r.get('ekf')]
    if draw:
        os.makedirs(os.path.join(session, 'skyline'), exist_ok=True)
    fr, offs, oks, why = [], [], 0, Counter()
    for r in frames:
        img = cv2.imread(os.path.join(session, 'frames', r['file']))
        if img is None:
            continue
        obs = observe(img, K, floor)
        P = np.array([r['ekf']['pose']])
        up, row = expected(hm, P, obs.bearing, K, floor)
        f = float(inlier_fraction(obs, up, row)[0])
        fr.append(f)
        res = search(hm, obs, tuple(r['ekf']['pose']), K, floor)
        ok, w = skyline_ok(res)
        if ok:
            oks += 1
            offs.append(math.dist((res['x'], res['y']), r['ekf']['pose'][:2]))
        else:
            why[w.split(' (')[0].split(':')[0]] += 1
        if draw:
            v = img.copy()
            for u, ro, eu, er in zip(obs.u, obs.row, up[0], row[0]):
                if np.isfinite(er):
                    cv2.circle(v, (int(u), int(er)), 3, (0, 0, 255), -1)
                if np.isfinite(ro):
                    cv2.circle(v, (int(u), int(ro)), 2, (0, 255, 0), -1)
            cv2.putText(v, f"{f:.0%} match, {r['ekf']['state']}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (255, 255, 255), 2)
            cv2.imwrite(os.path.join(session, 'skyline', r['file']), v)
    fr = np.array([x for x in fr if np.isfinite(x)])
    out.append(f'Skyline replay on {len(frames)} saved frames at the fused pose: columns matching median '
               f'{np.median(fr) if len(fr) else float("nan"):.2f}, p10 {pct(fr, 10):.2f}; a search would give a fix on '
               f'{oks} ({oks / max(len(frames), 1):.0%})' + (f', {np.median(offs) * 100:.0f} cm from the fused pose '
                                                            f'(median)' if offs else '')
               + (f"; refused: {', '.join(f'{k} {v}' for k, v in why.most_common(4))}" if why else ''))
    if draw:
        out.append(f'  frames with the observed (green) / expected (red) skyline: {os.path.join(session, "skyline")}')


def plot(session, st, recs, targets, expected):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    fig, (ax, at) = plt.subplots(1, 2, figsize=(15, 8), gridspec_kw={'width_ratios': [1, 1.6]})
    W, L = 6.38, 9.72
    ax.plot([-W / 2, W / 2, W / 2, -W / 2, -W / 2], [-L / 2, -L / 2, L / 2, L / 2, -L / 2], 'k-', lw=1)
    e = np.array([r['pose'][:2] for r in st])
    a = np.array([r['amcl'][:2] for r in st if r.get('amcl')])
    if len(a):
        ax.plot(a[:, 0], a[:, 1], '-', color='tab:orange', lw=1, label='AMCL')
    ax.plot(e[:, 0], e[:, 1], '-', color='tab:green', lw=1.5, label='fused (EKF)')
    lost = np.array([r['pose'][:2] for r in st if r['state'] == 'lost'])
    if len(lost):
        ax.plot(lost[:, 0], lost[:, 1], 'r.', ms=4, label='while LOST')
    marks = {'accepted': ('o', 'tab:blue'), 'gated': ('x', 'tab:red')}
    for r in recs:
        if r['type'] == 'result' and r.get('what') == 'fix' and r.get('kind') != 'amcl' and r.get('poses'):
            m, c = marks.get(r.get('res'), ('.', 'grey'))
            p = r['poses'][0]
            ax.plot(p[0], p[1], m, color=c, ms=3, alpha=0.5)
    for t in targets:
        x, y = (t.get('map_x') or t['x'], t.get('map_y') or t['y'])
        ax.text(x, y, str(t.get('class', '?'))[0], color='purple', fontsize=10, ha='center', va='center',
                bbox=dict(boxstyle='circle', fc='white', ec='purple'))
    for x in expected:
        ax.plot(x['x'], x['y'], 's', mfc='none', mec='purple', ms=12)
    ax.set_aspect('equal')
    ax.set_title('map (dots: landmark fixes, o used / x rejected; squares: expected posters)', fontsize=9)
    ax.legend(fontsize=8, loc='lower left')
    t0 = st[0]['wall']
    tt = np.array([r['wall'] - t0 for r in st])
    at.plot(tt, [r['std'] * 100 for r in st], color='tab:green', label='EKF sd (cm)')
    d = [(r['wall'] - t0, math.dist(r['pose'][:2], r['amcl'][:2]) * 100) for r in st if r.get('amcl')]
    if d:
        at.plot(*zip(*d), color='tab:orange', label='|fused - AMCL| (cm)')
    for r in st:
        if r['state'] == 'lost':
            at.axvspan(r['wall'] - t0 - 0.25, r['wall'] - t0 + 0.25, color='red', alpha=0.15, lw=0)
    ys = {'accepted': -8, 'gated': -16}
    for r in recs:
        if r['type'] == 'result' and r.get('what') == 'fix' and r.get('kind') != 'amcl':
            at.plot(r['wall'] - t0, ys.get(r['res'], -24), marks.get(r['res'], ('.', 'grey'))[0],
                    color=marks.get(r['res'], ('.', 'grey'))[1], ms=4)
    at.set_ylim(-30, 150)
    at.set_xlabel('s')
    at.set_title('timeline (red bands: LOST; marks below 0: fixes used / rejected / other)', fontsize=9)
    at.legend(fontsize=8)
    at.grid(alpha=0.3)
    fig.tight_layout()
    path = os.path.join(session, 'report.png')
    fig.savefig(path, dpi=90)
    return path


def report(session, expected_file='', replay=False, draw=False, out_png=True):
    recs = load(session)
    from sar_mission.loc_viz import load_expected
    exp_path = expected_file or os.path.join(session, 'posters_expected.json')
    expected = load_expected(exp_path) if os.path.exists(exp_path) else []
    out = []
    st = states_section(recs, out)
    if len(st) >= 2:
        amcl_section(st, recs, out)
    fixes_section(recs, out)
    skyline_checks(recs, out)
    targets = posters_section(recs, expected, out) or []
    if replay:
        skyline_replay(session, recs, draw, out)
    if out_png and len(st) >= 2:
        p = plot(session, st, recs, targets, expected)
        if p:
            out.append(f'\nPicture: {p}')
    return '\n'.join(out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('session')
    ap.add_argument('--expected', default='')
    ap.add_argument('--skyline', action='store_true', help='replay the skyline on the saved frames')
    ap.add_argument('--draw', action='store_true', help='with --skyline: write annotated frames')
    a = ap.parse_args()
    print(report(a.session, a.expected, a.skyline, a.draw))
