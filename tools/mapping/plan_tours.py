#!/usr/bin/env python3
"""Turning-radius-aware coverage-tour planner for the RC car (Ackermann, forward + reverse) (10 Dec 2026).

  python3 tools/mapping/plan_tours.py --in ~/Downloads/smooth_tours.yaml --map ../maps/court_ply.yaml \
      --out tools/car/smooth_tours_r14.yaml --png tools/car/smooth_tours_r14.png
  python3 tools/mapping/plan_tours.py --check tools/car/smooth_tours_r14.yaml --map ../maps/court_ply.yaml

Re-plans every tour of an existing smooth_tours.yaml (same stop order, same start pose = first path point) with
Hybrid A* in (x, y, heading): arcs of radius R left / straight / right, forward and reverse, 0.1 m x 5 deg bins,
plus Dubins analytic expansion (forward, or the whole tail in reverse) to the stop. Cost = forward m + 1.5 x reverse m
+ 1.0 per direction switch (no rear camera, so forward is preferred). Goal per stop: within --goal-tol of the stop,
heading inside the viewpoint's window (the tour's own stop heading preferred). Leg by leg from the achieved pose.
Collision: the path point is the CAMERA; the car body is a rectangle --front 0.10 m ahead, --rear 0.30 m behind,
+-0.15 m sideways, kept >= --margin (0.12 m) from obstacles at every 0.05 m sample, forward and reverse. A leg that
fails is retried at margin 0.08 then 0.05. A stop with no free pose within --goal-tol at the lowest margin is moved
to the nearest free point within 0.5 m (reported).

Frames: tours in the court-corner frame (origin bottom-left corner, x right 0..6.38, y up 0..9.72, 0 deg = +x, CCW).
The map yaml is in the arena-centred frame: corner = arena + (3.19, 4.86). Outside the court counts as occupied.
Path points [x, y, heading_deg, dir]: dir = direction driven to REACH that point (1 fwd, -1 rev); point 0 carries the
first segment's direction. A cusp point appears once with the arriving direction; the next point has the new one.

--check re-verifies a yaml: per consecutive pair |dheading|/ds <= 1.05/R (R by direction), heading consistent with the
chord, the body rectangle's margin >= its leg's margin at every point and 4 poses between, every stop's path point within tolerance and heading in window.
Deps: numpy, pyyaml, opencv, matplotlib.
"""
import argparse
import heapq
import math
import os
import sys
import time

import cv2
import numpy as np
import yaml

COURT = (6.38, 9.72)
ARENA_TO_CORNER = (3.19, 4.86)
TWO_PI = 2 * math.pi


def wrap(a):
    return (a + math.pi) % TWO_PI - math.pi


def in_window(h_deg, win, slack=0.5):
    lo, hi = win
    return (h_deg - (lo - slack)) % 360 <= (hi - lo) + 2 * slack


# ----------------------------------------------------------------------------------------------- map / clearance
class ClearanceMap:
    """Distance (m) from each point to the nearest occupied cell or the court boundary, corner frame."""

    def __init__(self, map_yaml):
        with open(map_yaml) as f:
            meta = yaml.safe_load(f)
        img = cv2.imread(os.path.join(os.path.dirname(map_yaml), meta['image']), cv2.IMREAD_UNCHANGED)
        if img.ndim == 3:
            img = img[..., 0]
        self.res = float(meta['resolution'])
        occ_p = (255 - img.astype(np.float32)) / 255.0 if not meta.get('negate', 0) else img / 255.0
        occ = occ_p > float(meta.get('occupied_thresh', 0.65))
        H, W = img.shape
        # corner-frame position of pixel (row r, col c) centre
        self.ox = meta['origin'][0] + ARENA_TO_CORNER[0]
        self.oy = meta['origin'][1] + ARENA_TO_CORNER[1]
        self.H, self.W = H, W
        xs = self.ox + (np.arange(W) + 0.5) * self.res
        ys = self.oy + (H - 1 - np.arange(H) + 0.5) * self.res
        X, Y = np.meshgrid(xs, ys)
        outside = (X < 0) | (X > COURT[0]) | (Y < 0) | (Y > COURT[1])
        self.occ = occ | outside
        free = (~self.occ).astype(np.uint8)
        # distance from a free pixel centre to the nearest occupied pixel centre, minus half a pixel (cell edge)
        self.dist = np.maximum(cv2.distanceTransform(free, cv2.DIST_L2, 5) * self.res - 0.5 * self.res, 0.0)
        self.dist[self.occ] = 0.0

    def at(self, x, y):
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        c = np.floor((x - self.ox) / self.res).astype(int)
        r = (self.H - 1) - np.floor((y - self.oy) / self.res).astype(int)
        ok = (c >= 0) & (c < self.W) & (r >= 0) & (r < self.H)
        out = np.zeros(np.shape(x))
        out[ok] = self.dist[r[ok], c[ok]]
        return out

    def set_footprint(self, front, rear, half_w, spacing):
        """Car body relative to the path pose (the camera): x in [-rear, front], y in [-half_w, half_w].
        Perimeter points at <= spacing; dist is 1-Lipschitz so min over the perimeter >= margin + spacing/2 means
        the whole rectangle, inflated by margin, is free (obstacles are larger than the car)."""
        def line(a, b):
            n = max(1, int(math.ceil(math.hypot(b[0] - a[0], b[1] - a[1]) / spacing)))
            t = np.arange(n) / n
            return np.stack([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t], 1)
        c = [(front, half_w), (-rear, half_w), (-rear, -half_w), (front, -half_w)]
        self.fp = np.concatenate([line(c[i], c[(i + 1) % 4]) for i in range(4)])
        self.fp_spacing = spacing
        self.fp_reach = min(front, rear, half_w)

    def fp_min(self, xs, ys, ths):
        """Min distance-to-obstacle over the footprint perimeter, per pose (vectorised)."""
        xs, ys, ths = (np.atleast_1d(np.asarray(v, float)) for v in (xs, ys, ths))
        c, s = np.cos(ths)[:, None], np.sin(ths)[:, None]
        px = xs[:, None] + c * self.fp[None, :, 0] - s * self.fp[None, :, 1]
        py = ys[:, None] + s * self.fp[None, :, 0] + c * self.fp[None, :, 1]
        return self.at(px, py).min(axis=1)

    def fp_ok(self, xs, ys, ths, margin):
        return bool(np.all(self.fp_min(xs, ys, ths) >= margin + self.fp_spacing / 2))

    def extent(self):
        return [self.ox, self.ox + self.W * self.res, self.oy, self.oy + self.H * self.res]


# ----------------------------------------------------------------------------------------------- geometry
def integrate(x, y, th, segs, ds=0.05):
    """segs: list of (curv, length_m_signed_by_dir, dir). Returns fine samples [(x, y, th, dir)] incl. end, excl. start."""
    out = []
    for k, L, d in segs:
        n = max(1, int(math.ceil(abs(L) / ds - 1e-9)))
        step = abs(L) / n
        for _ in range(n):
            s = d * step
            if abs(k) < 1e-9:
                x += s * math.cos(th)
                y += s * math.sin(th)
            else:
                th2 = th + k * s
                x += (math.sin(th2) - math.sin(th)) / k
                y += -(math.cos(th2) - math.cos(th)) / k
                th = th2
            out.append((x, y, th, d))
    return out


def sample_np(x, y, th, segs, ds=0.05):
    """Vectorised samples (xs, ys) along segs [(curv, len, dir)] from (x, y, th), excl. start."""
    XS, YS, TS = [], [], []
    for k, L, d in segs:
        n = max(1, int(math.ceil(abs(L) / ds - 1e-9)))
        s = d * abs(L) * np.arange(1, n + 1) / n
        if abs(k) < 1e-9:
            XS.append(x + s * math.cos(th)); YS.append(y + s * math.sin(th)); TS.append(np.full(n, th))
            x += s[-1] * math.cos(th); y += s[-1] * math.sin(th)
        else:
            t2 = th + k * s
            XS.append(x + (np.sin(t2) - math.sin(th)) / k); YS.append(y - (np.cos(t2) - math.cos(th)) / k)
            TS.append(t2)
            x, y, th = XS[-1][-1], YS[-1][-1], t2[-1]
    return np.concatenate(XS), np.concatenate(YS), np.concatenate(TS)


def dubins_len(x0, y0, t0, x1, y1, t1, R):
    """Shortest Dubins length (unverified closed form, LSL/RSR/LSR/RSL/RLR/LRL)."""
    dx, dy = x1 - x0, y1 - y0
    d = math.hypot(dx, dy) / R
    phi = math.atan2(dy, dx)
    a = (t0 - phi) % TWO_PI
    b = (t1 - phi) % TWO_PI
    sa, sb, ca, cb = math.sin(a), math.sin(b), math.cos(a), math.cos(b)
    cab = math.cos(a - b)
    best = 1e9
    for p2, num, den, sg in ((2 + d * d - 2 * cab + 2 * d * (sa - sb), cb - ca, d + sa - sb, 1),
                             (2 + d * d - 2 * cab + 2 * d * (sb - sa), ca - cb, d - sa + sb, -1)):
        if p2 >= 0:
            tmp = math.atan2(num, den)
            best = min(best, (sg * (-a + tmp)) % TWO_PI + math.sqrt(p2) + (sg * (b - tmp)) % TWO_PI)
    p2 = -2 + d * d + 2 * cab + 2 * d * (sa + sb)
    if p2 >= 0:
        p = math.sqrt(p2)
        tmp = math.atan2(-ca - cb, d + sa + sb) - math.atan2(-2.0, p)
        best = min(best, (-a + tmp) % TWO_PI + p + (-b + tmp) % TWO_PI)
    p2 = -2 + d * d + 2 * cab - 2 * d * (sa + sb)
    if p2 >= 0:
        p = math.sqrt(p2)
        tmp = math.atan2(ca + cb, d - sa - sb) - math.atan2(2.0, p)
        best = min(best, (a - tmp) % TWO_PI + p + (b - tmp) % TWO_PI)
    if best > 1e8:  # only CCC words exist: loose bound
        best = d + math.pi
    return best * R


def dubins_words(x0, y0, t0, x1, y1, t1, R):
    """All Dubins words from (x0,y0,t0) to (x1,y1,t1): list of (length_m, [(curv, len_m), ...]). Verified by integration."""
    dx, dy = x1 - x0, y1 - y0
    D = math.hypot(dx, dy)
    d = D / R
    phi = math.atan2(dy, dx)
    a = (t0 - phi) % TWO_PI
    b = (t1 - phi) % TWO_PI
    sa, sb, ca, cb = math.sin(a), math.sin(b), math.cos(a), math.cos(b)
    cab = math.cos(a - b)
    m = lambda v: v % TWO_PI
    res = []
    # LSL
    p2 = 2 + d * d - 2 * cab + 2 * d * (sa - sb)
    if p2 >= 0:
        tmp = math.atan2(cb - ca, d + sa - sb)
        res.append(('LSL', m(-a + tmp), math.sqrt(p2), m(b - tmp)))
    # RSR
    p2 = 2 + d * d - 2 * cab + 2 * d * (sb - sa)
    if p2 >= 0:
        tmp = math.atan2(ca - cb, d - sa + sb)
        res.append(('RSR', m(a - tmp), math.sqrt(p2), m(-b + tmp)))
    # LSR
    p2 = -2 + d * d + 2 * cab + 2 * d * (sa + sb)
    if p2 >= 0:
        p = math.sqrt(p2)
        tmp = math.atan2(-ca - cb, d + sa + sb) - math.atan2(-2.0, p)
        res.append(('LSR', m(-a + tmp), p, m(-b + tmp)))
    # RSL
    p2 = -2 + d * d + 2 * cab - 2 * d * (sa + sb)
    if p2 >= 0:
        p = math.sqrt(p2)
        tmp = math.atan2(ca + cb, d - sa - sb) - math.atan2(2.0, p)
        res.append(('RSL', m(a - tmp), p, m(b - tmp)))
    # RLR
    tmp = (6 - d * d + 2 * cab + 2 * d * (sa - sb)) / 8
    if abs(tmp) <= 1:
        p = m(TWO_PI - math.acos(tmp))
        t = m(a - math.atan2(ca - cb, d - sa + sb) + p / 2)
        res.append(('RLR', t, p, m(a - b - t + p)))
    # LRL
    tmp = (6 - d * d + 2 * cab + 2 * d * (-sa + sb)) / 8
    if abs(tmp) <= 1:
        p = m(TWO_PI - math.acos(tmp))
        t = m(-a - math.atan2(ca - cb, d + sa - sb) + p / 2)
        res.append(('LRL', t, p, m(m(b) - a - t + p)))
    out = []
    kk = {'L': 1.0 / R, 'R': -1.0 / R, 'S': 0.0}
    for w, t, p, q in res:
        segs = [(kk[c], v * R) for c, v in zip(w, (t, p, q)) if v * R > 1e-6]
        out.append(((t + p + q) * R, segs))
    out.sort(key=lambda o: o[0])
    good = []
    for L, segs in out:
        end = integrate(x0, y0, t0, [(k, l, 1) for k, l in segs], ds=1e3)
        if not end:
            ok = D < 1e-6 and abs(wrap(t1 - t0)) < 1e-6
        else:
            ex, ey, et, _ = end[-1]
            ok = math.hypot(ex - x1, ey - y1) < 2e-3 and abs(wrap(et - t1)) < 2e-3
        if ok:
            good.append((L, segs))
    return good


# ----------------------------------------------------------------------------------------------- hybrid A*
class Planner:
    def __init__(self, cmap, R_fwd, R_rev, step=0.2, cell=0.1, th_bin_deg=5.0, rev_w=1.5, cusp_w=1.0,
                 steer_w=0.05, goal_tol=0.15, max_exp=120000):
        self.cmap, self.Rf, self.Rr = cmap, R_fwd, R_rev
        self.R = max(R_fwd, R_rev)
        self.step, self.cell, self.thb = step, cell, math.radians(th_bin_deg)
        self.rev_w, self.cusp_w, self.steer_w = rev_w, cusp_w, steer_w
        self.goal_tol, self.max_exp = goal_tol, max_exp
        self.nx = int(math.ceil(COURT[0] / cell))
        self.ny = int(math.ceil(COURT[1] / cell))
        self.nth = int(round(TWO_PI / self.thb))
        # primitives: (dir, steer) -> fine local samples (dx, dy, dth) incl end
        self.prims = []
        for d in (1, -1):
            Rd = self.Rf if d == 1 else self.Rr
            for st in (1, 0, -1):
                k = st / Rd
                smp = integrate(0.0, 0.0, 0.0, [(k, step, d)], ds=0.05)
                self.prims.append((d, st, k, np.array([(s[0], s[1], s[2]) for s in smp])))

    def key(self, x, y, th):
        return (int(x / self.cell), int(y / self.cell), int(round(th / self.thb)) % self.nth)

    def heur_grid(self, gx, gy, clr):
        """8-connected Dijkstra distance-to-goal on the cell grid, cells with clearance >= clr."""
        xs = (np.arange(self.nx) + 0.5) * self.cell
        ys = (np.arange(self.ny) + 0.5) * self.cell
        X, Y = np.meshgrid(xs, ys, indexing='ij')
        free = self.cmap.at(X, Y) >= self.cmap.fp_reach + clr - 0.05
        h = np.full((self.nx, self.ny), np.inf)
        gi, gj = min(int(gx / self.cell), self.nx - 1), min(int(gy / self.cell), self.ny - 1)
        h[gi, gj] = 0.0
        pq = [(0.0, gi, gj)]
        nb = [(1, 0, 1), (-1, 0, 1), (0, 1, 1), (0, -1, 1), (1, 1, 1.4142), (1, -1, 1.4142), (-1, 1, 1.4142),
              (-1, -1, 1.4142)]
        while pq:
            c, i, j = heapq.heappop(pq)
            if c > h[i, j]:
                continue
            for di, dj, w in nb:
                a, b = i + di, j + dj
                if 0 <= a < self.nx and 0 <= b < self.ny and free[a, b]:
                    nc = c + w * self.cell
                    if nc < h[a, b]:
                        h[a, b] = nc
                        heapq.heappush(pq, (nc, a, b))
        return h

    def h_at(self, h, x, y):
        i, j = int(x / self.cell), int(y / self.cell)
        if 0 <= i < self.nx and 0 <= j < self.ny:
            v = h[i, j]
            return v if np.isfinite(v) else 1e3
        return 1e3


    def analytic(self, x, y, th, goal, headings, clr, last_dir):
        """Best collision-free Dubins tail (fwd, or whole tail in reverse) to goal at any of headings."""
        gx, gy = goal
        best = None
        for gth, hpen in headings:
            for d in (1, -1):
                Rd = self.Rf if d == 1 else self.Rr
                if d == 1:
                    words = dubins_words(x, y, th, gx, gy, gth, Rd)
                else:  # driving backwards = forward Dubins with both headings flipped, curvature sign flipped
                    words = dubins_words(x, y, th + math.pi, gx, gy, gth + math.pi, Rd)
                for L, segs in words[:2]:
                    w = 1.0 if d == 1 else self.rev_w
                    cost = L * w + hpen + (self.cusp_w if (last_dir is not None and last_dir != d) else 0.0)
                    if best is not None and cost >= best[0]:
                        continue
                    if L > 25:
                        continue
                    if d == 1:
                        tail = [(k, l, 1) for k, l in segs]
                    else:
                        tail = [(-k, l, -1) for k, l in segs]
                    wx, wy, wt = sample_np(x, y, th, tail, ds=0.05)
                    if self.cmap.fp_ok(wx, wy, wt, clr):
                        best = (cost, tail)
                        break
        return best

    def plan_leg(self, start, start_dir, goal, win, pref_deg, clr, log=None):
        """start (x,y,th rad); goal (x,y). Returns (fine samples list, cost) or None."""
        sx, sy, sth = start
        gx, gy = goal
        hgrid = self.heur_grid(gx, gy, clr)
        if not np.isfinite(hgrid[min(int(sx / self.cell), self.nx - 1), min(int(sy / self.cell), self.ny - 1)]):
            pass  # start cell may be marginal; continuous checks decide
        # candidate goal headings: preferred first, then window edges/middle, penalty 0.005 m per degree off pref
        lo, hi = win
        cand = sorted({pref_deg} | {lo + (hi - lo) * f for f in (0.0, 0.25, 0.5, 0.75, 1.0)},
                      key=lambda h: abs(((h - pref_deg + 180) % 360) - 180))
        headings = [(math.radians(h), 0.005 * abs(((h - pref_deg + 180) % 360) - 180)) for h in cand
                    if in_window(h, win)]
        pth = math.radians(pref_deg)

        def H(x, y, th):
            h2 = self.h_at(hgrid, x, y)
            lf = dubins_len(x, y, th, gx, gy, pth, self.Rf)
            lr = dubins_len(x, y, th + math.pi, gx, gy, pth + math.pi, self.Rr) * self.rev_w
            # Dubins to the preferred heading over-estimates (window + reversing allowed): scale down
            return max(h2, 0.8 * min(lf, lr))

        nodes = []  # (x, y, th, g, parent, prim_idx, dir)
        nodes.append((sx, sy, sth, 0.0, -1, -1, start_dir))
        closed = {}
        pq = [(H(sx, sy, sth), 0)]
        best = None  # (cost, node_idx, tail)
        exp = 0
        extra = None
        while pq and exp < self.max_exp:
            f, ni = heapq.heappop(pq)
            x, y, th, g, par, pi, d = nodes[ni]
            if best is not None and f >= best[0]:
                break
            k = self.key(x, y, th)
            if k in closed and closed[k] <= g - 1e-9:
                continue
            closed[k] = g
            exp += 1
            if extra is not None:
                extra -= 1
                if extra <= 0:
                    break
            hv = self.h_at(hgrid, x, y)
            # goal reached by search?
            if math.hypot(x - gx, y - gy) <= self.goal_tol and in_window(math.degrees(th), win):
                c = g + 0.005 * abs(((math.degrees(th) - pref_deg + 180) % 360) - 180)
                if best is None or c < best[0]:
                    best = (c, ni, [])
                    extra = extra if extra is not None else 15000
            # analytic expansion
            if (hv < 4.0 and exp % 2 == 0) or exp % 10 == 0:
                a = self.analytic(x, y, th, (gx, gy), headings, clr, d)
                if a is not None and (best is None or g + a[0] < best[0]):
                    best = (g + a[0], ni, a[1])
                    extra = extra if extra is not None else 15000
            c, s = math.cos(th), math.sin(th)
            for pidx, (pd, st, kc, smp) in enumerate(self.prims):
                wx = x + c * smp[:, 0] - s * smp[:, 1]
                wy = y + s * smp[:, 0] + c * smp[:, 1]
                if not self.cmap.fp_ok(wx, wy, th + smp[:, 2], clr):
                    continue
                nth = th + smp[-1, 2]
                nx_, ny_ = wx[-1], wy[-1]
                ng = g + self.step * (1.0 if pd == 1 else self.rev_w)
                if d is not None and pd != d:
                    ng += self.cusp_w
                if pi >= 0 and self.prims[pi][1] != st:
                    ng += self.steer_w
                nk = self.key(nx_, ny_, nth)
                if nk in closed and closed[nk] <= ng:
                    continue
                nodes.append((nx_, ny_, nth, ng, ni, pidx, pd))
                heapq.heappush(pq, (ng + H(nx_, ny_, nth), len(nodes) - 1))
        if log is not None:
            log['expansions'] = exp
        if best is None:
            return None
        cost, ni, tail = best
        chain = []
        while ni > 0:
            chain.append(ni)
            ni = nodes[ni][4]
        chain.reverse()
        fine = []
        x, y, th = sx, sy, sth
        for ni in chain:
            pd, st, kc, _ = self.prims[nodes[ni][5]]
            fine += integrate(x, y, th, [(kc, self.step, pd)], ds=0.05)
            x, y, th = fine[-1][:3]
        if tail:
            fine += integrate(x, y, th, tail, ds=0.05)
        return fine, cost


# ----------------------------------------------------------------------------------------------- tour driver
def pose_margin(cmap, x, y, win):
    """Best footprint clearance at (x, y) over headings in the window."""
    lo, hi = win
    hs = np.radians(np.arange(lo, hi + 0.01, 2.5))
    return float(cmap.fp_min(np.full(len(hs), x), np.full(len(hs), y), hs).max())


def choose_goal(cmap, x, y, clr, tol, win):
    """Point within tol of (x,y) where the car fits (some heading in window) with margin clr; nearest first."""
    need = clr + cmap.fp_spacing / 2 + 0.01
    if pose_margin(cmap, x, y, win) >= need:
        return (x, y)
    for r in np.arange(0.025, tol + 1e-9, 0.025):
        best = None
        for a in np.linspace(0, TWO_PI, max(8, int(TWO_PI * r / 0.025)), endpoint=False):
            px, py = x + r * math.cos(a), y + r * math.sin(a)
            dv = pose_margin(cmap, px, py, win)
            if dv >= need and (best is None or dv > best[0]):
                best = (dv, (px, py))
        if best is not None:
            return best[1]
    return None


def downsample(fine, keep_idx, spacing=0.15):
    """fine: [(x,y,th,dir)] starting with the start pose. Keep cusps, stops (keep_idx), ends, and ~spacing."""
    keep = set(keep_idx) | {0, len(fine) - 1}
    for i in range(1, len(fine) - 1):
        if fine[i][3] != fine[i + 1][3]:
            keep.add(i)
    out, acc = [], 0.0
    for i in range(len(fine)):
        if i > 0:
            acc += math.hypot(fine[i][0] - fine[i - 1][0], fine[i][1] - fine[i - 1][1])
        if i in keep or acc >= spacing - 1e-6:
            # never leave a gap > spacing: also keep the previous sample if adding this would exceed it
            out.append(i)
            acc = 0.0
    return out


def plan_tour(pl, cmap, name, tour, vps, clrs, goal_tol, log):
    p0 = tour['path'][0]
    start = (float(p0[0]), float(p0[1]), math.radians(p0[2]))
    fine = [(start[0], start[1], start[2], 1)]
    stop_fine_idx, out_stops, leg_info = [], [], []
    last_dir = None
    cur = start
    for si, st in enumerate(tour['stops']):
        vp = vps[st['viewpoint']]
        win = vp['window']
        pref = float(st['heading'])
        if not in_window(pref, win):
            pref = (win[0] + win[1]) / 2.0
        res, used, moved, goal = None, None, None, None
        for clr in clrs:
            goal = choose_goal(cmap, st['x'], st['y'], clr, goal_tol, win)
            if goal is None:
                continue
            t0 = time.time()
            lg = {}
            res = pl.plan_leg(cur, last_dir, goal, win, pref, clr, lg)
            print(f'  {name} leg {si} -> {st["viewpoint"]} margin {clr:.2f}: '
                  f'{"ok" if res else "FAIL"} ({lg.get("expansions")} exp, {time.time() - t0:.1f}s)', flush=True)
            if res:
                used = clr
                break
        if res is None:  # move the stop: nearest free point within 0.5 m at the lowest clearance
            clr = clrs[-1]
            goal = choose_goal(cmap, st['x'], st['y'], clr, 0.5, win)
            if goal is not None:
                res = pl.plan_leg(cur, last_dir, goal, win, pref, clr, {})
            if res is None:
                for r in np.arange(0.1, 0.51, 0.1):
                    for a in np.linspace(0, TWO_PI, 12, endpoint=False):
                        g2 = (st['x'] + r * math.cos(a), st['y'] + r * math.sin(a))
                        if pose_margin(cmap, g2[0], g2[1], win) < clr:
                            continue
                        res = pl.plan_leg(cur, last_dir, g2, win, pref, clr, {})
                        if res:
                            goal = g2
                            break
                    if res:
                        break
            if res is None:
                raise RuntimeError(f'{name}: stop {si} ({st["viewpoint"]}) unreachable')
            used = clr
        seg, cost = res
        if seg:
            fine += seg
            last_dir = seg[-1][3]
        ex, ey, eth, _ = fine[-1]
        dist_from_stop = math.hypot(ex - st['x'], ey - st['y'])
        if dist_from_stop > goal_tol + 1e-6:
            moved = round(dist_from_stop, 3)
        stop_fine_idx.append(len(fine) - 1)
        cur = (ex, ey, eth)
        hd = math.degrees(wrap(eth))
        s_out = {'viewpoint': st['viewpoint'], 'x': round(ex, 3), 'y': round(ey, 3), 'heading': round(hd, 1)}
        leg_dirs = {s[3] for s in seg}
        if seg:
            s_out['lead_in'] = 'fwd' if seg[-1][3] == 1 else 'rev'
        out_stops.append(s_out)
        leg_info.append({'stop': st['viewpoint'], 'margin': used, 'moved_m': moved,
                         'dirs': sorted(leg_dirs)})
        if moved:
            log.append(f'{name}: stop {si} {st["viewpoint"]} moved {moved:.2f} m to ({ex:.2f}, {ey:.2f})')
    if len(fine) > 1 and fine[0][3] != fine[1][3]:
        fine[0] = (*fine[0][:3], fine[1][3])
    keep = downsample(fine, stop_fine_idx)
    # build path and per-point leg clearance
    leg_of_fine = np.zeros(len(fine), int)
    prev = 0
    for li, fi in enumerate(stop_fine_idx):
        leg_of_fine[prev + 1:fi + 1] = li
        prev = fi
    path = [[round(fine[i][0], 3), round(fine[i][1], 3), round(math.degrees(wrap(fine[i][2])), 1), int(fine[i][3])]
            for i in keep]
    for s_out, fi in zip(out_stops, stop_fine_idx):
        s_out['path_index'] = keep.index(fi)
    length = sum(math.hypot(fine[i][0] - fine[i - 1][0], fine[i][1] - fine[i - 1][1]) for i in range(1, len(fine)))
    rev_len = sum(math.hypot(fine[i][0] - fine[i - 1][0], fine[i][1] - fine[i - 1][1])
                  for i in range(1, len(fine)) if fine[i][3] == -1)
    reversals = sum(1 for i in range(1, len(fine) - 1) if fine[i][3] != fine[i + 1][3])
    return {'length_m': round(length, 2), 'reverse_m': round(rev_len, 2), 'reversals': reversals,
            'leg_margin': [li['margin'] for li in leg_info], 'stops': out_stops, 'path': path}, leg_info


# ----------------------------------------------------------------------------------------------- yaml out
def dump_yaml(path, vps, tours, header):
    L = [header, '']
    L.append('viewpoints:')
    for k, v in vps.items():
        L.append(f'  {k}: {{x: {v["x"]:.2f}, y: {v["y"]:.2f}, window: [{v["window"][0]}, {v["window"][1]}]}}')
    L.append('')
    L.append('tours:')
    for name, t in tours.items():
        L.append(f'  {name}:')
        L.append(f'    length_m: {t["length_m"]}')
        L.append(f'    reverse_m: {t["reverse_m"]}')
        L.append(f'    reversals: {t["reversals"]}')
        L.append(f'    leg_margin: [{", ".join(f"{c:.2f}" for c in t["leg_margin"])}]')
        L.append('    stops:')
        for s in t['stops']:
            li = f', lead_in: {s["lead_in"]}' if 'lead_in' in s else ''
            L.append(f'      - {{viewpoint: {s["viewpoint"]}, x: {s["x"]:.3f}, y: {s["y"]:.3f}, '
                     f'heading: {s["heading"]:.1f}, path_index: {s["path_index"]}{li}}}')
        L.append('    path:')
        for p in t['path']:
            L.append(f'      - [{p[0]:.3f}, {p[1]:.3f}, {p[2]:.1f}, {p[3]}]')
    with open(path, 'w') as f:
        f.write('\n'.join(L) + '\n')


# ----------------------------------------------------------------------------------------------- plot
ZONES = {'red': (0, 0), 'yellow': (COURT[0] - 1, 0), 'blue': (COURT[0] - 1, COURT[1] - 1),
         'green': (0, COURT[1] - 1)}
COL = {'red': '#d62728', 'green': '#2ca02c', 'blue': '#1f77b4', 'yellow': '#e6b800'}


def plot(png, cmap, data, title_extra=''):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.patches as mp
    fig, axs = plt.subplots(1, 4, figsize=(20, 8.5)) if False else plt.subplots(2, 2, figsize=(13, 19))
    vps = data['viewpoints']
    for ax, name in zip(axs.ravel(), ['red', 'green', 'blue', 'yellow']):
        t = data['tours'].get(name)
        ax.imshow(np.where(cmap.occ, 0.25, 1.0), cmap='gray', vmin=0, vmax=1, extent=cmap.extent(), origin='upper')
        ax.add_patch(mp.Rectangle((0, 0), COURT[0], COURT[1], fill=False, ec='k', lw=1.5))
        for z, (zx, zy) in ZONES.items():
            ax.add_patch(mp.Rectangle((zx, zy), 1, 1, color=COL[z], alpha=0.35))
        if t is None:
            continue
        P = np.array(t['path'], float)
        for i in range(1, len(P)):
            fwd = P[i, 3] > 0
            ax.plot(P[i - 1:i + 1, 0], P[i - 1:i + 1, 1], color=COL[name] if fwd else 'm', lw=2.2)
        for i in range(0, len(P), 4):
            h = math.radians(P[i, 2])
            ax.arrow(P[i, 0], P[i, 1], 0.12 * math.cos(h), 0.12 * math.sin(h), head_width=0.06, color='k', lw=0.3)
        for k, v in vps.items():
            ax.plot(v['x'], v['y'], 'o', mfc='none', mec='gray', ms=9)
        for n, s in enumerate(t['stops']):
            h = math.radians(s['heading'])
            ax.plot(s['x'], s['y'], 'ko', ms=6)
            ax.plot([s['x'], s['x'] + 0.45 * math.cos(h)], [s['y'], s['y'] + 0.45 * math.sin(h)], 'k-', lw=2.5)
            w = vps[s['viewpoint']]['window']
            for e in w:
                ax.plot([s['x'], s['x'] + 0.35 * math.cos(math.radians(e))],
                        [s['y'], s['y'] + 0.35 * math.sin(math.radians(e))], color='gray', lw=1)
            ax.annotate(f'{n + 1}:{s["viewpoint"]}', (s['x'], s['y']), xytext=(6, 6), textcoords='offset points',
                        fontsize=9, weight='bold')
        p0 = P[0]
        ax.plot(p0[0], p0[1], 's', color=COL[name], mec='k', ms=10)
        ax.set_title(f'{name}: {t["length_m"]} m, {t["reversals"]} reversals, '
                     f'margin {min(t.get("leg_margin", [0]))}-{max(t.get("leg_margin", [0]))}{title_extra}')
        ax.set_xlim(-0.3, COURT[0] + 0.3)
        ax.set_ylim(-0.3, COURT[1] + 0.3)
        ax.set_aspect('equal')
        ax.grid(alpha=0.3)
    fig.suptitle('Smooth tours (forward = colour, reverse = magenta)', fontsize=14)
    fig.tight_layout()
    fig.savefig(png, dpi=90)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------- check
def check(path_yaml, cmap, R_fwd, R_rev, goal_tol, slack=0.05, in_yaml=None):
    with open(path_yaml) as f:
        data = yaml.safe_load(f)
    vps = data['viewpoints']
    ok_all = True
    src = None
    if in_yaml:
        with open(in_yaml) as f:
            src = yaml.safe_load(f)
    for name, t in data['tours'].items():
        P = np.array(t['path'], float)
        stops = t['stops']
        lc = t.get('leg_margin', [0.12] * len(stops))
        # per-point leg clearance
        need = np.zeros(len(P))
        prev = 0
        for li, s in enumerate(stops):
            need[prev:s['path_index'] + 1] = np.maximum(need[prev:s['path_index'] + 1], 0) + lc[li] * 0 + lc[li]
            prev = s['path_index'] + 1
        need[prev:] = lc[-1]
        # footprint (oriented rectangle) at every path point and 4 interpolated poses per segment (<= 0.04 m apart)
        F = []
        for i in range(len(P)):
            F.append((P[i, 0], P[i, 1], math.radians(P[i, 2]), need[i]))
            if i + 1 < len(P):
                dh = math.radians(((P[i + 1, 2] - P[i, 2] + 180) % 360) - 180)
                for f in (0.2, 0.4, 0.6, 0.8):
                    F.append((P[i, 0] + f * (P[i + 1, 0] - P[i, 0]), P[i, 1] + f * (P[i + 1, 1] - P[i, 1]),
                              math.radians(P[i, 2]) + f * dh, min(need[i], need[i + 1])))
        F = np.array(F)
        clr = cmap.fp_min(F[:, 0], F[:, 1], F[:, 2])
        bad_clr = int(np.sum(clr < F[:, 3] - 0.005))
        worst_k, worst_chord, max_gap = 0.0, 0.0, 0.0
        bad_k = 0
        for i in range(1, len(P)):
            ds = math.hypot(P[i, 0] - P[i - 1, 0], P[i, 1] - P[i - 1, 1])
            max_gap = max(max_gap, ds)
            if ds < 1e-6:
                continue
            d = int(P[i, 3])
            R = R_fwd if d == 1 else R_rev
            dth = math.radians(((P[i, 2] - P[i - 1, 2] + 180) % 360) - 180)
            k = abs(dth) / ds
            # heading precision: 0.1 deg per point
            k_lim = (1 + slack) / R + math.radians(0.1) / ds
            worst_k = max(worst_k, k * R)
            if k > k_lim:
                bad_k += 1
            chord = math.atan2(P[i, 1] - P[i - 1, 1], P[i, 0] - P[i - 1, 0])
            mean_h = math.radians(P[i - 1, 2]) + dth / 2 + (0 if d == 1 else math.pi)
            worst_chord = max(worst_chord, abs(math.degrees(wrap(chord - mean_h))))
        bad_chord = worst_chord > 3.0
        stop_bad = []
        for si, s in enumerate(stops):
            p = P[s['path_index']]
            if math.hypot(p[0] - s['x'], p[1] - s['y']) > 0.01 or not in_window(p[2], vps[s['viewpoint']]['window']):
                stop_bad.append(s['viewpoint'])
            if src is not None:
                ss = src['tours'][name]['stops'][si]
                if ss['viewpoint'] != s['viewpoint']:
                    stop_bad.append(f'order@{si}')
                dd = math.hypot(ss['x'] - p[0], ss['y'] - p[1])
                if dd > goal_tol + 1e-3:
                    stop_bad.append(f'{s["viewpoint"]}:{dd:.2f}m')
        start_ok = True
        if src is not None:
            sp = src['tours'][name]['path'][0]
            start_ok = math.hypot(sp[0] - P[0, 0], sp[1] - P[0, 1]) < 0.01 and abs(
                ((sp[2] - P[0, 2] + 180) % 360) - 180) < 0.5
        idx_mono = all(stops[i]['path_index'] < stops[i + 1]['path_index'] for i in range(len(stops) - 1))
        ok = bad_clr == 0 and bad_k == 0 and not bad_chord and not stop_bad and start_ok and idx_mono
        ok_all &= ok
        print(f'{name:7s} {"OK  " if ok else "FAIL"} len {t["length_m"]} m, reversals {t["reversals"]}, '
              f'max curvature {worst_k:.3f} x 1/R (limit {1 + slack:.2f}), chord-heading err {worst_chord:.2f} deg, '
              f'min body margin {clr.min():.3f} m (need >= {min(lc):.2f}; violations {bad_clr}), '
              f'max spacing {max_gap:.3f} m, stops {"ok" if not stop_bad else stop_bad}, start {"ok" if start_ok else "MOVED"}')
    print('CHECK', 'PASSED' if ok_all else 'FAILED')
    return ok_all


# ----------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--in', dest='inp', default=os.path.expanduser('~/Downloads/smooth_tours.yaml'))
    ap.add_argument('--map', required=True)
    ap.add_argument('--out')
    ap.add_argument('--png')
    ap.add_argument('--radius', type=float, default=1.4, help='min turning radius forward (m)')
    ap.add_argument('--radius-rev', type=float, default=1.4, help='min turning radius reverse (m)')
    ap.add_argument('--margin', type=float, default=0.12, help='gap between car body rectangle and obstacles (m)')
    ap.add_argument('--fallback', type=float, nargs='*', default=[0.08, 0.05])
    ap.add_argument('--front', type=float, default=0.10, help='body extent ahead of the path point (camera), m')
    ap.add_argument('--rear', type=float, default=0.30, help='body extent behind the path point, m')
    ap.add_argument('--half-width', type=float, default=0.15)
    ap.add_argument('--goal-tol', type=float, default=0.15)
    ap.add_argument('--rev-weight', type=float, default=1.5, help='cost multiplier on reverse distance')
    ap.add_argument('--cusp-weight', type=float, default=1.0, help='cost (m) per direction switch')
    ap.add_argument('--max-exp', type=int, default=120000)
    ap.add_argument('--tours', nargs='*', help='subset of tours to plan')
    ap.add_argument('--check', metavar='YAML', help='only verify this yaml')
    ap.add_argument('--map-png', help='write a map/conversion check picture and exit')
    a = ap.parse_args()
    cmap = ClearanceMap(a.map)
    cmap.set_footprint(a.front, a.rear, a.half_width, 0.03)
    if a.map_png:
        plot(a.map_png, cmap, {'viewpoints': {}, 'tours': {}})
        return
    if a.check:
        ok = check(a.check, cmap, a.radius, a.radius_rev, a.goal_tol, in_yaml=a.inp if os.path.exists(a.inp) else None)
        if a.png:
            with open(a.check) as f:
                plot(a.png, cmap, yaml.safe_load(f))
        sys.exit(0 if ok else 1)
    with open(a.inp) as f:
        src = yaml.safe_load(f)
    vps = src['viewpoints']
    clrs = [a.margin] + [c for c in a.fallback if c < a.margin]
    pl = Planner(cmap, a.radius, a.radius_rev, goal_tol=a.goal_tol, max_exp=a.max_exp, rev_w=a.rev_weight,
                 cusp_w=a.cusp_weight)
    t0 = time.time()
    tours, log, infos = {}, [], {}
    for name, tour in src['tours'].items():
        if a.tours and name not in a.tours:
            continue
        tt = time.time()
        tours[name], infos[name] = plan_tour(pl, cmap, name, tour, vps, clrs, a.goal_tol, log)
        t = tours[name]
        print(f'{name}: {t["length_m"]} m ({t["reverse_m"]} m reverse), {t["reversals"]} reversals, '
              f'leg margin {t["leg_margin"]}, {time.time() - tt:.1f}s', flush=True)
    for l in log:
        print('MOVED', l)
    header = (f'# Smooth coverage tours, re-planned {time.strftime("%Y-%m-%d %H:%M")} by tools/mapping/plan_tours.py\n'
              f'# Hybrid A* + Dubins: min turning radius fwd {a.radius} m, rev {a.radius_rev} m.\n'
              f'# Collision: car body = rectangle {a.front} m ahead of / {a.rear} m behind the path point (the camera), '
              f'+-{a.half_width} m sideways,\n'
              f'#   kept >= {a.margin} m from obstacles/walls at every sample, fwd and rev (per-leg fallback {a.fallback};\n'
              f'#   leg_margin[i] = margin the leg into stop i used).\n'
              f'# Cost: fwd m + {a.rev_weight} x reverse m + {a.cusp_weight} per direction switch. Stops within {a.goal_tol} m of the '
              f'original, heading in window.\n'
              f'# Units: metres, degrees. Frame: court corner, origin bottom-left, x right, y up. 0 deg = +x, CCW.\n'
              f'# path: [x, y, heading, dir] every <= 0.2 m; dir = direction driven to reach that point '
              f'(1 fwd, -1 rev). stops[].path_index = index into path.\n'
              + ''.join(f'# MOVED: {l}\n' for l in log))
    if a.out:
        dump_yaml(a.out, vps, tours, header.rstrip('\n'))
        print('wrote', a.out)
    if a.png:
        plot(a.png, cmap, {'viewpoints': vps, 'tours': tours})
        print('wrote', a.png)
    print(f'total planning time {time.time() - t0:.1f}s')


if __name__ == '__main__':
    main()
