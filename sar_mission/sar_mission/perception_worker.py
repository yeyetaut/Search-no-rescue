"""Poster detection in its own process (9 Dec 2026).

In the mission node the detector (YOLO pre/post-processing, the matcher, the star checks) ran in a thread, and
Python's GIL let only one thread run Python at a time: while a frame was being analysed (170-370 ms on the Jetson)
the 10 Hz control loop waited (Timing: control every 150-190 ms, worst 0.4-3.9 s). Here the whole per-frame
analysis runs in a child process on another core; the mission only sends the image and gets the results back.

find_posters() is the per-frame analysis, used by the worker and by the in-process fallback alike.
"""

import multiprocessing as mp
from typing import Dict, Tuple

import numpy as np


def find_posters(detector, bgr: np.ndarray, want_full_stars: bool) -> Tuple[list, Dict[int, object], list]:
    """-> (matches, {index of a SAFE match: its star}, stars anywhere in the frame (only if want_full_stars))."""
    from sar_mission.detectors import Detection
    from sar_mission.exit_star import detect_star_in_box, detect_star_on_poster, detect_stars
    matches = detector.detect(bgr)
    stars = {}
    for i, m in enumerate(matches):
        if m.label != 'SAFE':
            continue
        if isinstance(m, Detection):      # YOLO: upright box, star at its top-right
            q = m.quad
            ps = detect_star_in_box(bgr, (q[0][0], q[0][1], q[2][0], q[2][1]))
        else:                             # matcher: exact poster outline
            ps = detect_star_on_poster(bgr, m.quad)
        if ps is not None:
            stars[i] = ps
    return matches, stars, (detect_stars(bgr) if want_full_stars else [])


def _serve(conn, kind: str, kwargs: dict):
    """Child process: build the detector, then answer (bgr, want_full_stars) requests until the pipe closes."""
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)       # the launch's Ctrl-C is for the parent; it ends us
    try:
        from sar_mission.detectors import make_detector
        det = make_detector(kind, **kwargs)
        # Warm up before 'ready': on the car (9 Dec) the first TensorRT inference took > 5 s, so the first real
        # frame timed out and the worker was restarted (posters ~30 s late).
        try:
            find_posters(det, np.zeros((360, 640, 3), np.uint8), True)
        except Exception:  # noqa: BLE001 - a failing warm-up shows up again on the first real frame
            pass
        conn.send(('ready', det.describe()))
    except Exception as e:  # noqa: BLE001 - report any start-up failure to the parent
        conn.send(('error', repr(e)))
        return
    while True:
        try:
            req = conn.recv()
        except (EOFError, OSError):
            return                                     # parent gone
        if req is None:
            return
        try:
            conn.send(('ok',) + find_posters(det, *req))
        except Exception as e:  # noqa: BLE001 - one bad frame: tell the parent, keep serving
            conn.send(('error', repr(e)))


class PerceptionWorker:
    """The detector in a child process ('spawn': CUDA / TensorRT must not be forked). Blocks until it is ready
    (start_timeout s: a TensorRT engine takes ~10-20 s to load). analyse() raises if the child dies, hangs or
    fails; the caller then closes it and starts another or falls back to detecting in-process."""

    def __init__(self, kind: str, kwargs: dict, start_timeout: float = 120.0):
        ctx = mp.get_context('spawn')
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=_serve, args=(child, kind, kwargs), daemon=True, name='poster_detector')
        self.proc.start()
        child.close()
        if not self.conn.poll(start_timeout):
            self.close()
            raise RuntimeError(f'the detector process did not start in {start_timeout:.0f} s')
        tag, msg = self.conn.recv()
        if tag != 'ready':
            self.close()
            raise RuntimeError(msg)
        self.description = msg

    def analyse(self, bgr: np.ndarray, want_full_stars: bool, timeout: float = 5.0):
        """-> find_posters(...) of this frame, computed in the child."""
        self.conn.send((bgr, bool(want_full_stars)))
        if not self.conn.poll(timeout):
            raise TimeoutError(f'the detector process gave no answer in {timeout:.0f} s')
        tag, *rest = self.conn.recv()
        if tag != 'ok':
            raise RuntimeError(rest[0])
        return rest[0], rest[1], rest[2]

    def alive(self) -> bool:
        return self.proc.is_alive()

    def close(self):
        try:
            self.conn.send(None)
        except (OSError, ValueError, BrokenPipeError):
            pass
        self.proc.join(timeout=2.0)
        if self.proc.is_alive():
            self.proc.kill()
        self.conn.close()

