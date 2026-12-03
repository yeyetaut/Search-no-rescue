"""Run metrics for drive_test (ROS-free so they can be unit tested)."""

import math


def heading_step_metrics(samples, step_rad, tol_rad=math.radians(3.0)):
    """samples: [(t, err)] with err = target - yaw. Overshoot = how far past the target (deg)."""
    if not samples:
        return {}
    s = 1.0 if step_rad >= 0 else -1.0
    overshoot = max(0.0, max(-s * e for _, e in samples))
    settle = None
    for k, (t, _) in enumerate(samples):
        if all(abs(e) < tol_rad for _, e in samples[k:]):
            settle = t
            break
    t_end = samples[-1][0]
    tail = [abs(e) for t, e in samples if t >= t_end - 1.0]
    return {'overshoot_deg': math.degrees(overshoot), 'settle_s': settle,
            'steady_err_deg': math.degrees(sum(tail) / len(tail))}


def straight_metrics(samples):
    """samples: [(t, err, cross)] -> cross-track RMS / max (m) and mean heading error (deg)."""
    if not samples:
        return {}
    cross = [c for _, _, c in samples]
    return {'cross_rms_m': math.sqrt(sum(c * c for c in cross) / len(cross)),
            'cross_max_m': max(abs(c) for c in cross),
            'cross_end_m': cross[-1],
            'mean_heading_err_deg': math.degrees(sum(e for _, e, _ in samples) / len(samples))}


def speed_step_metrics(samples, target):
    """samples: [(t, speed)] -> rise time to 90 %, overshoot, mean speed over the last 40 % of the run."""
    if not samples or target <= 0:
        return {}
    rise = next((t for t, v in samples if v >= 0.9 * target), None)
    t_end = samples[-1][0]
    tail = [v for t, v in samples if t >= 0.6 * t_end]
    steady = sum(tail) / len(tail)
    return {'rise_s': rise, 'overshoot_pct': 100.0 * max(0.0, max(v for _, v in samples) / target - 1.0),
            'steady_speed': steady, 'steady_err_pct': 100.0 * (steady / target - 1.0)}
