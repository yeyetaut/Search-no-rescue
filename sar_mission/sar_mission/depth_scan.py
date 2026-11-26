"""Turn a ZED depth image into a 2D obstacle "laser scan" (no LiDAR on the car).

Each depth pixel is back-projected to 3D with the camera intrinsics. Points between min_height and
max_height above the floor are kept (this removes the floor and anything above the car), and for every
image column the nearest kept point becomes one scan beam.
"""

import math
from typing import Tuple

import numpy as np


def depth_to_scan(depth: np.ndarray, fx: float, fy: float, cx: float, cy: float,
                  cam_height: float, min_height: float = 0.05, max_height: float = 1.0,
                  max_range: float = 6.0, row_step: int = 4, col_step: int = 8, min_points: int = 1
                  ) -> Tuple[np.ndarray, np.ndarray]:
    """Return (ranges, angles) in the camera's horizontal plane.

    depth: HxW float array in metres (NaN/inf/<=0 = invalid), optical frame (x right, y down, z forward).
    Angles are positive to the LEFT (ROS convention), 0 = straight ahead. Columns with no obstacle
    get range = inf. Assumes the camera is roughly level and `cam_height` m above the floor.
    min_points: a column only reports an obstacle if at least this many sampled pixels hit it
    (within 0.3 m of the nearest one) - rejects isolated noisy depth pixels.
    """
    d = depth[::row_step, ::col_step].astype(np.float32)
    rows = np.arange(0, depth.shape[0], row_step, dtype=np.float32)[:, None]
    cols = np.arange(0, depth.shape[1], col_step, dtype=np.float32)[None, :]

    with np.errstate(invalid='ignore'):
        valid = np.isfinite(d) & (d > 0) & (d < max_range)
        y_down = (rows - cy) * d / fy
        height = cam_height - y_down
        keep = valid & (height > min_height) & (height < max_height)

    z = np.where(keep, d, np.inf)
    nearest_z = z.min(axis=0)                      # forward distance of nearest obstacle per column
    if min_points > 1:
        support = (z <= nearest_z[None, :] + 0.3).sum(axis=0)
        nearest_z = np.where(support >= min_points, nearest_z, np.inf)
    hit = np.isfinite(nearest_z)
    x_right = (cols[0][hit] - cx) * nearest_z[hit] / fx  # lateral offset

    ranges = np.full(nearest_z.shape, np.inf, dtype=np.float32)
    ranges[hit] = np.hypot(nearest_z[hit], x_right)
    angles = np.arctan2(-(cols[0] - cx), fx)       # fixed per column, left positive
    return ranges, angles.astype(np.float32)


def horizontal_fov(width: int, fx: float) -> float:
    return 2.0 * math.atan2(width / 2.0, fx)
