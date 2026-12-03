"""Semantic map for the mapping bonus: the occupancy grid RTAB-Map builds during the run (live SLAM),
with every target marked by its class and location.

Files written for one run (prefix e.g. ~/sar_reports/sar_map_20261211_101500):
  <prefix>.pgm + <prefix>.yaml     the occupancy grid in the ROS map_server format (opens in rviz / map_server)
  <prefix>_semantic.json           the targets (id, class, x, y) in the map frame, plus the grid's geometry
  <prefix>_semantic.png            picture of the map with the targets drawn on it (only if OpenCV is installed)

The map frame of a fresh RTAB-Map session starts at the car's start pose: x forward, y left, metres.
Every file is written to a temporary name and then renamed, so a judge copying the files never gets a
half-written one. No ROS imports here, so it can be unit tested on a laptop.
"""

import json
import math
import os
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

FREE, OCCUPIED, UNKNOWN = 254, 0, 205      # map_server pixel values
CLASS_BGR = {'SAFE': (40, 190, 40), 'INJURED': (0, 140, 255), 'HOSTAGE': (0, 210, 240), 'THREAT': (40, 40, 220)}


def grid_to_image(data: Sequence[int], width: int, height: int, occupied_threshold: int = 65,
                  free_threshold: int = 25) -> np.ndarray:
    """OccupancyGrid data (row 0 = lowest y) -> uint8 image (row 0 = highest y), map_server values."""
    g = np.asarray(data, dtype=np.int16).reshape(height, width)
    img = np.full(g.shape, UNKNOWN, dtype=np.uint8)
    img[(g >= 0) & (g <= free_threshold)] = FREE
    img[g >= occupied_threshold] = OCCUPIED
    return np.flipud(img).copy()


def world_to_pixel(x: float, y: float, origin: Tuple[float, float], resolution: float, height: int,
                   scale: int = 1) -> Tuple[int, int]:
    """Map-frame point -> (column, row) in the image from grid_to_image, upscaled by `scale`."""
    col = (x - origin[0]) / resolution
    row = height - (y - origin[1]) / resolution
    return int(round(col * scale)), int(round(row * scale))


def _atomic_write(path: str, data: bytes):
    tmp = path + '.tmp'
    with open(tmp, 'wb') as f:
        f.write(data)
    os.replace(tmp, path)


def pgm_bytes(img: np.ndarray) -> bytes:
    h, w = img.shape
    return f'P5\n{w} {h}\n255\n'.encode() + img.tobytes()


def map_yaml(image_file: str, resolution: float, origin: Tuple[float, float, float]) -> str:
    return (f'image: {image_file}\nmode: trinary\nresolution: {resolution}\n'
            f'origin: [{origin[0]}, {origin[1]}, {origin[2]}]\n'
            'negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n')


def semantic_targets(report_targets: List[dict],
                     to_world: Optional[Callable[[float, float], Tuple[float, float]]] = None) -> List[dict]:
    """Report rows -> map-frame entries (x, y), plus the judges' world frame (world_x, world_y) when
    `to_world` is given. Rows without a map position are skipped."""
    out = []
    for r in report_targets:
        if r.get('map_x') is None or r.get('map_y') is None:
            continue
        row = {'id': r['id'], 'class': r['class'], 'x': r['map_x'], 'y': r['map_y'],
               'arena_x': r.get('x'), 'arena_y': r.get('y'), 'observations': r.get('observations')}
        if to_world is not None:
            wx, wy = to_world(r['map_x'], r['map_y'])
            row['world_x'], row['world_y'] = round(float(wx), 2), round(float(wy), 2)
        out.append(row)
    return out


def draw_semantic_png(img: np.ndarray, targets: List[dict], origin: Tuple[float, float], resolution: float,
                      trail: Sequence[Tuple[float, float]] = (), scale: Optional[int] = None) -> Optional[bytes]:
    """PNG of the map with the start pose, the car's path and every target. None without OpenCV."""
    try:
        import cv2
    except ImportError:
        return None
    if scale is None:
        scale = max(1, int(round(resolution / 0.0125)))      # ~1.25 cm per pixel, so labels are readable
    h = img.shape[0]
    big = cv2.resize(img, (img.shape[1] * scale, h * scale), interpolation=cv2.INTER_NEAREST)
    pic = cv2.cvtColor(big, cv2.COLOR_GRAY2BGR)

    def px(x, y):
        return world_to_pixel(x, y, origin, resolution, h, scale)

    if len(trail) > 1:
        pts = np.array([px(x, y) for x, y in trail], dtype=np.int32)
        cv2.polylines(pic, [pts], False, (230, 160, 60), max(1, scale // 2))
    sx, sy = px(0.0, 0.0)                                       # start pose = map origin, facing +x
    ex, ey = px(0.4, 0.0)
    cv2.arrowedLine(pic, (sx, sy), (ex, ey), (120, 0, 120), max(2, scale // 2), tipLength=0.35)
    r = max(4, int(round(0.25 / resolution * scale)))
    for t in targets:
        c = px(t['x'], t['y'])
        colour = CLASS_BGR.get(t['class'], (90, 90, 90))
        cv2.circle(pic, c, r, colour, -1)
        cv2.circle(pic, c, r, (0, 0, 0), 1)
        cv2.putText(pic, f"{t['id']} {t['class']} ({t['x']:.1f}, {t['y']:.1f})", (c[0] + r + 3, c[1] + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    ok, buf = cv2.imencode('.png', pic)
    return buf.tobytes() if ok else None


def save_semantic_map(prefix: str, grid: Dict, report_targets: List[dict],
                      trail: Sequence[Tuple[float, float]] = (), extra: Optional[dict] = None,
                      to_world: Optional[Callable[[float, float], Tuple[float, float]]] = None) -> List[str]:
    """Write the grid, the targets and the picture. `grid` holds data, width, height, resolution and
    origin (x, y, yaw) of the OccupancyGrid. Returns the paths written."""
    os.makedirs(os.path.dirname(os.path.abspath(prefix)), exist_ok=True)
    res = float(grid['resolution'])
    ox, oy, oyaw = (float(v) for v in grid['origin'])
    img = grid_to_image(grid['data'], grid['width'], grid['height'])
    base = os.path.basename(prefix)
    paths = [prefix + '.pgm', prefix + '.yaml', prefix + '_semantic.json']
    _atomic_write(paths[0], pgm_bytes(img))
    _atomic_write(paths[1], map_yaml(base + '.pgm', res, (ox, oy, oyaw)).encode())
    targets = semantic_targets(report_targets, to_world)
    doc = {
        'frame': 'map (live SLAM): origin = car start pose, x forward, y left, metres',
        'map_image': base + '.pgm', 'map_yaml': base + '.yaml',
        'resolution': res, 'origin': [ox, oy, oyaw], 'width': int(grid['width']), 'height': int(grid['height']),
        'targets': targets,
        **(extra or {}),
    }
    _atomic_write(paths[2], json.dumps(doc, indent=2).encode())
    if not math.isclose(oyaw, 0.0, abs_tol=1e-6):
        return paths                  # rotated grids are not drawn (RTAB-Map publishes yaw 0)
    png = draw_semantic_png(img, targets, (ox, oy), res, trail)
    if png is not None:
        paths.append(prefix + '_semantic.png')
        _atomic_write(paths[-1], png)
    return paths
