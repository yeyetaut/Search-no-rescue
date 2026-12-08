"""Hand-drawn black-and-white court drawing -> ROS map (PGM + YAML) for map_server and AMCL.

The drawing: white = free floor, black = walls, outside and obstacles, the court as the one white area.
Its scale comes from the court's real size: the white area's bounding box is the court. The map frame
is the arena frame (origin at the court centre, x across the court, y along it), with the top of the
drawing at +y, so AMCL's pose is directly the arena pose.

    ros2 run sar_mission png_to_map drawing.png --court-size 6.38 9.72 --out ~/maps/court
    -> ~/maps/court.pgm + ~/maps/court.yaml

No ROS or OpenCV needed (numpy, Pillow), so it runs on a laptop too.
"""

import argparse
import math
import os
from typing import Tuple

import numpy as np
from PIL import Image

OCCUPIED, FREE = 0, 254      # PGM values: map_server (trinary, negate 0) reads 0 as occupied, 254 as free


def court_bbox(free: np.ndarray) -> Tuple[int, int, int, int]:
    """(x0, y0, x1, y1), exclusive end, of the free (white) pixels: the court's inside."""
    ys = np.flatnonzero(free.any(axis=1))
    xs = np.flatnonzero(free.any(axis=0))
    if len(xs) == 0:
        raise ValueError('the drawing has no white (free) area')
    return int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1


def drawing_to_grid(free: np.ndarray, court_size: Tuple[float, float], resolution: float = 0.025,
                    margin: float = 0.3, scale_tol: float = 0.02):
    """Free-pixel mask of the drawing -> (grid, origin).

    grid: uint8 image, row 0 at the top (+y), OCCUPIED / FREE per cell of `resolution` m. A cell is occupied
    when at least half of it is black in the drawing. `margin` m of wall is kept around the court.
    origin: map-frame (x, y) of the grid's bottom-left corner, for the map YAML.
    Raises ValueError if the drawing's proportions don't match court_size (wrong size, or not to scale).
    """
    width, length = court_size
    x0, y0, x1, y1 = court_bbox(free)
    sx, sy = width / (x1 - x0), length / (y1 - y0)           # m per drawing pixel
    if abs(sx / sy - 1.0) > scale_tol:
        raise ValueError(f'drawing is {x1 - x0} x {y1 - y0} px, which is not {width} x {length} m to scale '
                         f'({sx * 1000:.3f} vs {sy * 1000:.3f} mm per px)')
    nx = int(math.ceil((width + 2 * margin) / resolution))
    ny = int(math.ceil((length + 2 * margin) / resolution))
    # the grid is centred on the court; pad the drawing with black so the margin always exists
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    gx0, gy0 = cx - nx * resolution / 2 / sx, cy - ny * resolution / 2 / sy
    pad = int(math.ceil(max(margin / sx, margin / sy))) + 2
    black = np.pad(~free, pad, constant_values=True).astype(np.float32)
    src_x0, src_y0 = int(round(gx0)) + pad, int(round(gy0)) + pad
    src_x1 = src_x0 + int(round(nx * resolution / sx))
    src_y1 = src_y0 + int(round(ny * resolution / sy))
    crop = Image.fromarray(black[src_y0:src_y1, src_x0:src_x1], mode='F')
    frac = np.asarray(crop.resize((nx, ny), Image.BOX))               # black fraction per cell
    grid = np.where(frac >= 0.5, OCCUPIED, FREE).astype(np.uint8)
    origin = (-nx * resolution / 2, -ny * resolution / 2)
    return grid, origin


def map_yaml(image_name: str, resolution: float, origin: Tuple[float, float]) -> str:
    return (f'image: {image_name}\n'
            f'resolution: {resolution}\n'
            f'origin: [{origin[0]:.4f}, {origin[1]:.4f}, 0.0]\n'
            'negate: 0\n'
            'occupied_thresh: 0.65\n'
            'free_thresh: 0.196\n'
            'mode: trinary\n')


def load_free_mask(path: str) -> np.ndarray:
    """White (> 127 grey, after flattening any transparency onto white) = free."""
    Image.MAX_IMAGE_PIXELS = None          # the drawings are ~1 mm per px: ~94 Mpx for a squash court
    im = Image.open(path)
    if im.mode in ('RGBA', 'LA', 'P'):
        im = im.convert('RGBA')
        bg = Image.new('RGBA', im.size, (255, 255, 255, 255))
        bg.alpha_composite(im)
        im = bg
    return np.asarray(im.convert('L')) > 127


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('drawing', help='black-and-white PNG: white = free floor, the court = the white area')
    ap.add_argument('--court-size', nargs=2, type=float, metavar=('WIDTH', 'LENGTH'), required=True,
                    help='real court size in m: width (across the drawing), length (top to bottom)')
    ap.add_argument('--resolution', type=float, default=0.025, help='m per map cell (default 0.025)')
    ap.add_argument('--margin', type=float, default=0.3, help='m of wall kept around the court (default 0.3)')
    ap.add_argument('--out', required=True, help='output path without extension: writes OUT.pgm and OUT.yaml')
    a = ap.parse_args(argv)

    grid, origin = drawing_to_grid(load_free_mask(a.drawing), tuple(a.court_size), a.resolution, a.margin)
    out = os.path.expanduser(a.out)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    Image.fromarray(grid, mode='L').save(out + '.pgm')
    with open(out + '.yaml', 'w') as f:
        f.write(map_yaml(os.path.basename(out) + '.pgm', a.resolution, origin))
    occ = float((grid == OCCUPIED).mean())
    print(f'{out}.pgm: {grid.shape[1]} x {grid.shape[0]} cells at {a.resolution} m, origin {origin}, '
          f'{occ:.0%} occupied')
    print(f'{out}.yaml')


if __name__ == '__main__':
    main()
