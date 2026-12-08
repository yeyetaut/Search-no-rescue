"""Height map of the arena from the textured scan: the tallest scan point per cell, arena frame (8 Dec 2026).

  blender -b --factory-startup -P tools/mapping/scan_heightmap.py -- <courtmap.glb> <out.npz> [res=0.05]

Cells outside the court interior, and scan wall fringe taller than 1.9 m, are wall: height 5 m (the real walls are
far taller than the camera sees). Scan noise under 3 cm is floor (0). Used by sar_mission.skyline (the skyline /
wall-base fix) and the synthetic tests. Arena frame: origin court centre, +x right, +y towards the front wall.
"""
import sys

import bpy
import numpy as np

a = sys.argv[sys.argv.index('--') + 1:]
glb, out = a[0], a[1]
res = float(a[2]) if len(a) > 2 else 0.05
CX, CY, HX, HY = 3.19, 4.86, 3.19, 4.86
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=glb)
ob = bpy.data.objects['Mesh_1']
v = np.empty(len(ob.data.vertices) * 3, np.float32)
ob.data.vertices.foreach_get('co', v)
v = v.reshape(-1, 3)
M = np.array(ob.matrix_world)
v = v @ M[:3, :3].T + M[:3, 3]
tri = np.empty(len(ob.data.polygons) * 3, np.int64)            # glTF import gives triangles
ob.data.polygons.foreach_get('vertices', tri) if all(len(p.vertices) == 3 for p in ob.data.polygons[:100]) else None
tri = tri.reshape(-1, 3)
pts = [v]
for w in ((1 / 3, 1 / 3, 1 / 3), (0.5, 0.5, 0), (0, 0.5, 0.5), (0.5, 0, 0.5)):
    pts.append(w[0] * v[tri[:, 0]] + w[1] * v[tri[:, 1]] + w[2] * v[tri[:, 2]])
P = np.vstack(pts)
P[:, 0] -= CX
P[:, 1] -= CY
x0, y0 = -HX - 0.3, -HY - 0.3
nx, ny = int(round((2 * HX + 0.6) / res)), int(round((2 * HY + 0.6) / res))
H = np.zeros((ny, nx), np.float32)
ix = np.clip(((P[:, 0] - x0) / res).astype(int), 0, nx - 1)
iy = np.clip(((P[:, 1] - y0) / res).astype(int), 0, ny - 1)
np.maximum.at(H, (iy, ix), np.clip(P[:, 2], 0, 5))
H[H < 0.03] = 0.0
cx = x0 + (np.arange(nx) + 0.5) * res
cy = y0 + (np.arange(ny) + 0.5) * res
outside = (np.abs(cx)[None, :] > HX) | (np.abs(cy)[:, None] > HY)
# within 30 cm of a wall, a cell is wall only where the scan has the wall's height (> 1 m); the low lumps along
# the wall's foot are scan noise and count as floor (8 Dec: treating them as wall moved the wall base up to 30 cm
# inward, and as obstacles they stood in front of the wall). The nearest obstacles are > 1 m from the walls.
near_wall = (np.abs(cx)[None, :] > HX - 0.3) | (np.abs(cy)[:, None] > HY - 0.3)
H[near_wall & (H <= 1.0)] = 0.0
H[outside | (H > 1.9) | (near_wall & (H > 1.0))] = 5.0
np.savez_compressed(out, H=H, res=res, x0=x0, y0=y0)
print('HEIGHTMAP', H.shape, 'res', res, 'obstacle cells', int(((H > 0) & (H < 5)).sum()), 'wall cells', int((H >= 5).sum()))
