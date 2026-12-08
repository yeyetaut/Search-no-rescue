"""Render the arena scan straight down, at a known scale: the court floor's colours (red lines, zone mats) as an image.

Run with Blender (headless), on a .blend or on a mesh file (.obj / .glb / .ply):
  blender -b -P tools/mapping/render_topdown.py -- <scene.blend|mesh> <out_dir> [res_m=0.005] [hide=Name,Name]

Writes into out_dir:
  topdown_<mode>.png   one per colour source tried (material, texture, attribute, eevee); pick the one with the lines
  topdown.json         the pixel <-> metre mapping: x = x0 + col * res, y = y1 - row * res (Blender world, Z up)

Coordinates: the court scan has the court interior at x 0..6.38, y 0..9.72 (+y = front wall), floor at z = 0, as in
Floor.ply. The camera sits 20 m up looking straight down (orthographic), so walls show only as their top edges.
Objects whose name contains "Mobile_Robot_Map" (the obstacle drawing used as a reference plane) are hidden by default.
"""
import json
import os
import sys

import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
if len(argv) < 2:
    raise SystemExit(__doc__)
src, out_dir = os.path.abspath(argv[0]), os.path.abspath(argv[1])
res = float(argv[2]) if len(argv) > 2 else 0.005
hide = ['Mobile_Robot_Map'] + (argv[3].split(',') if len(argv) > 3 else [])
os.makedirs(out_dir, exist_ok=True)

if src.endswith('.blend'):
    bpy.ops.wm.open_mainfile(filepath=src)
else:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    ext = os.path.splitext(src)[1].lower()
    if ext == '.obj':
        bpy.ops.wm.obj_import(filepath=src)                  # Blender's OBJ export is Y-up; import undoes it
    elif ext in ('.glb', '.gltf'):
        bpy.ops.import_scene.gltf(filepath=src)
    elif ext == '.ply':
        bpy.ops.wm.ply_import(filepath=src)
    else:
        raise SystemExit(f'unknown file type {ext}')

scene = bpy.context.scene
meshes = []
for ob in scene.objects:
    if ob.type != 'MESH':
        continue
    if any(h and h.lower() in ob.name.lower() for h in hide):
        ob.hide_render = True
        print(f'hidden: {ob.name}')
        continue
    if not ob.hide_render:
        meshes.append(ob)
if not meshes:
    raise SystemExit('no mesh to render')

# Frame on the bounding box of what is rendered (world coordinates)
pts = [ob.matrix_world @ Vector(c) for ob in meshes for c in ob.bound_box]
x0, x1 = min(p.x for p in pts), max(p.x for p in pts)
y0, y1 = min(p.y for p in pts), max(p.y for p in pts)
z1 = max(p.z for p in pts)
pad = 0.1
x0, x1, y0, y1 = x0 - pad, x1 + pad, y0 - pad, y1 + pad
W, H = int(round((x1 - x0) / res)), int(round((y1 - y0) / res))
x1, y1 = x0 + W * res, y0 + H * res                          # exact pixel grid
print(f'meshes: {[o.name for o in meshes]}; x {x0:.3f}..{x1:.3f} y {y0:.3f}..{y1:.3f} -> {W}x{H} px at {res} m')

for ob in [o for o in scene.objects if o.type == 'CAMERA']:
    ob.hide_render = True
cam_data = bpy.data.cameras.new('TopDown')
cam_data.type = 'ORTHO'
cam_data.ortho_scale = max(x1 - x0, y1 - y0)
cam_data.clip_start, cam_data.clip_end = 0.1, z1 + 50
cam = bpy.data.objects.new('TopDown', cam_data)
scene.collection.objects.link(cam)
cam.location = ((x0 + x1) / 2, (y0 + y1) / 2, z1 + 20)
cam.rotation_euler = (0, 0, 0)                               # looks down -Z, image up = +Y
scene.camera = cam
r = scene.render
r.resolution_x, r.resolution_y, r.resolution_percentage = W, H, 100
r.pixel_aspect_x = r.pixel_aspect_y = 1
r.image_settings.file_format = 'PNG'
r.image_settings.color_mode = 'RGB'
r.film_transparent = False
scene.view_settings.view_transform = 'Standard'               # true colours, no Filmic/AgX tone curve
scene.view_settings.look = 'None'

done = []
for mode in ('TEXTURE', 'VERTEX', 'ATTRIBUTE', 'MATERIAL'):          # vertex colours: VERTEX (5.2), ATTRIBUTE (older)
    try:
        r.engine = 'BLENDER_WORKBENCH'
        sh = scene.display.shading
        sh.light = 'FLAT'
        sh.color_type = mode
        sh.show_shadows = sh.show_cavity = sh.show_object_outline = False
        sh.show_specular_highlight = False
        r.filepath = os.path.join(out_dir, f'topdown_{mode.lower()}.png')
        bpy.ops.render.render(write_still=True)
        done.append(r.filepath)
    except Exception as e:  # noqa: BLE001
        print(f'{mode}: {e}')
try:                                                          # the file's own materials, as Material Preview shows
    r.engine = 'BLENDER_EEVEE_NEXT' if 'BLENDER_EEVEE_NEXT' in [e.identifier for e in
               bpy.types.RenderSettings.bl_rna.properties['engine'].enum_items] else 'BLENDER_EEVEE'
    if scene.world is None:
        scene.world = bpy.data.worlds.new('W')
    if not getattr(scene.world, 'node_tree', None):
        scene.world.use_nodes = True
    bg = scene.world.node_tree.nodes.get('Background')
    if bg:
        bg.inputs[0].default_value = (1, 1, 1, 1)
        bg.inputs[1].default_value = 1.0
    r.filepath = os.path.join(out_dir, 'topdown_eevee.png')
    bpy.ops.render.render(write_still=True)
    done.append(r.filepath)
except Exception as e:  # noqa: BLE001
    print(f'eevee: {e}')

json.dump({'source': src, 'res_m': res, 'x0': x0, 'x1': x1, 'y0': y0, 'y1': y1, 'width': W, 'height': H,
           'note': 'pixel (col,row) centre -> x = x0 + (col+0.5)*res, y = y1 - (row+0.5)*res; Blender world, Z up',
           'images': [os.path.basename(p) for p in done]},
          open(os.path.join(out_dir, 'topdown.json'), 'w'), indent=1)
print('wrote', done)
