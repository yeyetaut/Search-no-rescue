"""Render what the car's ZED would see at given arena poses, from the textured arena scan (8 Dec 2026).

  blender -b --factory-startup -P tools/mapping/render_view.py -- <courtmap.glb> <out_dir> <poses.json> [cam.json|-]
        [ideal_cones.json|-] [extras.json]

poses.json: [{"name": "p1", "x": 1.0, "y": -2.0, "yaw_deg": 90}, ...] in the ARENA frame (origin court centre, +x right,
+y towards the front wall, yaw 0 = facing +x). cam.json (optional): {"w": 640, "h": 360, "fx": 266.3, "cx": 318.4,
"cy": 186.0, "height": 0.148, "pitch_up_deg": 5.78, "roll_deg": 0.0}; defaults = the ZED's 640x360 calibration and the
8 Dec 15:04 floor calibration. Writes <name>.png per pose and cam.json (the camera used).

The scan (Mesh_1) has no floor; the floor is the drawn floor picture plane ("Screenshot ...", with the court lines
and mats), as in the team's Blender file.
ideal_cones.json ([[x, y], ...] arena frame): the scan's cones are blobs (no taper, no base plate), so these are cut
out of the scan and replaced by proper cones (0.35 m square plate 3 cm thick + a 0.63 m cone, base radius 0.14).
extras.json ([[x, y, width, height, yaw_deg, [r, g, b]], ...] arena frame): thin upright boards (standees with
posters, people) that are NOT in the scan: to test how localisation copes with things the map doesn't have.
Workbench, flat light, texture colours: albedo, no shading. A test harness for geometry and logic with an exact ground truth, not for the camera's real colours, blur or exposure.
"""
import json
import math
import os
import sys

import bpy

a = sys.argv[sys.argv.index('--') + 1:]
glb, out_dir, poses_file = a[0], a[1], a[2]
cam = dict(w=640, h=360, fx=266.2994689941406, cx=318.40936279296875, cy=185.9602508544922, height=0.148,
           pitch_up_deg=5.78, roll_deg=0.0)
if len(a) > 3 and a[3] not in ('', '-'):
    cam.update(json.load(open(a[3])))
ideal = json.load(open(a[4])) if len(a) > 4 and a[4] not in ('', '-') else []
extras = json.load(open(a[5])) if len(a) > 5 else []
poses = json.load(open(poses_file))
os.makedirs(out_dir, exist_ok=True)
CX, CY = 3.19, 4.86                                       # arena origin in the scan's court frame

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=glb)
scene = bpy.context.scene
for ob in scene.objects:
    if ob.type == 'MESH' and 'mobile robot map' in ob.name.lower():
        ob.hide_render = True                              # the obstacle drawing; the floor is the screenshot plane

if ideal:
    import bmesh
    scan = bpy.data.objects['Mesh_1']
    bm = bmesh.new()
    bm.from_mesh(scan.data)
    W = scan.matrix_world
    kill = [v for v in bm.verts if any(math.hypot((W @ v.co).x - (cx + CX), (W @ v.co).y - (cy + CY)) < 0.28
                                       and (W @ v.co).z < 0.9 for cx, cy in ideal)]
    bmesh.ops.delete(bm, geom=kill, context='VERTS')
    bm.to_mesh(scan.data)
    bm.free()
    img = bpy.data.images.new('cone_red', 4, 4)
    img.pixels = [0.80, 0.08, 0.05, 1.0] * 16
    mat = bpy.data.materials.new('cone')
    mat.use_nodes = True
    tex = mat.node_tree.nodes.new('ShaderNodeTexImage')
    tex.image = img
    mat.node_tree.links.new(tex.outputs['Color'], mat.node_tree.nodes['Principled BSDF'].inputs['Base Color'])
    for cx, cy in ideal:
        bpy.ops.mesh.primitive_cube_add(size=1, location=(cx + CX, cy + CY, 0.015))
        plate = bpy.context.active_object
        plate.scale = (0.35, 0.35, 0.03)
        bpy.ops.mesh.primitive_cone_add(vertices=32, radius1=0.14, radius2=0.012, depth=0.63,
                                        location=(cx + CX, cy + CY, 0.03 + 0.315))
        for ob in (plate, bpy.context.active_object):
            ob.data.materials.append(mat)
    print('IDEAL', len(ideal), 'cones; removed', len(kill), 'scan vertices')

for k, (ex, ey, ew, eh, eyaw, rgb) in enumerate(extras):
    img_e = bpy.data.images.new(f'extra{k}', 4, 4)
    img_e.pixels = [rgb[0], rgb[1], rgb[2], 1.0] * 16
    mat_e = bpy.data.materials.new(f'extra{k}')
    mat_e.use_nodes = True
    tex_e = mat_e.node_tree.nodes.new('ShaderNodeTexImage')
    tex_e.image = img_e
    mat_e.node_tree.links.new(tex_e.outputs['Color'], mat_e.node_tree.nodes['Principled BSDF'].inputs['Base Color'])
    bpy.ops.mesh.primitive_cube_add(size=1, location=(ex + CX, ey + CY, eh / 2))
    ob = bpy.context.active_object
    ob.scale = (ew, 0.03, eh)
    ob.rotation_euler = (0.0, 0.0, math.radians(eyaw))
    ob.data.materials.append(mat_e)
if extras:
    print('EXTRAS', len(extras), 'boards')

cd = bpy.data.cameras.new('ZED')
cd.sensor_fit = 'HORIZONTAL'
cd.sensor_width = 36.0
cd.lens = cam['fx'] * cd.sensor_width / cam['w']
cd.shift_x = (cam['w'] / 2 - cam['cx']) / cam['w'] * -1.0
cd.shift_y = (cam['cy'] - cam['h'] / 2) / cam['w']        # (checked on renders: rows land where project() says)
cd.clip_start, cd.clip_end = 0.02, 50.0
co = bpy.data.objects.new('ZED', cd)
scene.collection.objects.link(co)
scene.camera = co
r = scene.render
r.engine = 'BLENDER_WORKBENCH'
r.resolution_x, r.resolution_y, r.resolution_percentage = cam['w'], cam['h'], 100
r.image_settings.file_format = 'PNG'
scene.view_settings.view_transform = 'Standard'
sh = scene.display.shading
sh.light, sh.color_type = 'FLAT', 'TEXTURE'
sh.show_shadows = sh.show_cavity = sh.show_object_outline = sh.show_specular_highlight = False
sh.background_type = 'VIEWPORT'
sh.background_color = (0.62, 0.66, 0.72)      # ~ the scan walls' colour: the real walls go on up (the scan stops at 2.1 m)

for p in poses:
    yaw = math.radians(p['yaw_deg'])
    co.location = (p['x'] + CX, p['y'] + CY, cam['height'])
    # Blender camera looks down its -Z, up +Y. Euler XYZ: X tilts it up from straight down (90 deg = level),
    # Y rolls it about the view axis, Z turns it: Z = yaw - 90 deg faces the arena heading `yaw`.
    co.rotation_euler = (math.radians(90 + cam['pitch_up_deg']), math.radians(-cam['roll_deg']), yaw - math.pi / 2)
    r.filepath = os.path.join(out_dir, f"{p['name']}.png")
    bpy.ops.render.render(write_still=True)
json.dump(cam, open(os.path.join(out_dir, 'cam.json'), 'w'), indent=1)
print('RENDERED', len(poses), 'views ->', out_dir)
