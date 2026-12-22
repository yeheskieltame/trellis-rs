"""Blender: turn a real object into a test photo plus its true shape.
blender -b --factory-startup -P render_gt.py -- <model.obj|gltf> <out.png> <out.glb> <azimuth> <elevation> <size>
The photo has a transparent background. The shape is centred, longest side 1, Y up, camera on +Z.
Camera: 30 degree field of view, so the true camera is known for models that want one."""
import bpy, sys, os, math
from mathutils import Matrix, Vector

src, png, glb, az, el, size = sys.argv[sys.argv.index("--") + 1:]
az, el, size = math.radians(float(az)), math.radians(float(el)), int(size)
bpy.ops.wm.read_factory_settings(use_empty=True)
if src.endswith(".obj"):
    bpy.ops.wm.obj_import(filepath=src, up_axis="Z", forward_axis="Y")
    # Scans keep their only texture next to the mesh folder, not where the .mtl says.
    tex = os.path.join(os.path.dirname(src), "..", "materials", "textures", "texture.png")
    for m in bpy.data.materials:
        m.use_nodes = True
        n = m.node_tree.nodes
        bsdf = next(x for x in n if x.type == "BSDF_PRINCIPLED")
        for l in list(bsdf.inputs["Base Color"].links): m.node_tree.links.remove(l)
        t = n.new("ShaderNodeTexImage"); t.image = bpy.data.images.load(tex)
        m.node_tree.links.new(t.outputs[0], bsdf.inputs["Base Color"])
        bsdf.inputs["Roughness"].default_value = 0.5
else:
    bpy.ops.import_scene.gltf(filepath=src)
meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
bpy.context.view_layer.update()
pts = [o.matrix_world @ v.co for o in meshes for v in o.data.vertices]
lo = Vector([min(p[i] for p in pts) for i in range(3)]); hi = Vector([max(p[i] for p in pts) for i in range(3)])
# Turn the object instead of the camera: the camera always stands on -Y (glTF +Z).
fit = Matrix.Rotation(-az, 4, "Z") @ Matrix.Scale(1 / max(hi - lo), 4) @ Matrix.Translation(-(lo + hi) / 2)
for o in [o for o in bpy.context.scene.objects if o.parent is None]:
    o.matrix_world = fit @ o.matrix_world
bpy.context.view_layer.update()
bpy.ops.export_scene.gltf(filepath=glb, export_format="GLB", export_yup=True)

sc = bpy.context.scene
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); sc.collection.objects.link(cam); sc.camera = cam
cam.data.angle = math.radians(30)
d = 3.2
cam.location = (0, -d * math.cos(el), d * math.sin(el)); cam.rotation_euler = (math.pi / 2 - el, 0, 0)
w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True
w.node_tree.nodes["Background"].inputs[0].default_value = (0.9, 0.95, 1, 1); w.node_tree.nodes["Background"].inputs[1].default_value = 0.7
for pos, e, s in (((-2, -3, 3), 130, 2), ((3, -2, 1.5), 50, 3)):
    l = bpy.data.objects.new("l", bpy.data.lights.new("l", "AREA")); sc.collection.objects.link(l)
    l.data.energy, l.data.size, l.location = e, s, pos
    l.rotation_euler = (-Vector(pos)).to_track_quat("-Z", "Y").to_euler()
sc.render.engine = "CYCLES"; sc.cycles.samples = 48; sc.cycles.use_denoising = True
p = bpy.context.preferences.addons["cycles"].preferences; p.compute_device_type = "METAL"; p.get_devices()
for x in p.devices: x.use = x.type == "METAL"
sc.cycles.device = "GPU"
sc.render.film_transparent = True; sc.render.resolution_x = sc.render.resolution_y = size
sc.view_settings.view_transform = "Standard"
sc.render.image_settings.file_format = "PNG"; sc.render.image_settings.color_mode = "RGBA"; sc.render.filepath = os.path.abspath(png)
bpy.ops.render.render(write_still=True)
