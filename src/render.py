import bpy, mathutils
from pathlib import Path
folder=Path(__file__).resolve().parents[1]
bpy.ops.wm.read_factory_settings(use_empty=True)
sc=bpy.context.scene
bpy.ops.import_scene.gltf(filepath=str(folder/'model/pair.glb'))
for ob in list(sc.objects):
    if ob.type=='MESH':
        ob.scale*=1000
        for face in ob.data.polygons: face.use_smooth=True
        # keep backing and edge planes sharp
        for p in ob.data.polygons:
            if p.normal.y>.999 or p.normal.z<-.999: p.use_smooth=False
def aim(o,target):
    o.rotation_euler=(mathutils.Vector(target)-o.location).to_track_quat('-Z','Y').to_euler()
bpy.ops.mesh.primitive_plane_add(size=1000,location=(0,.15,17),rotation=(1.5707963,0,0))
mat=bpy.data.materials.new('paper')
mat.diffuse_color=(.59,.56,.50,1)
bpy.context.object.data.materials.append(mat)
sc.world=bpy.data.worlds.new('room')
sc.world.color=(.16,.18,.2)
for pt,power,size,color in [((-65,-65,101),190000,72,(1,.92,.82)),((70,-45,55),84000,56,(.78,.88,1)),((15,-95,-20),40000,48,(1,.84,.67))]:
    bpy.ops.object.light_add(type='AREA',location=pt)
    ob=bpy.context.object
    ob.data.energy=power*.21
    ob.data.size=size
    ob.data.color=color
    aim(ob,(0,0,17))
bpy.ops.object.camera_add(location=(22,-260,66))
cam=sc.camera=bpy.context.object
aim(cam,(0,-10,17))
cam.data.type='ORTHO'
cam.data.ortho_scale=142
import sys
if "--raking" in sys.argv:
    cam.location=(-88,-236,-58)
    aim(cam,(0,-10,17))
    cam.data.ortho_scale=144
    lamps=[o for o in sc.objects if o.type=="LIGHT"]
    for lamp,energy in zip(lamps,[54000,3300,1800]): lamp.data.energy=energy
    lamps[0].location=(-132,-58,70)
    lamps[0].data.size=43
    aim(lamps[0],(0,0,18))
sc.render.engine='CYCLES'
sc.cycles.samples=24
sc.cycles.use_denoising=False
sc.render.resolution_x=1600
sc.render.resolution_y=1060
sc.view_settings.look='AgX - Medium High Contrast'
sc.render.filepath=str(folder/('notes/raking.png' if '--raking' in sys.argv else 'notes/preview.png'))
bpy.ops.render.render(write_still=True)
