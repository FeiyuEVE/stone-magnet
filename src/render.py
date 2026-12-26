import bpy, mathutils, sys, re
from pathlib import Path
folder=Path(__file__).resolve().parents[1]
args=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
if '--version' in args:
    version=args[args.index('--version')+1]
    if not re.fullmatch(r'v[0-9]+',version):
        raise ValueError('Expected --version vNNN')
else:
    version=max((p.parent.name for p in (folder/'model').glob('v*/v*-pair.glb')
                 if (p.parent/(p.parent.name+'-mobile.glb')).exists()),
                key=lambda s:int(s[1:]))
source=folder/'model'/version/(version+'-pair.glb')
bpy.ops.wm.read_factory_settings(use_empty=True)
sc=bpy.context.scene
bpy.ops.import_scene.gltf(filepath=str(source))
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
bpy.ops.object.camera_add(location=(9,-260,39))
cam=sc.camera=bpy.context.object
aim(cam,(0,-10,14))
cam.data.type='ORTHO'
cam.data.ortho_scale=142
if "--raking" in sys.argv:
    cam.location=(-88,-236,-58)
    aim(cam,(0,-10,14))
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
sc.render.resolution_y=930
sc.view_settings.look='AgX - Medium High Contrast'
if '--back' in args:
    # View both flat backs in the same order, with a shallow grazing angle.
    for ob in sc.objects:
        if ob.type=='MESH' and ob.name!='Plane':
            ob.matrix_world=mathutils.Matrix.Rotation(3.141592653589793,4,'Z') @ ob.matrix_world
    for ob in sc.objects:
        if ob.type=='MESH' and ob.name=='Plane':
            ob.location.y=26
    cam.location=(24,-245,105)
    aim(cam,(0,3,14))
kind='back' if '--back' in args else 'raking' if '--raking' in args else 'preview'
notes=folder/'notes'/version
notes.mkdir(parents=True,exist_ok=True)
number=1
while True:
    suffix='' if number==1 else f'-{number:02d}'
    dest=notes/f'{version}-{kind}{suffix}.png'
    try:
        dest.touch(exist_ok=False)
        break
    except FileExistsError:
        number+=1
sc.render.filepath=str(dest)
bpy.ops.render.render(write_still=True)
