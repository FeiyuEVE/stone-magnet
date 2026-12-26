from pathlib import Path
import os,numpy as np
from scipy import ndimage as nd
from PIL import Image
os.chdir(Path(__file__).resolve().parents[1])
from versions import allocate, asset, save_note
version=allocate()
print(f'Generating model/{version}/',flush=True)
def photo(b):
    im=np.array(Image.open('model/'+('8.25' if b else '6.65')+'.png'),float)
    r,g,bl=im[:,:,:3].transpose(2,0,1)
    ink=np.clip((r-bl-12)/60,0,1)*np.clip((r-29)/75,0,1)
    mask=np.zeros_like(r)
    boxes=([(124,400,199,547),(220,390,286,480),(302,371,370,460),(382,347,449,430),(461,324,535,424)] if b else [(123,288,215,410),(248,250,318,370),(354,208,450,330),(490,173,579,292)])
    for l,t,h,k in boxes: mask[t:k,l:h]=1
    y,x=np.mgrid[360:0:-1,0:1200]/10
    if b:
        u=(6.45*x-3-1.26*y)/(1+.002*x-.00054*y)
        d=y*(6-.00257*u)
        v=604-.3*u-d
    else:
        d=y*5.65
        u=x*5.48-.29*d
        v=495-.32*u-d
    a=nd.map_coordinates(ink*mask,[v,u],order=1)
    rgb=np.stack([nd.map_coordinates(c,[v,u],order=1) for c in (r,g,bl)],-1)
    save_note(version,f'ref{b}.png',Image.fromarray(rgb.astype('uint8')))
    save_note(version,f'ink{b}.png',Image.fromarray(np.uint8(a*255)))
    return a,rgb
import trimesh as tm
from scipy.interpolate import PchipInterpolator
from trimesh.visual.material import PBRMaterial
scene=tm.Scene()
def sat(a):return np.clip(a,0,1)
def smooth(a):
    a=sat(a)
    return a*a*(3-2*a)
def stone(b):
    ink,rgb=photo(b)
    from lettering import lettering,engrave
    field=lettering(b,version)
    from relief import video_shadows,gullies
    shadows=video_shadows(b,rgb,version)
    rng=np.random.default_rng(502+b)
    nx,ny=920,280
    u=np.linspace(0,1,nx+1)
    xx=120*(u-.60*np.sin(2*np.pi*u)/(2*np.pi))
    # One shared ridge, sampled along the two rectified silhouettes in opposite directions
    from landmark import skyline,rock_photo
    H=skyline(xx)
    for w,k in [(1.55,.095),(.54,.065),(.26,.026)]:
        H+=k*np.interp(xx,np.arange(0,121,w),np.random.default_rng(int(w*100)).normal(size=len(np.arange(0,121,w))))
    if b:H=H[::-1]
    t=np.linspace(0,1,ny+1)[:,None]
    s=t+.69*t**4*(1-t)
    x,y=np.broadcast_arrays(xx,s*H)
    def noise(a,c,X=x,Y=y):
        table=rng.standard_normal((int(44/c)+10,int(130/a)+10))
        return nd.map_coordinates(table,[Y/c+4,X/a+4],order=3,mode='reflect')
    warp=noise(6,6)*.52+noise(1.8,2.2)*.16
    X=x+warp+(.13 if b else -.21)*y
    # Local fracture scale and frequency vary across the weathered surface.
    arc=y+11*t**5
    warp=noise(4,5,x,arc)*.55+noise(1.2,1.7,x,arc)*.19+noise(.45,.44,x,arc)*.067
    coarse=noise(6,7,x,arc)*.52+noise(2.7,4,x,arc)*.27
    # Register video detail to the new stone axes.
    original=np.array([0,25.5,44,60.6,77.5,95.8,120] if b else [0,32,54.6,77,99.5,120])
    target=np.array([0,29.1,43.5,56.7,71.5,87.6,120] if b else [0,33.4,51.5,70.6,91.3,120])
    vx=np.interp(x,target,original)
    vy=y*1.215
    veins=gullies(b,vx if b else x,vy if b else y,warp)
    photo_data=rock_photo(b,x,y,H)
    intensity=.58+.53*sat(noise(7,8,x,arc))+.32*sat(veins)
    flake=noise(.76,1.45,x+warp,arc)*.103+noise(.32,.46,x,arc)*.068+noise(.17,.21,x,arc)*.032
    detail=flake*intensity+noise(1.7,.64,x+warp,arc)*.055
    observed=nd.map_coordinates(shadows,[360-10*vy,vx*10],order=1,mode='nearest')
    detail+=photo_data*(.46 if b else .51)
    detail-=observed*2.1*smooth((H-y)/4)*smooth(y/3)*smooth(np.minimum(x,120-x)/10)
    dist=field(x,y)
    D=np.interp(xx,[0,10,22,38,54,65,73,81,94,110,120],
         [14,18,21,22,21,20,17,16,16,16,13] if b else [16,21,23,22,22,21,19,18,19,17,13])
    edge=np.minimum(x,120-x)
    dome=(1-s**4.25)**.48*(1-(1-edge/60)**10)**.46
    # The chisel runs over the rock, leaving gradual transitions near the inscription.
    recess=veins*(1-.82*smooth((dist+1.95)/2.12))
    rock=coarse*(1-.41*smooth((dist+3)/3))+detail*(1-.97*smooth((dist+2.2)/2.15))
    z=.85+(D-.85)*dome+(rock-recess)*smooth(dome/.59)
    idx=np.arange(x.size).reshape(x.shape)
    v=np.stack([x-60,y,z],-1).reshape(-1,3)
    a=idx[:-1,:-1].ravel()
    n=nx+1
    f=[np.stack([a,a+1,a+n+1],1),np.stack([a,a+n+1,a+n],1)]
    ring=np.r_[idx[0,:-1],idx[:-1,-1],idx[-1,:0:-1],idx[:0:-1,0]]
    back=v[ring].copy()
    back[:,2]=0
    v=np.vstack([v,back])
    q=x.size+np.arange(len(ring))
    r=np.roll(ring,-1)
    p=np.roll(q,-1)
    f.extend([np.stack([ring,q,p],1),np.stack([ring,p,r],1)])
    from pockets import pocket_back
    v,back_faces=pocket_back(v,q)
    f.append(back_faces)
    f=np.vstack(f)
    name=['truth','service'][b]
    v,f,gold=engrave(v,f,x.size,field)
    mesh=tm.Trimesh(v,f,process=False)
    with asset(version,name+'.stl').open('xb') as out:
        mesh.export(out,file_type='stl')
    print(name,mesh.extents,mesh.volume,mesh.is_watertight,mesh.is_winding_consistent,flush=True)
    for label,mask,color,metal,rough in [('slate',~gold,[96,111,124,255],.17,.52),('gold',gold,[248,157,33,255],.63,.39)]:
        part=tm.Trimesh(v,f[mask],process=False)
        part.remove_unreferenced_vertices()
        part.visual=tm.visual.TextureVisuals(material=PBRMaterial(name=label,baseColorFactor=color,metallicFactor=metal,roughnessFactor=rough))
        part.apply_translation([0,18-36*b,0])
        part.apply_scale(.001)
        scene.add_geometry(part,node_name=name+'_'+label,geom_name=name+'_'+label)
for b in range(2):stone(b)
def write_glb(name, obj):
    with asset(version,name+'.glb').open('xb') as out:
        out.write(obj.export(file_type='glb',include_normals=True))

write_glb('pair',scene)
# DSH uses a Z-up holder and starts looking from (1,.62,.9).
# Orient only the dedicated phone copy, keeping the print coordinates intact.
look=np.array([1.,.62,.9])
look/=np.linalg.norm(look)
right=np.cross([0,1,0],look)
right/=np.linalg.norm(right)
basis=np.column_stack([right,np.cross(look,right),look])
matrix=np.eye(4)
matrix[:3,:3]=np.array([[1,0,0],[0,0,-1],[0,1,0]]) @ basis
matrix[:3,3]=-matrix[:3,:3] @ scene.bounds.mean(axis=0)
scene.apply_transform(matrix)
# The phone viewer lights pale materials strongly. Separate slate from gold.
for part in scene.geometry.values():
    mat=part.visual.material
    if mat.name=='slate':
        mat.baseColorFactor=[46,57,69,255]
        mat.roughnessFactor=.84
    else:
        mat.baseColorFactor=[224,122,12,255]
        mat.metallicFactor=.46
        mat.roughnessFactor=.54
write_glb('mobile',scene)
