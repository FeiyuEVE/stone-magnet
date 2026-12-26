from pathlib import Path
import os,numpy as np
from scipy import ndimage as nd
from PIL import Image
os.chdir(Path(__file__).resolve().parents[1])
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
    Image.fromarray(rgb.astype('uint8')).save(f'notes/ref{b}.png')
    Image.fromarray(np.uint8(a*255)).save(f'notes/ink{b}.png')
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
    field=lettering(b)
    from relief import video_shadows,gullies
    shadows=video_shadows(b,rgb)
    rng=np.random.default_rng(502+b)
    nx,ny=920,280
    u=np.linspace(0,1,nx+1)
    xx=120*(u-.60*np.sin(2*np.pi*u)/(2*np.pi))
    # One shared ridge, sampled along the two rectified silhouettes in opposite directions
    knots=[0,1,3,6,10,14,18,23,28,34,38,43,47,51,55,59,64,69,73,77,82,86,91,95,99,104,110,114,117,119,120]
    heights=[9,13,17,20,23,25.4,27.4,29.5,31.1,31.7,32.1,33.6,33.8,33.1,33.5,34.1,34.5,34.7,34.1,34.3,33.1,33,32.3,32.1,31.4,30.1,27,24.7,21,17,12]
    H=PchipInterpolator(knots,heights)(xx)
    for w,k in [(2,.23),(.63,.13),(.26,.06)]:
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
    veins=gullies(b,x,y,warp)
    intensity=.58+.53*sat(noise(7,8,x,arc))+.32*sat(veins)
    flake=noise(.76,1.45,x+warp,arc)*.103+noise(.32,.46,x,arc)*.068+noise(.17,.21,x,arc)*.032
    detail=flake*intensity+noise(1.7,.64,x+warp,arc)*.055
    observed=nd.map_coordinates(shadows,[360-10*y,x*10],order=1,mode='nearest')
    detail-=observed*4.7*smooth((H-y)/4)*smooth(y/3)*smooth(np.minimum(x,120-x)/10)
    dist=field(x,y)
    D=np.interp(xx,[0,10,22,38,54,65,73,81,94,110,120],
         [14,18,21,22,21,20,17,16,16,16,13] if b else [16,21,23,22,22,21,19,18,19,17,13])
    edge=np.minimum(x,120-x)
    dome=(1-s**3.35)**.48*(1-(1-edge/60)**9)**.49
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
    # Strip triangulation of flat back, fans at the two short ends
    bot=q[:nx+1]
    top=q[nx+ny:2*nx+ny+1][::-1]
    f.extend([np.stack([bot[1:-1],top[1:-1],bot[2:]],1),np.stack([bot[1:-1],top[:-2],top[1:-1]],1)])
    for side,pivot in [(q[nx:nx+ny+1],top[-2]),(np.r_[q[2*nx+ny:],q[0]],bot[1])]:
        f.append(np.stack([side[1:],side[:-1],np.full(ny,pivot)],1))
    f=np.vstack(f)
    name=['truth','service'][b]
    v,f,gold=engrave(v,f,x.size,field)
    mesh=tm.Trimesh(v,f,process=False)
    mesh.export('model/'+name+'.stl')
    print(name,mesh.extents,mesh.volume,mesh.is_watertight,mesh.is_winding_consistent,flush=True)
    for label,mask,color,metal,rough in [('slate',~gold,[88,105,120,255],.17,.52),('gold',gold,[248,157,33,255],.63,.39)]:
        part=tm.Trimesh(v,f[mask],process=False)
        part.remove_unreferenced_vertices()
        part.visual=tm.visual.TextureVisuals(material=PBRMaterial(name=label,baseColorFactor=color,metallicFactor=metal,roughnessFactor=rough))
        part.apply_translation([0,21-42*b,0])
        part.apply_scale(.001)
        scene.add_geometry(part,node_name=name+'_'+label,geom_name=name+'_'+label)
for b in range(2):stone(b)
scene.export('model/pair.glb',include_normals=True)
from shapely.geometry import Polygon
with open('model/magnetic-sheet.svg','w') as out:
    print('<svg xmlns="http://www.w3.org/2000/svg" width="130mm" height="84mm" viewBox="0 0 130 84">',file=out)
    for b,name in enumerate(['truth','service']):
        m=tm.load_mesh('model/'+name+'.stl')
        face=m.submesh([np.where(m.face_normals[:,2]<-.99999)[0]],append=True)
        xy=face.outline().discrete[0][:,:2]
        line=Polygon(xy).buffer(-.7).simplify(.08).exterior.coords
        print('<polygon fill="none" stroke="black" stroke-width=".15" points="'+' '.join(f'{65-x:.3f},{39+39*b-y:.3f}' for x,y in line)+'"/>',file=out)
    print('</svg>',file=out)
