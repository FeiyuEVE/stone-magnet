"""Sample two historical inscriptions without changing the stroke proportions."""
from PIL import Image
from versions import save_note
import numpy as np
from scipy import ndimage as nd

def lettering(side,version):
    # Source rectangles in px, horizontal and vertical centres in mm.
    # The four carved blocks read right to left. Move the blocks, never mirror them.
    scale=32
    if not side:
        r,g,b=np.array(Image.open('model/ink/stone.jpg').convert('RGB'),float).transpose(2,0,1)
        ink=np.clip((r-g-12)/66,0,1)
        top,bottom=680,1140
        positions=[(1360,1750,33.4,13.6),(925,1330,51.5,13.7),
                   (490,896,70.6,13.9),(62,453,91.3,12.9)]
        ratio=15.4/417
    else:
        ink=1-np.array(Image.open('model/ink/gong.png').convert('L'),float)/255
        top,bottom=3,107
        positions=[(25,95,29.1,12.7),(105,164,43.5,13.6),(174,228,56.7,12.8),
                   (231,296,71.5,13.3),(300,378,87.6,13.1)]
        ratio=18.0/94
    canvas=Image.new('L',(120*scale,36*scale))
    for left,right,x,y in positions:
        tile=ink[top:bottom,left:right]
        lab,n=nd.label(tile>.42)
        counts=np.bincount(lab.ravel())
        fg=(lab>0)&(counts[lab]>(3 if side else 35))
        rows,cols=np.where(fg)
        # Retain greys along the edges for subpixel antialiasing.
        tile=tile*nd.binary_dilation(fg,iterations=2)
        crop=tile[rows.min()-2:rows.max()+3,cols.min()-2:cols.max()+3]
        H,W=np.round(np.array(crop.shape)*ratio*scale).astype(int)
        stamp=Image.fromarray(np.uint8(crop*255)).resize((W,H),Image.Resampling.BICUBIC)
        canvas.paste(stamp,(round(x*scale-W/2),round((36-y)*scale-H/2)))
    mask=nd.gaussian_filter(np.asarray(canvas,dtype=float),1.08)>125
    D=(nd.distance_transform_edt(mask)-nd.distance_transform_edt(~mask))/scale
    D=nd.gaussian_filter(D,1.35)+(.042 if side else .048)
    save_note(version,f'brush{side}.png',Image.fromarray(np.uint8(np.clip(128+D*3000,0,255))))
    def sample(x,y):
        return nd.map_coordinates(D,[(36-y)*scale-.5,x*scale-.5],order=1,mode='nearest')
    return sample

def engrave(vertices,faces,front_count,field):
    # Split shared edges at the bevel, preserving the planar walls and backing.
    d=field(vertices[:,0]+60,vertices[:,1])
    d[front_count:]=-100
    for band in (.46,.14):
        region=(np.abs(d[faces])<band).any(axis=1)
        tri=faces[region]
        edges=tri[:,[[0,1],[1,2],[2,0]]].reshape(-1,2)
        edges.sort(axis=1)
        unique,inv=np.unique(edges,axis=0,return_inverse=True)
        mid=vertices[unique].mean(axis=1)
        dm=field(mid[:,0]+60,mid[:,1])
        take=np.abs(dm)<band-.035
        ids=np.full(len(mid),-1)
        ids[take]=len(vertices)+np.arange(take.sum())
        vertices=np.vstack((vertices,mid[take]))
        d=np.r_[d,dm[take]]
        points=ids[inv].reshape(-1,3)
        count=(points>=0).sum(axis=1)
        out=[faces[~region],tri[count==0]]
        a,b,c=tri[count==3].T
        p,q,r=points[count==3].T
        def add(*rows):
            out.extend(np.column_stack(row) for row in rows)
        add((a,p,r),(p,b,q),(r,q,c),(p,q,r))
        for j in range(3):
            one=(count==1)&(points[:,j]>=0)
            a,b,c=np.roll(tri[one],-j,axis=1).T
            p=points[one,j]
            add((a,p,c),(p,b,c))
            two=(count==2)&(points[:,(j+2)%3]<0)
            a,b,c=np.roll(tri[two],-j,axis=1).T
            p,q,_=np.roll(points[two],-j,axis=1).T
            add((p,b,q),(a,p,q),(a,q,c))
        faces=np.vstack(out)
    # Broad recess with a polished floor and sloping shoulders.
    k=np.clip((d+.19)/.405,0,1)
    vertices[:,2]-=.80*k*k*(3-2*k)+.09*np.clip(d/.62,0,1)
    return vertices,faces,d[faces].mean(axis=1)>0
