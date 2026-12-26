"""Register the moving views to the letter centres, using the original frame crops."""
import numpy as np
from PIL import Image
from versions import save_note
from scipy import ndimage as nd
from scipy.interpolate import RBFInterpolator, PchipInterpolator
from scipy.spatial import cKDTree

def sat(x):return np.clip(x,0,1)
def confidence(x):
    a=sat(x)
    return a*a*(3-2*a)

# Tie points from the straight foot, glyph centres, fork and outside shoulders
views=[
    ([(5,2),(16,18),(35,16),(42,2),(52,28),(57,16),(78,17),(88,5),(100,17),(113,17),(69,33)],
    [('6.55',[(33,473),(84,375),(171,350),(217,426),(256,234),(290,313),(402,278),(469,337),(531,240),(597,214),(354,194)]),
     ('3.35',[(-52,265),(12,172),(108,159),(147,241),(192,55),(227,135),(339,108),(415,165),(466,87),(535,85),(292,9)]),
     ('3.1',[(-56,614),(10,522),(106,492),(148,568),(189,386),(225,466),(341,432),(422,492),(469,407),(538,405),(288,331)])]),
    ([(3,2),(16,21),(29,15),(34,1),(46,17),(58,2),(62,17),(72,2),(73,29),(78,19),(85,28),(95,17),(111,17),(117,4)],
     [('8.65',[(39,434),(108,305),(175,317),(211,386),(264,283),(344,341),(345,253),(420,310),(384,182),(422,221),(445,171),(505,201),(575,184),(603,225)]),
      ('3.35',[(-32,608),(62,435),(120,483),(149,550),(224,461),(291,522),(312,451),(374,510),(381,369),(404,422),(447,368),(496,411),(571,394),(607,450)]),
      ('8.45',[(31,581),(94,463),(169,480),(197,540),(261,435),(342,493),(349,417),(419,467),(398,342),(429,384),(453,334),(506,374),(577,363),(612,398)])])]
def video_shadows(b,rgb,version):
    yy,xx=np.mgrid[360:0:-1,0:1200]/10
    dest=np.stack((xx,yy),-1)
    marks,frames=views[b]
    views_rgb=[rgb]
    for name,src in frames:
        pos=RBFInterpolator(np.array(marks,float),np.array(src,float),smoothing=12)(dest.reshape(-1,2)).reshape(dest.shape)
        im=np.asarray(Image.open('model/'+name+'.png'),float)
        views_rgb.append(np.stack([nd.map_coordinates(c,[pos[:,:,1],pos[:,:,0]],order=1,mode='nearest') for c in im.transpose(2,0,1)[:3]],-1))
    samples=[]
    for i,color in enumerate(views_rgb):
        r,g,blue=color.transpose(2,0,1)
        good=nd.minimum_filter((blue>r+1)&(blue<211)&(blue>39),size=9)
        lum=(g+blue)*.5
        blur=lambda a,k:nd.gaussian_filter(a,k)
        base=blur(lum*good,18)/np.maximum(blur(good*1.,18),.01)
        delta=(base-blur(lum,2.2))/(base+25)
        samples.append(np.where(good,delta,np.nan))
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        a=np.nan_to_num(np.nanmedian(samples,axis=0))
    weight=confidence((np.isfinite(samples).sum(axis=0)-1)/2)
    shade=nd.gaussian_filter(a*weight,1.6)
    save_note(version,f'shadows{b}.png',Image.fromarray(np.uint8(np.clip(128+shade*580,0,255))))
    return np.clip(shade,-.14,.33)

# Traces along the registered creases. Each control point sets x,y, half-width and estimated recess.
from landmark import photo_axes
traces=[photo_axes(),[
[(4,0,.92,.4),(7,7,.65,1.3),(7,14,.44,.88),(10,20,.38,0)],
[(9,22,.3,0),(14,21,.64,1.24),(17,20,1.15,2.2),(20,17,.72,1.32),(22,13,.4,.27)],
[(14,-2,2.7,1.5),(17,6,2.5,2.3),(18,12,1.68,3.1),(17,19,.94,1.28),(20,26,.45,0)],
[(15,20,.44,.88),(13,16,.52,.69),(13,10,.25,0)],
[(33,-2,1.75,2.55),(34,4,1.52,3.15),(36,9,1.17,2.5),(36.5,16,.67,1.7),(37,24,.4,1.15),(36,30,.55,0)],
[(43,0,1.15,2.6),(42,5,1.2,2.1),(40,12,.47,1.45),(41,20,.86,1.1),(40,26,.86,1.8),(37,30,.45,.7),(34,31,.25,0)],
[(39,25,.52,.92),(42,22,.5,.98),(44,17,.3,0)],
[(49,-1,1.1,1.1),(50,5,1.35,1.6),(49,10,.58,0)],
[(58,-1,2.3,4.9),(57,3,1.72,4.25),(56,7,1.33,2.33),(55,12,.7,.67),(53.5,19,1.9,2.15),(52,24,2,1.64),(50,29,.55,0)],
[(71,-2,3.8,4.4),(72,3,2.1,3.55),(71,8,.85,1.68),(69,14,.63,1.05),(69.8,20,.62,.86),(67,27,.65,0)],
[(72,32,.68,.33),(72.6,29,1.1,2.05),(73,25,.87,1.9),(75,21,.65,.2)],
[(70,27,.35,0),(73,28,.51,1.6),(76,30,.27,0)],
[(78,17,.45,0),(81,23,.68,1.62),(83,25,1.1,3.6),(85,28,.84,2.52),(86,31,.5,.28)],
[(83,25,.63,1.4),(83,28,.47,.91),(81,30,.36,0)],
[(90,1,2,.7),(88,10,1.3,1.57),(88,17,.74,2.12),(87,21,.63,1.13),(88.5,26,.36,0)],
[(106,-1,3.1,2.16),(108,6,2.3,2.57),(109,12,1.5,1.55),(108,18,.57,1.5),(104,24,.44,0)],
[(113,5,.5,.05),(112,12,.43,1.1),(113,17,.76,.1)]
]]
def gullies(b,x,y,warp):
    field=np.zeros(x.shape)
    for line in traces[b]:
        pts=np.asarray(line)
        length=np.r_[0,np.cumsum(np.linalg.norm(np.diff(pts[:,:2],axis=0),axis=1))]
        path=PchipInterpolator(length,pts)(np.linspace(0,length[-1],int(length[-1]*15)))
        x0,y0=pts[:,:2].min(0)-7
        x1,y1=pts[:,:2].max(0)+7
        area=(x>x0)&(x<x1)&(y>y0)&(y<y1)
        delta=warp[area]
        coords=np.column_stack([x[area]+delta*.44,y[area]+delta*.31])
        d,j=cKDTree(path[:,:2]).query(coords)
        width,depth=path[j,2:].T
        t=d/width
        layer=depth*(.76*np.exp(-t**1.38)+.24*np.exp(-.28*t*t)-.09*np.exp(-((t-1.86)/.67)**2))
        field[area]=np.maximum(field[area],layer)+.16*np.minimum(field[area],layer)
    return field
