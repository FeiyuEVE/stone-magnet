"""Matched axial disc recesses. Coordinates in millimetres, back at z=0."""
import numpy as np
import shapely

CENTRES = [(-32.,12.),(32.,12.)]
RADIUS = 5.25
DEPTH = 3.2
BEVEL = .3
SEGMENTS = 96

def pocket_back(v, outer):
    angles = np.arange(SEGMENTS)*2*np.pi/SEGMENTS
    unit = np.column_stack((np.cos(angles),np.sin(angles)))
    loops = [outer]
    faces = []
    for x,y in CENTRES:
        for radius,z in [(RADIUS+BEVEL,0.),(RADIUS,BEVEL),(RADIUS,DEPTH)]:
            ids = np.arange(SEGMENTS)+len(v)
            v = np.vstack((v,np.column_stack((unit*radius+[x,y],np.full(SEGMENTS,z)))))
            if z == 0:
                loops.append(ids)
            else:
                faces.extend((np.column_stack((prev,ids,np.roll(ids,-1))),
                              np.column_stack((prev,np.roll(ids,-1),np.roll(prev,-1)))))
            prev = ids
        faces.append(np.column_stack((np.full(SEGMENTS-2,ids[0]),ids[2:],ids[1:-1])))
    indices = np.concatenate(loops)
    # Preserve every collinear vertex along the long straight base.
    face = shapely.Polygon(v[outer,:2], [v[loop,:2] for loop in loops[1:]])
    triangles = shapely.constrained_delaunay_triangles(face)
    points = shapely.get_coordinates(triangles).reshape(-1,4,2)[:,:3]
    lookup = {tuple(v[i,:2]):i for i in indices}
    ids = np.array([[lookup[tuple(pt)] for pt in tri] for tri in points])
    a,b,c = points.transpose(1,0,2)
    ccw = (b[:,0]-a[:,0])*(c[:,1]-a[:,1]) > (b[:,1]-a[:,1])*(c[:,0]-a[:,0])
    ids[ccw] = ids[ccw,::-1]
    faces.append(ids)
    return v,np.vstack(faces)
