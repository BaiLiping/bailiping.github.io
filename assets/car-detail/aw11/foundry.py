"""Smooth sand casting unions at a set of full-size millimetre datums.

The signed-distance field is used only for the blended body. Machined lands,
joints, plugs and fasteners are separate, exactly turned surfaces.
"""
from shapes import *
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes


class Foundry:
    def __init__(self, lo, hi, step=1.5):
        self.lo = np.array(lo,dtype=float)
        self.step = step
        grid = [np.arange(a,b,step,dtype='f') for a,b in zip(lo,hi)]
        self.pos = np.meshgrid(*grid,indexing='ij',sparse=True)
        self.distance = np.full(tuple(map(len,grid)),1.e3,dtype='f')

    def solid(self, dist, blend=0, remove=False):
        a,b = self.distance,dist
        if blend:
            h = np.clip(1.-np.abs(a-b)/blend,0.,1.)
            a[:] = np.minimum(a,b)-.25*blend*h*h
        else:
            np.minimum(a,b,out=a)

    def cut(self, dist):
        np.maximum(self.distance, -dist, out=self.distance)

    def box(self, center, size, r=0, blend=0, cut=False):
        y = [np.abs(a-b)-s*.5+r for a,b,s in zip(self.pos,center,size)]
        dist = np.sqrt(sum(np.maximum(d,0)**2 for d in y)) + np.minimum(np.maximum(np.maximum(y[0],y[1]),y[2]),0)-r
        if cut: self.cut(dist)
        else: self.solid(dist,blend)

    def line(self, a, b, r, r1=None, blend=0, rounded=False, cut=False):
        axis = np.subtract(b,a)
        length = np.linalg.norm(axis)
        d = unit(axis)
        delta = [p-c for p,c in zip(self.pos,a)]
        t = sum(v*q for v,q in zip(delta,d))
        s = np.clip(t,0.,length) if rounded else t
        sq = sum(v*v for v in delta)-s*(2.*t-s)
        radius = r if r1 is None else r + (r1-r)*np.clip(t/length,0.,1.)
        dist = np.sqrt(np.maximum(sq,0))-radius
        if not rounded:
            dist = np.maximum(dist,np.maximum(-t,t-length))
        if cut:self.cut(dist)
        else:self.solid(dist,blend)

    def cast(self, samples=9500, soften=1.3):
        data = gaussian_filter(self.distance,soften/self.step,mode='nearest') if soften else self.distance
        p,f,_,_ = marching_cubes(data,0.,spacing=(self.step,)*3,allow_degenerate=False,gradient_direction='ascent')
        obj = trimesh.Trimesh(p+self.lo, f, process=False)
        if obj.volume<0: obj.invert()
        if len(f)>samples:
            obj=obj.simplify_quadric_decimation(face_count=samples,aggression=6)
        assert obj.is_watertight and obj.is_winding_consistent, obj.bounds
        return obj
