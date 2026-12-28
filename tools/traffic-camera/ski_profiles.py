"""Resample mapped ski paths against the local USGS elevation grid."""
import numpy as np
from pyproj import Geod
from scipy.ndimage import map_coordinates

EARTH = Geod(ellps='WGS84')


def sample(points, terrain, transform):
    # Distance along the horizontal alignment. Heights represent the ground,
    # including under lifts. Keep both endpoints and space samples evenly.
    lng,lat = np.array(points).T
    lengths = EARTH.inv(lng[:-1],lat[:-1],lng[1:],lat[1:])[2]
    d = np.r_[0,np.cumsum(lengths)]
    at = np.linspace(0,d[-1],max(3,round(d[-1]/12)+1))
    x,y = np.interp(at,d,lng),np.interp(at,d,lat)
    col,row = (~transform)*(x,y)
    z = map_coordinates(terrain,[row-.5,col-.5],order=1,mode='constant',cval=-1)
    if not (np.all(np.isfinite(z)) and np.min(z)>1800 and np.max(z)<3200):
        raise ValueError('Check track bounds and terrain source')
    samples = [[round(float(a),6),round(float(b),6),int(h)]
               for a,b,h in zip(y,x,np.round(z/3.048)*10)]
    return round(d[-1]/1609.344,4), samples
