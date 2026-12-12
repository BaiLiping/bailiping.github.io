"""Small, redrawn service labels. No photographs are projected onto the model."""
from PIL import Image, ImageDraw, ImageFont
from functools import lru_cache

from shapes import *


@lru_cache(maxsize=64)
def typeface(px, condensed=True):
    family = 'DejaVuSans' + ('Condensed' if condensed else '')
    return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/'+family+'-Bold.ttf', int(px))


def place(g, name, art, center, right, up, width, height, pivot=ENGINE, metal=.05, rough=.42):
    """Apply a graphic at the four actual mounting points."""
    a,b = unit(right)*width*.5, unit(up)*height*.5
    center = np.asarray(center)
    v = [center-a+b,center-a-b,center+a-b,center+a+b]
    mesh = trimesh.Trimesh(v, [[0,1,2],[0,2,3]],process=False)
    g.print_surface('MR2_'+name,art,mesh,[(0,0),(0,1),(1,1),(1,0)],pivot,metal,rough)


def notice(g):
    bg,blue = '#e6e2cd','#164878'
    art = Image.new('RGB',(480,272),bg)
    d = ImageDraw.Draw(art)
    d.rectangle((7,7,473,265),outline=blue,width=5)
    d.rectangle((9,9,471,71),fill=blue)
    d.text((240,40),'N O T I C E',fill=bg,font=typeface(48),anchor='mm')
    for txt,y,f in [('PLATINUM TIPPED SPARK PLUG',99,25),('BOUGIE AVEC EXTRÉMITÉ EN PLATINE',139,21),
                    ('TOYOTA MOTOR CORPORATION',231,16)]:
        d.text((240,y),txt,fill=blue,font=typeface(f),anchor='mm')
    fine_print(d,blue,28,173,424,2,14)
    place(g,'Eng_ValveCover_SparkNotice',art,(-1130.2,-242,715),-Y,Z,49,27.8)
    art = Image.new('RGB',(512,248),'#c3c0af')
    d = ImageDraw.Draw(art)
    d.rounded_rectangle((7,7,505,241),radius=11,outline='#232628',width=6)
    d.text((256,37),'CONNECTING ROD NUTS',fill='black',font=typeface(29),anchor='mm')
    fine_print(d,'#333336',21,67,469,6,22)
    d.text((256,214),'VOIR LE MANUEL POUR PLUS DE DÉTAILS',fill='black',font=typeface(17),anchor='mm')
    place(g,'Eng_ValveCover_RodNotice',art,(-1130.2,-91,715),-Y,Z,52,25)


def fine_print(draw, ink, x, y, width, lines, step):
    # The smallest copy isn't legible in the original. Mark only its line lengths.
    rng = np.random.default_rng(42)
    for row in range(lines):
        start = x
        while start < x+width-10:
            end = min(start+rng.integers(10,48),x+width)
            for column in range(start,end,4):
                if rng.random()>.12:
                    draw.rectangle((column,y+int(rng.integers(0,3)),column+2,y+step*.59),fill=ink)
            start = end+int(rng.integers(5,15))
        y += step


def jacket(g, name, path, r, index, n=20, samples=9):
    """Print around the actual extruded lead, including the cylinder number."""
    p,t,u = sample_path(path,samples)
    # Keep the seam underneath. This framing is stable for the largely horizontal
    # installed runs, even as the lead turns down under the distributor hood.
    near = unit(np.array([-.34,0,1.]))
    s = np.cross(t,near)
    s = trimesh.unitize(s)
    top = np.cross(s,t)
    a = np.linspace(-np.pi,np.pi,n+1)
    radial = np.cos(a)[None,:,None]*top[:,None] + np.sin(a)[None,:,None]*s[:,None]
    pts = p[:,None] + radial*r
    k = np.arange(len(p)*(n+1)).reshape(-1,n+1)[:-1,:-1].ravel()
    f = np.vstack((np.c_[k,k+1,k+n+2],np.c_[k,k+n+2,k+n+1]))
    obj = trimesh.Trimesh(pts.reshape(-1,3), f, process=False)
    if np.mean(np.sum(obj.vertex_normals*radial.reshape(-1,3),axis=1))<0:
        obj.invert()
    # Avoid a visible lighting seam along the underside.
    obj.vertex_normals = radial.reshape(-1,3)
    pitch = 92.
    uv = np.stack(np.meshgrid(u/pitch,a/math.tau+.5,indexing='ij'),axis=2).reshape(-1,2)
    art = Image.new('RGB',(1536,448),'#f03527')
    d = ImageDraw.Draw(art)
    ink = '#f6cfc0'
    d.text((56,225),str(index),font=typeface(49),anchor='mm',fill=ink)
    d.line([(112+i*12,224+(-1)**i*(0 if i in (0,10) else 7)) for i in range(11)],fill=ink,width=4)
    d.text((733,225),'R - 1 6   X - S       S  U  M  I  T  O  M  O     1 9 8 7',font=typeface(31),anchor='mm',fill=ink)
    d.text((1260,225),str(index),font=typeface(46),anchor='mm',fill=ink)
    g.print_surface('MR2_Eng_Ignition_'+name,art,obj,uv,roughness=.38)


def oil(g, center):
    # A shallow black-on-charcoal emblem printed in the textured insert.
    from shapely.geometry import Polygon
    ink = g.material('Oil_mark','#121014',.04,.4)
    key = 'MR2_Eng_ValveCover_OilCap'
    shape = [(-12,1),(-7,1),(-7,0),(-2,0),(-2,1.5),(-4,1.5),(-4,2.4),(2,2.4),
             (2,1.5),(0,1.5),(0,0),(3,-1),(5,-1),(11,1),(13,-1),(12,-1.7),(10.7,-.3),
             (3,-5),(-6,-5),(-8,-2.8),(-12,-1.2)]
    emblem = Polygon(shape,holes=[[(-10.8,.1),(-10.8,-.6),(-8,-1.9),(-8,-.25)]])
    marks = [extrude(emblem,.42),text3d('O I L',(0,7.5,0),X,Y,14.4,4.6,.37,italic=.1)]
    marks.append(extrude(Polygon([(12,-2.5),(13.1,-4.4),(12.8,-5.15),(11.3,-5.2),(11,-4.5)]),.37))
    for m in marks:
        g.part(key,ink,framed(m,center,-Y,X))
