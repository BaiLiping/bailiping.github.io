"""Rebuild Honda and Integra movable openings after cabin.py, before contact baking."""
import runpy, sys
from pathlib import Path
import numpy as np
from PIL import Image,ImageFont,ImageDraw
lib=runpy.run_path(str(Path(__file__).resolve().parents[1]/'honda-cabin/cabin.py'))
Cabin,Detail,DracoPy,X,Y,Z,unit,sides=[lib[k] for k in ('Cabin','Detail','DracoPy','X','Y','Z','unit','sides')]
A=np.asarray
pi=np.pi

class Openings(Cabin):
    def __init__(self,path):
        Detail.__init__(self,path)
        self.source_views=len(self.doc['bufferViews'])
        self.key=path.stem
        self.fk=path.stem.startswith('honda')
        self.em=path.stem=='civic'
        self.dc=path.stem=='integra'
        self.mats.update(paint=0 if self.fk else (7 if self.em else 5),inner=1 if self.fk else (8 if self.em else 5))
        self.mats.update({m.get('name'):i for i,m in enumerate(self.doc['materials'])})
        for name,i in list(self.mats.items()):
            if name and name.startswith('Mechanical | '):self.mats[name[13:]]=i
        self.parents={child:k for k,(i,_) in self.groups.items() for child in self.nodes[i]['children']}

    def create_material(self,name,colour,metal,rough,texture=None):
        i=Detail.create_material(self,name,colour,metal,rough,texture)
        self.doc['materials'][i]['name']='Openings | '+name
        return i

    def get(self,i):
        n=self.nodes[i]
        p,=self.doc['meshes'][n['mesh']]['primitives']
        origin=self.groups[self.parents[i]][1]+A(n.get('translation',[0,0,0]))
        view=self.doc['bufferViews'][p['extensions']['KHR_draco_mesh_compression']['bufferView']]
        off=view.get('byteOffset',0)
        data=DracoPy.decode(bytes(self.buf[off:off+view['byteLength']]))
        return (data.points+origin)*self.scale,data.faces,data.normals*np.sign(self.scale),data.tex_coord,p['material']
    def move(self,name,mm,parent=None):
        if parent:self.pivot(name,parent)
        i,p=self.groups[name]
        delta=mm/self.scale-p
        self.groups[name]=(i,mm/self.scale)
        for node,df in [(i,delta)]+[(j,-delta) for j in self.nodes[i]['children']]:
            self.nodes[node]['translation']=(A(self.nodes[node].get('translation',[0,0,0]))+df).tolist()

    def renew(self,i,label):
        self.part(self.parents[i],label,self.nodes[i]['name'])

    def panel(self,mat,s,xy,depth,thick,r=4,cycles=2):
        """Trim a softly rounded extrusion to its actual outline in side elevation."""
        q=A(xy,float)
        for _ in range(cycles):
            q=np.stack((.83*q+.17*np.roll(q,1,axis=0),.83*q+.17*np.roll(q,-1,axis=0)),1).reshape(-1,2)
        if (q[:,0]@np.roll(q[:,1],-1)-q[:,1]@np.roll(q[:,0],-1))*s>0:q=q[::-1]
        ctr=(q.min(0)+q.max(0))/2
        rings=[]
        for inset,offset in [(r,thick),(.26*r,thick-.26*r),(0,thick-r),(0,r),(.26*r,.26*r),(r,0)]:
            p=ctr+(q-ctr)*(1-2*inset/np.ptp(q,axis=0))
            z=depth(*p.T) if callable(depth) else np.full(len(q),depth)
            rings.append(np.c_[p,s*(z+offset)])
        self.loft(mat,rings)
        for sign,ring in [(-1,rings[0]),(1,rings[-1])]:
            self.mesh(mat,[ring.mean(0),*ring],[(0,1+j,1+(j+sign)%len(ring)) for j in range(len(ring))],
                      np.tile(-sign*s*Z,(len(ring)+1,1)))

    def fk_cards(self):
        # The former backing was fitted to the whole door envelope including
        # the glass. Anchor the top return to the weatherstrip, independent of
        # the window frame. Use a deeper cutback at the rear wheel arch.
        self.mats.update(soft=104,alcantara=54,garnish=56,scarlet=55)
        for s,base in [(1,187),(-1,207),(1,225),(-1,240)]:
            rear=base>=225
            tag=('rear ' if rear else 'front ')+('left' if s>0 else 'right')
            sign=s*Z
            self.renew(base,'Door inner pressing and weather seal, '+tag)
            if rear:
                edge=[(287,315),(467,314),(741,328),(834,412),(902,547),(961,636),(1091,762),(1207,931),(1212,1019),(956,1002),(600,979),(307,962),(274,846),(265,584)]
                card=[(307,334),(590,333),(710,342),(757,370),(816,449),(943,665),(1121,935),(1131,1009),(979,1002),(627,974),(321,961),(300,903),(293,530)]
            else:
                edge=[(-832,297),(-789,285),(-600,287),(221,309),(199,480),(196,623),(216,839),(247,952),(-247,928),(-783,899),(-856,850),(-873,574),(-863,396)]
                card=[(-810,339),(-766,308),(-345,310),(31,328),(80,374),(152,650),(205,894),(214,957),(-478,919),(-766,903),(-810,873),(-822,649)]
            def offset(x,y):
                return np.interp(y,[300,530,730,878,963,1040],[790,820,822,799,752,723])
            self.panel('inner',s,edge,offset,54,6)
            seal=A(edge,float)
            for _ in range(3):seal=np.stack((.75*seal+.25*np.roll(seal,1,axis=0),.75*seal+.25*np.roll(seal,-1,axis=0)),1).reshape(-1,2)
            seal=np.c_[seal,s*offset(*seal.T)]
            self.hose(np.vstack((seal,seal[0])),5.8,'tube',count=8)
            # A die-cut belt moulding forms the upper lip of each door panel.
            self.renew(base+1+int(rear),'Door panel, pocket and stitched armrest, '+tag)
            self.panel('soft',s,card,751 if not rear else 746,70,10)
            def p(x,y,z):return X*x+Y*y+sign*z
            if rear:
                belt=[(298,816),(443,813),(791,821),(1076,839),(1134,969),(1131,1015),(313,966),(300,934)]
                pad=[(412,791),(497,704),(589,589),(865,569),(955,622),(1062,818),(555,808)]
                handle=(516,865)
                arm=(665,531,470)
                binxy=[(427,557),(466,566),(608,534),(731,522),(668,399),(552,395),(491,429)]
                spk=[(301,546),(383,536),(495,360),(347,360),(311,382)]
                tweeter=(373,868)
            else:
                belt=[(-820,812),(-613,802),(-405,798),(181,837),(216,962),(-614,920),(-809,904)]
                pad=[(-608,774),(-523,697),(-416,592),(135,583),(176,821),(-371,796)]
                handle=(-517,842)
                arm=(-184,552,608)
                binxy=[(-680,566),(-598,581),(-462,558),(-155,533),(-257,390),(-507,384),(-561,400)]
                spk=[(-815,521),(-741,546),(-687,541),(-558,341),(-749,337),(-814,369)]
                tweeter=(-712,966)
            self.panel('soft',s,belt,712,61,11)
            self.panel('alcantara',s,pad,729,36,7)
            self.panel('shadow',s,binxy,729,35,3.8)
            a=A(binxy,float)
            self.hose([p(*pt,728) for pt in (a[-5:])],5,'clip')
            self.panel('loom',s,spk,738,24,5)
            self.panel('tube',s,[(x*.92+np.mean(A(spk)[:,0])*.08,y*.9+np.mean(A(spk)[:,1])*.1) for x,y in spk],733,8,2)
            # Fixed door pull and switch bezel. Rear switches sit in the
            # shorter pod on either side of the rear armrest.
            ax,ay,w=arm
            if rear:self.renew(base+1,'Door switch pod, '+tag)
            self.pad('tube',p(ax,ay-21,726),Y,X,w,119,53,51)
            self.pad('clip',p(ax,ay+5,719),Y,X,w-4,115,22,47)
            self.pad('alcantara',p(ax+w*.211,ay+19,715),Y,X,w*.56,111,20,45)
            self.pad('loom',p(ax+5,ay+29,725),Y,X,157,60,8,25)
            self.pad('shadow',p(ax+5,ay+33,725),Y,X,143,50,5,21)
            for i in range(2 if s>0 and not rear else 1):
                for j in range(2 if s>0 and not rear else 1):
                    sw=p(ax-w*.31+47*i,ay+17,701+37*j)
                    self.pad('shadow',sw,Y,X,43,33,5,4)
                    self.pad('loom',sw-6*X+2*Y,Y,X,20,29,6,3)
                    self.pad('garnish',sw-10*X+5.25*Y,Y,X,2,13,1.3,.5)
            self.renew(base+2+int(rear),'Red piping and seam, '+tag)
            if not rear:
                self.panel('scarlet',s,[(-368,823),(-308,797),(175,836),(185,878),(-329,847)],705,9,2)
            pts=[(422,791),(468,772),(553,768),(801,783),(1046,790)] if rear else [(-588,772),(-493,751),(-264,757),(-36,772),(160,786)]
            self.hose([p(x,y,728.5) for x,y in pts],1.3,'scarlet',count=7)
            self.renew(base+3+int(rear),'Door release, tweeter and trim, '+tag)
            if not rear:
                self.panel('garnish',s,[(-324,836),(-296,810),(172,846),(182,876)],702,10,2)
            hx,hy=handle
            self.panel('tube',s,[(hx-121,hy+54),(hx-83,hy-45),(hx+155,hy-39),(hx+130,hy-15),(hx+26,hy+37)],702,18,5)
            self.pad('shadow',p(hx,hy,701),-sign,X,149,58,8,27)
            self.hose([p(hx+x,hy+y,688) for x,y in [(-86,36),(-48,-14),(9,-28),(63,-18),(72,-1)]],8,'edge')
            self.pad('loom',p(hx+62,hy+10,692),-sign,X,44,21,24,5)
            self.pad('scarlet',p(hx+46,hy+10,679),-sign,X,4,13,3,1)
            tx,ty=tweeter
            if not rear:self.panel('tube',s,[(-809,903),(-658,909),(-680,1031),(-726,1016)],716,53,4)
            self.pin('tube',p(tx,ty,732),p(tx,ty,702),36)
            self.turn('darksteel',p(tx,ty,704),-sign,[(36,-4),(36,1),(32,5),(26,4),(24,1),(21,-1)])
            self.pin('garnish',p(tx,ty,703),p(tx,ty,700),21,32)

    def doors(self):
        for s in (-1,1):
            side='Left' if s>0 else 'Right'
            for rear in ([False,True] if self.fk else [False]):
                node='Pivot_Door_'+('R' if rear else '')+side[0] if self.fk else 'Door'+side
                body='Pivot_Body_Assembly' if self.fk else 'Body'
                a=s*Z
                def p(x,y,z):return X*x+Y*y+a*z
                if self.fk:
                    x,z=((276,872) if rear else (-842,877))
                    self.move(node,p(x,619,z))
                    self.part(node,'Door glass run, '+node)
                    if rear:
                        self.hose([p(*q) for q in [(1083,1244,665),(1099,1232,672),(1146,1150,705),(1189,1070,733),(1194,1051,739),(1176,1044,740)]],11,'tube')
                        self.hose([p(*q) for q in [(1047,1246,655),(1083,1243,656),(1143,1144,696),(1182,1062,725),(1182,1044,725)]],14,'tube')
                    else:
                        self.panel('tube',s,[(253,1311),(341,1311),(347,1340),(247,1341)],lambda x,y:621+(1330-y)*.39,17,5)
                        self.hose([p(*q) for q in [(222,965,784),(258,1165,700),(278,1268,656),(282,1310,638),(279,1323,628),(270,1330,623),(240,1332,621),(183,1333,618),(108,1333,618),(-52,1324,628),(-209,1288,649),(-405,1204,681),(-581,1108,723),(-681,1042,750)]],10,'tube')
                        self.hose([p(*q) for q in [(231,968,777),(257,1164,692),(281,1260,649),(284,1307,628),(281,1320,622),(273,1328,617),(239,1332,613),(187,1332,612),(124,1331,612),(-57,1322,626),(-223,1280,649),(-401,1200,680),(-572,1112,720),(-681,1047,747)]],13,'tube')
                    hinge=[421,751]
                    latch=p(1110,819,813) if rear else p(223,677,819)
                    striker=p(1118,819,780) if rear else p(245,677,784)
                elif self.em:
                    x,z=-849,785
                    self.move(node,p(x,750,z))
                    hinge=[392,674]
                    latch=p(459,689,784)
                    striker=None # integrated with the shell
                else:
                    x,z=-764,795
                    self.move(node,p(x,723,z))
                    hinge=[380,681]
                    latch=p(591,641,798)
                    striker=p(601,641,767)
                self.part(node,'Rotary latch, weather stops and hinges, '+node)
                r=unit(X-.73*Y) if rear else X
                self.pad('darksteel',latch+r*2,r,a,41,61,6,9)
                self.pad('shadow',latch+r*5,r,a,44,19,6,6)
                self.pin('edge',latch-r*(-8)+a*2-Y*6,latch+r*9+a*11+Y*1.5,3.8)
                for h in [-21,21]:
                    self.pin('zinc',latch+r*5+h*Y,latch+r*6.6+h*Y,4,12)
                if self.fk:
                    # Face of the inboard painted return on the hatchback.
                    b=p(1096,866,805) if rear else p(194,666,814)
                    self.pad('tube',b,-a,X,33,23,36,6)
                    self.pad('shadow',b-a*19,-a,X,30,15,4,6)
                    for v in [-31,31]:
                        self.pin('darksteel',b-X*7+Y*v+13*a,b-X*7+Y*v-19*a,5)
                    stop=p(1140,932,764) if rear else p(171,476,814)
                    self.pin('tube',stop-8*a,stop+18*a,12)
                    self.pin('loom',stop-13*a,stop-6*a,9)
                for y in hinge:
                    h=p(x,y,z)
                    self.pad('inner',h+X*30-a*21,Y,X,67,47,19,10)
                    self.pin('darksteel',h-Y*16,h+Y*16,11,16)
                self.part(body,'Door jamb brackets and striker, '+node)
                if striker is not None:
                    self.pad('zinc',striker,a,X,44,64,7,9)
                    for dy in [-23,23]:self.pin('steel',striker+dy*Y+a*3,striker+dy*Y+a*5,5)
                    self.hose([striker+v*Y+k*a for v,k in [(-11,1),(-11,25),(-8,31),(8,31),(11,25),(11,1)]],4.7,'edge')
                for y in hinge:
                    h=p(x,y,z)
                    self.pad('inner',h-X*20-a*45,a,X,57,79,22,12)
                    for d in (-1,1):
                        self.pad('inner',h+Y*d*19-X*6-a*16,Y,X,39,62,7.5,10)
                        self.fastener(h+Y*d*27-X*24-a*34,5,a)
                    self.pin('zinc',h-Y*24,h+Y*24,7,16)
                # Body-side rubber bellows end close to the hinge axis.
                h=p(x,(hinge[0]+hinge[1])/2,z)
                self.hose([h-76*X-66*a,h-43*X-63*a,h-26*X-19*a,h-5*a],13,'tube',wraps=[(.1,.94)])

    def em_aperture(self):
        # Split the red quarter-panel triangles at the old cosmetic seam.
        # Interpolate their normals and depth in barycentric coordinates so
        # the two skins still carry a single continuous reflection when shut.
        from shapely.geometry import Polygon
        from shapely.ops import triangulate
        from scipy.interpolate import LinearNDInterpolator
        c=A([1583,825])
        def loop(offset):
            return c+np.stack(lib['rounded'](184+2*offset,176+2*offset,37+offset,20),axis=1)
        self.remove_components('Body',self.nodes[12]['name'],lambda x,y,z:1490<x<1680 and 730<y<916 and z>820)
        self.move('FuelDoor',A([1488.,825.,829.]),'Body')
        v,f,n,_,_=self.get(9)
        zone=(v[:,2]>800)&(abs(v[:,0]-1583)<131)&(abs(v[:,1]-825)<126)
        height=LinearNDInterpolator(v[zone,:2],v[zone,2])
        edges=zone[f].all(1)
        body=Polygon(loop(0))
        lid=Polygon(loop(-3.7))
        def pieces(poly):
            if poly.is_empty or poly.area<.0002:return
            if poly.geom_type!='Polygon':
                for p in poly.geoms:yield from pieces(p)
            else:
                for t in triangulate(poly):
                    if t.area>.0002 and poly.covers(t.representative_point()):yield A(t.exterior.coords)[:3]
        batches=[[],[]]
        for j in np.nonzero(edges)[0]:
            tri=v[f[j]]
            p=Polygon(tri[:,:2])
            if not p.intersects(body):
                edges[j]=False
                continue
            inv=np.linalg.inv(np.c_[tri[:,:2],np.ones(3)])
            for group,r in zip(batches,[p.difference(body),p.intersection(lid)]):
                for t in pieces(r):
                    b=np.c_[t,np.ones(3)]@inv
                    if np.linalg.det(b)<0:b=b[::-1]
                    group.append((b@tri,b@n[f[j]]))
        self.renew(9,'Rallye Red exterior with a cut filler opening')
        keep,indices=np.unique(f[~edges],return_inverse=True)
        self.mesh('paint',v[keep],indices,n[keep])
        for k,batch in enumerate(batches):
            if k:self.part('FuelDoor','Fuel lid and hem')
            pos,norm=map(np.vstack,zip(*batch))
            self.mesh('paint',pos,np.arange(len(pos)).reshape(-1,3),norm)
            def rim(x,z):
                q=loop(x)
                return np.c_[q,height(q)+z]
            if k:
                self.loft('paint',[rim(-5.6,-6.8),rim(-4.3,-5.7),rim(-3.7,-1),rim(-3.7,0)])
                r=rim(-5.6,-6.8)
                self.mesh('inner',[r.mean(0),*r],[(0,1+(j+1)%len(r),1+j) for j in range(len(r))])
            else:
                self.loft('paint',[rim(0,0),rim(.2,-1),rim(.8,-9),rim(-2,-12),rim(-7,-12.4)])
                self.loft('inner',[rim(-6,-12),rim(-7,-15),rim(-12,-37),rim(-17,-53),rim(-21,-56)])
                r=rim(-21,-56)
                self.mesh('inner',[r.mean(0),*r],[(0,1+j,1+(j+1)%len(r)) for j in range(len(r))])
        self.part('Body','Coupe fuel neck')
        self.hose([[1560,839,736],[1565,835,752],[1572,833,774],[1573,832,788]],19,'darksteel')

    def fuel_label(self,c,u,h,w,d,lines):
        # Small service print faces into the reader's view from the open door.
        im=Image.new('RGB',(512,round(512*d/w)),'#efeee5')
        draw=ImageDraw.Draw(im)
        for j,text in enumerate(lines):
            font=ImageFont.truetype('DejaVuSans-Bold.ttf',min(40,round(475/len(text)*1.5)))
            draw.text((256,(j+.5)*im.height/len(lines)),text,font=font,anchor='mm',fill='#20656b' if j==0 else '#212526')
        self.create_material('Filler information',(.83,.83,.83),.06,.59,im)
        self.mesh('Filler information',[c+x*u*w/2+y*h*d/2 for x,y in [(-1,-1),(1,-1),(1,1),(-1,1)]],[(0,1,2),(0,2,3)],uv=[(0,1),(1,1),(1,0),(0,0)])

    def print_ring(self,c,u,h,r0,r1,top,bottom):
        im=Image.new('RGBA',(512,512),'#3d4040')
        for q,text in [(1,top),(-1,bottom)]:
            spacing=min(2.42/len(text),.145)
            for i,ch in enumerate(text):
                a=(i-.5*(len(text)-1))*spacing
                glyph=Image.new('RGBA',(96,96));draw=ImageDraw.Draw(glyph)
                draw.text((48,48),ch,font=ImageFont.truetype('DejaVuSans-Bold.ttf',int(spacing*239)),anchor='mm',fill='#e8e4d7')
                x,y=256+204*np.sin(a),256-q*204*np.cos(a)
                im.alpha_composite(glyph.rotate(-q*np.degrees(a),resample=Image.Resampling.BICUBIC),(round(x-48),round(y-48)))
        self.create_material('Filler lettering',(.95,.95,.95),.05,.48,im.convert('RGB'))
        a=sides(80)
        xy=np.vstack([np.c_[np.cos(a),np.sin(a)]*r for r in [r1,r0]])
        v=c+xy[:,0,None]*u+xy[:,1,None]*h
        j=np.arange(80)
        k=(j+1)%80
        self.mesh('Filler lettering',v,np.vstack((np.c_[j,k,k+80],np.c_[j,k+80,j+80])),uv=.5+xy*[.5,-.5]/r1)

    def fuel(self):
        if self.em:self.em_aperture()
        body,door=('Pivot_Body_Assembly','Pivot_Fuel_Flap') if self.fk else ('Body','FuelDoor')
        if self.fk:
            origin,t,w=A([1455,925,843]),unit(A([.052,.45,1])),117
        elif self.dc:
            origin,t,w=A([1460,804,843]),unit(A([.018,.1,1])),93
        else:
            origin,t,w=A([1583,825,835]),Z,92
        u=unit(np.cross(Y,t))
        h=np.cross(t,u)
        def p(x,y,z):return origin+u*x+h*y+t*z
        hinge=p(-w-1,0,-12 if self.fk else -7)
        self.move(door,hinge)
        if self.fk:
            self.nodes[self.groups[door][0]]['extras']['openAngleDegrees']=-105
            # The blue FK8 and white 2020 car both have the capless filler
            # and the dust bellows on the underside of the lid.
            self.remove_components(body,'Civic_Fuel_Pocket',lambda x,y,z:1428<x<1439)
            # Round the inner liner toward a deeper, planar sealing surface.
            key=(body,'Civic_Fuel_Pocket','Civic_Fuel_Pocket')
            v,f,n,uv=self.stock[key][0]
            z=(v-origin)@t
            v-=((z+72)*np.clip((-z-24)/14,0,1))[:,None]*t
            del self.stock[key]
            self.mesh('tube',v,f)
            self.part(body,'Civic_Fuel_Capless_Neck')
            c=p(-23,9,-66)
            self.pad('loom',p(-8,7,-66),t,u,185,134,25,29)
            self.pad('tube',p(-21,6,-54),t,u,112,113,16,46)
            self.turn('loom',c,t,[(53,10),(53,18),(50,22),(45,23),(42,21),(40,15),(35,15)],56)
            self.turn('shadow',c,t,[(42,10),(40,25),(36,25),(34,22),(20,22),(19,14),(12,13)],56)
            self.turn('clip',c,t,[(37,23),(36.5,26),(34,29),(30,29),(20,29),(18,26),(18,21)],56)
            self.print_ring(c+t*29.12,u,h,21,34,'UNLEADED FUEL ONLY','CAP LESS')
            self.pin('darksteel',c+t*15,c+t*22,17.92,48)
            self.turn('darksteel',c,t,[(16,21),(15,22),(14.5,22.4),(12,23.3),(8,23.8),(2,24.3),(.2,24.4)],48)
            self.turn('loom',c,t,[(18,20),(18,24),(16,25),(15,21)],42)
            self.pin('shadow',c-h*51+t*11,c-h*51+t*17,9.3)
            self.pin('shadow',p(56,-53,-54),p(56,-53,-52),3.6)
            self.part(door,'Civic_Fuel_Bellows')
            self.pad('tube',p(-13,9,-18),-t,u,147,122,17,14)
            self.pad('loom',p(-14,9,-24),-t,u,142,117,6,14)
            self.turn('tube',p(-23,9,-23),-t,[(42,0),(44,4),(43,7),(39,10),(38,14),(39,18),(43,20),(44,22),(42,23),(38,22),(35,18),(35,9),(31,3)],56)
            self.turn('clip',p(-23,9,-23),-t,[(43.5,20),(44.5,21),(44.5,22),(42,23),(40,23)],56)
            self.fuel_label(p(19,-38,-27.5),-u,h,67,20,['UNLEADED FUEL ONLY','PREMIUM RECOMMENDED','SEE OWNER’S MANUAL'])
        else:
            # On the two older cars the screw cap remains seated. The EM2
            # retaining cord attaches at the top corner beside the hinge.
            c=p(14,-5,-66) if self.dc else p(-8,6,-56)
            self.part(body,'Filler neck seal and screw cap')
            self.turn('tube',c,t,[(47,-19),(47,5),(46,8),(42,10),(38,10),(35,7),(35,0)],54)
            self.turn('darksteel',c,t,[(39,3),(39,12),(37,14),(34,15),(30,15)],54)
            if self.dc:
                self.renew(149,'Recessed filler bowl')
                v,f,n,uv,_=self.get(149)
                self.mesh('loom',v,f,n)
                self.renew(150,'Threaded petrol cap')
            self.turn('tube',c,t,[(33,4),(34,16),(36,18),(37,20),(37,26),(36,28),(34,34),(32,35),(26,35),(25,33),(22,32)],60)
            self.pin('loom',c+t*29,c+t*34,25,44)
            self.print_ring(c+t*35.1,u,h,24.8,32,'TIGHTEN UNTIL CLICK','REMOVE SLOWLY')
            for a in sides(32):
                b=c+36.2*(u*np.cos(a)+h*np.sin(a))
                self.pin('loom',b+t*19,b+t*27,1.3,7)
            if self.dc:self.renew(151,'Cap handle')
            self.pad('tube',c+t*38,t,u,50,16,13,6)
            if self.dc:self.renew(152,'Cap thumb grip')
            self.pad('clip',c+t*45,t,u,45,13,4,5)
            for j in range(-2,3):
                self.pad('loom',c+t*47+u*j*6,t,u,1.4,8,1,.6)
            if self.em:
                self.hose([c-u*34+t*17,p(-54,31,-31),p(-50,58,-26),p(-24,65,-21),p(-49,65,-16),p(-73,56,-17),p(-81,36,-13)],2.2,'loom')
            self.part(door,'Fuel lid return, retainer and bumpers')
            ring=np.stack(lib['rounded'](142,112,26,12),1)
            self.hose([p(x,y,-8.6) for x,y in np.vstack((ring,ring[0]))],3.7,'inner')
            if self.em:
                for x in [-23,21]:
                    self.pad('tube',p(x,49,-13),t,u,9,23,11,3)
                    self.pad('clip',p(x,40,-18),t,u,13,7,10,3)
            self.fuel_label(p(6,-35,-11.5),-u,h,72,17,['UNLEADED FUEL ONLY','PREMIUM RECOMMENDED' if self.dc else 'SEE OWNER’S MANUAL'])
            for y in [-39,39]:
                self.pin('tube',p(66,y,-6),p(66,y,-13),5)
        self.part(body,'Filler door hinge and latch pin')
        self.pad('inner',p(-w+13,0,-31),t,u,26,101,21,11)
        for y in [-42,42]:self.fastener(p(-w+13,y,-20),4.6,t)
        self.pad('inner',hinge+u*5-t*6,t,u,16,53,23,6)
        self.pin('steel',hinge-h*25,hinge+h*25,4.6)
        self.pin('tube',p(w-22,0,-52),p(w-22,0,-28),10)
        self.pin('clip',p(w-22,0,-28),p(w-22,0,-18),7.8)
        self.part(door,'Door hinge leaf and catch')
        self.pad('tube',p(w-22,0,-12),t,u,18,28,12,4)
        self.pad('darksteel',p(w-22,0,-18),t,u,15,7,8,3)
        if self.dc:self.renew(153,'Fuel door hinge strap')
        self.pad('inner',hinge+u*21-t*2,t,u,46,48,7,5)
        self.pin('inner',hinge-h*17,hinge+h*17,6.8)
        for y in [-18,18]:
            self.pad('inner',hinge+u*23+h*y-t*5,t,u,45,7,5,3)

    def em_cards(self):
        self.mats.update(soft=5,insert=34,satin=1)
        for s,b in [(1,120),(-1,139)]:
            side='driver' if s>0 else 'passenger'
            a=s*Z
            def p(x,y,z):return X*x+Y*y+a*z
            self.renew(b+1,'Moulded door panel, '+side)
            card=[(-796,247),(-735,236),(259,240),(311,249),(357,315),(415,787),(427,909),(-218,881),(-795,853),(-828,734)]
            self.panel('soft',s,card,714,56,17)
            belt=[(-824,712),(-364,727),(28,722),(394,718),(422,910),(-123,885),(-794,854)]
            self.panel('soft',s,belt,681,70,12)
            self.panel('satin',s,[(-849,845),(-732,846),(-739,928),(-782,909)],710,62,7)
            self.hose([p(x,y,680) for x,y in [(-819,733),(-454,738),(-64,749),(19,792),(101,889)]],2.2,'tube')
            self.renew(b,'Woven cloth insert and arm pad, '+side)
            fabric=[(-748,504),(-692,603),(-575,671),(-451,700),(-122,712),(356,708),(393,681),(374,483),(-658,465)]
            self.panel('insert',s,fabric,687,43,9)
            self.panel('soft',s,[(-222,441),(-55,403),(328,375),(357,417),(382,497),(357,536),(-42,546),(-228,516)],669,62,16)
            self.pad('satin',p(94,525,658),Y,X,517,118,52,48)
            # The diagonal pull blends into the switch platform at the front.
            self.panel('satin',s,[(-563,533),(-436,491),(-90,478),(-80,519),(-463,598),(-541,587)],618,92,12)
            self.renew(b+3,'Door pockets and power controls, '+side)
            self.panel('shadow',s,[(-698,486),(-371,478),(-248,445),(-310,369),(-523,351),(-640,397)],687,43,9)
            self.hose([p(*pt) for pt in [(-699,473,684),(-657,423,660),(-596,392,635),(-411,380,633),(-301,400,641),(-269,441,671)]],9,'soft')
            self.panel('soft',s,[(-691,415),(-550,374),(-292,393),(-305,310),(-584,297),(-678,335)],646,77,8)
            self.panel('satin',s,[(-795,425),(-725,447),(-638,310),(-687,276),(-767,274)],685,44,8)
            self.panel('loom',s,[(-785,403),(-738,427),(-667,310),(-737,294),(-773,307)],681,13,4)
            self.pad('satin',p(-464,576,664),Y,X,183,94,32,39)
            for x in ([-516,-473,-425] if s>0 else [-468]):
                sw=p(x,593,653)
                self.pad('shadow',sw,Y,X,39,29,6,6)
                self.pad('clip',sw-X*2+Y*2,Y,X,28,21,6,5)
                self.pad('edge',sw-X*10+Y*5,Y,X,3,11,1,.4)
            self.pad('shadow',p(-517,800,680),-a,X,145,73,13,23)
            self.pad('loom',p(-517,800,672),-a,X,136,68,9,21)
            self.pad('shadow',p(-517,800,666),-a,X,111,50,12,16)
            self.pad('clip',p(-76,820,679),-a,X,40,67,13,8)
            self.pad('shadow',p(-76,820,672),-a,X,32,60,8,7)
            self.pad('tube',p(-76,832,668),-a,X,29,30,9,6)
            self.pad('oxide',p(-76,806,667),-a,X,14,9,4,1)
            self.renew(b+2,'Interior release lever, '+side)
            self.pad('darksteel',p(-509,788,652),-a,X,83,22,18,8)
            self.pad('steel',p(-509,791,647),-a,X,80,13,12,5)
            self.pad('darksteel',p(-474,801,652),-a,X,14,29,19,6)
            self.renew(b+4,'Mirror tweeter and door weatherstrips, '+side)
            self.pin('tube',p(-778,875,731),p(-778,875,704),24,30)
            self.turn('darksteel',p(-778,875,704),-a,[(24,-2),(24,1),(21,4),(18,4),(14,0)])
            self.part('DoorLeft' if s>0 else 'DoorRight','Door edge seal, '+side)
            self.hose([p(*pt) for pt in [(-797,861,735),(-839,694,745),(-824,388,741),(-785,230,723),(-584,209,713),(258,212,713),(361,241,725),(400,402,735),(427,696,742),(438,880,730),(446,918,739)]],6.3,'tube')
            for x,y,z in [(425,584,752),(440,812,762)]:
                self.pin('tube',p(x,y,z-15),p(x,y,z+11),13)
                self.pin('loom',p(x,y,z-20),p(x,y,z-13),8)

    def trunk(self):
        # The former arms rotated about the trunk skin and detached at the
        # parcel shelf. Both hinge arcs now start at the actual pivot.
        self.move('Trunk',A([1669.,959.,0]))
        self.renew(104,'Trunk hinge arms and lid stiffeners')
        for s in (-1,1):
            a=s*Z
            def p(x,y,z):return X*x+Y*y+a*z
            self.hose([p(*q) for q in [(1669,959,517),(1685,908,517),(1733,872,518),(1798,886,518),(1841,962,519),(1862,993,520),(1946,1007,519)]],15.7,'inner')
            self.pad('inner',p(1922,999,519),Y,X,169,46,16,14)
            for x in [1884,1960]:self.fastener(p(x,991,519),5,-Y)
            self.pad('inner',p(1885,1012,44),Y,X,165,28,21,11)
            self.pad('shadow',p(1800,1016,227),-Y,Z,72,21,13,9)
            self.pin('tube',p(2190,884,482),p(2212,884,482),13)
            for x in [1991,2110]:
                self.pin('tube',p(x,1016,446),p(x,1000,446),11)
            self.hose([p(*q) for q in [(1857,991,535),(1982,1004,538),(2119,1006,504),(2180,993,460),(2207,957,409),(2209,887,388)]],5,'tube',wraps=[(.63,.91)])
        self.pad('shadow',A([1801,1018,0]),-Y,Z,114,22,13,10)
        self.pad('darksteel',A([2176,723,0]),-X,Z,118,63,33,9)
        self.pad('zinc',A([2155,722,0]),-X,Z,49,61,17,6)
        self.pad('shadow',A([2145,706,0]),-X,Z,20,38,10,5)
        for s in (-1,1):self.fastener(A([2157,725,s*43]),5,-X)
        self.part('Body','Rear shelf hinge mounts and body seal')
        for s in (-1,1):
            a=s*Z
            self.pad('inner',A([1660,950,517*s]),a,X,92,81,61,20)
            self.pin('zinc',A([1669,959,477*s]),A([1669,959,559*s]),10,12)
            self.hose([[1705,971,s*553],[1813,967,s*547],[1985,963,s*541],[2123,907,s*530],[2175,778,s*491],[2201,665,s*430],[2216,639,s*346],[2221,637,0]],10,'tube')
            rim=A([[1690,971,553],[1813,967,547],[1985,963,541],[2123,907,530],[2175,778,491],[2201,665,430],[2216,639,346],[2221,637,0]])*[1,1,s]
            outer=A([[1662,1026,680],[1806,1024,664],[1984,1024,638],[2111,1022,614],[2160,904,602],[2204,687,485],[2205,626,371],[2204,622,0]])*[1,1,s]
            lip=rim-Y*10
            inner=rim-A([[0,44,0],[0,71,0],[0,120,0],[0,102,0],[27,42,0],[16,23,0],[11,21,0],[14,20,0]])
            self.patch('inner',np.stack([outer,outer*.84+lip*.16-Y*35,lip-.5*Y,lip+5*Y]),Y)
            self.patch('loom',np.stack([rim-Y*3,inner,inner-X*50+a*56-Y*73]),-a)
        self.pad('loom',A([1668,971,0]),Y,Z,1107,122,29,25)
        self.pad('inner',A([1684,997,0]),Y,Z,1090,94,34,19)
        self.pad('tube',A([1688,1016,0]),Y,Z,1105,52,10,17)
        self.hose([[1705,971,-553],[1690,980,-411],[1664,985,0],[1690,980,411],[1705,971,553]],10,'tube')
        self.pad('loom',A([2160,613,0]),Y,X,124,821,39,23)
        self.pad('shadow',A([2152,633,0]),Y,X,83,157,7,15)
        self.hose([[2140,632,-20],[2140,658,-20],[2140,661,0],[2140,658,20],[2140,632,20]],4.7,'edge')
        for s in [-1,1]:
            for z in range(92,401,13):
                self.pad('tube',A([2159,633,z*s]),Y,X,78,4,3,1)

    def hood(self):
        # The stay is rigid. Store the elevated direction in its own local
        # coordinates and let the viewer swing it up once the bonnet clears.
        if self.em:
            pivot=A([-875.,868.,0])
            socket=A([-1715.,658.,445.])
            foot=A([-1766.,622.,451.])
            angle=-55*pi/180
        else:
            pivot=A([-865.,855.,0])
            socket=A([-1788.,740.,495.])
            foot=A([-1852.,669.,502.])
            angle=-1.
            self.move('Hood',pivot)
        c,s=np.cos(angle),np.sin(angle)
        d=A([[c,-s,0],[s,c,0],[0,0,1]])@(socket-pivot)+pivot-foot
        length=np.linalg.norm(d)
        self.move('BonnetStay',foot,'Body')
        self.nodes[self.groups['BonnetStay'][0]]['extras']=dict(raisedDirection=unit(d).tolist(),raisedAngle=-angle)
        self.part('BonnetStay','Hood stay rod and hook')
        end=foot-length*Z
        self.pin('darksteel',foot,end+Z*19,4.7,14)
        self.hose([end+Z*27,end+Z*18,end-X*8+Z*9,end],4.7,'darksteel')
        self.turn('loom',end,Z,[(4.6,42),(6,44),(6,121),(4.5,124)],14)
        self.part('Body','Hood stay bearing and clip')
        self.pad('darksteel',foot-Y*14,Y,Z,43,41,20,9)
        self.pin('tube',foot-X*13,foot+X*13,9)
        self.pad('tube',end+Z*75-Y*6,Y,Z,22,18,16,5)
        self.part('Hood','Stay socket and hinge links')
        self.pad('inner',socket+Y*7,-Y,X,55,36,19,11)
        self.pad('shadow',socket-Y*2,-Y,X,23,14,4,6)
        for side in (-1,1):
            p=pivot+Z*(533*side)
            self.part('Hood','Hinge leaf '+str(side))
            self.hose([p,p-X*54-Y*9,p-X*120-Y*22,p-X*180-Y*30],10,'inner')
            self.pad('inner',p-X*152-Y*29,Y,X,121,39,14,11)
            for x in [125,187]:self.fastener(p-X*x-Y*36,5,-Y)
            self.part('Body','Bonnet pivot bracket '+str(side))
            self.pad('inner',p-Y*38,Z,X,55,85,18,22)
            self.pin('steel',p-Z*22,p+Z*22,9)

    def hatch(self):
        # The bumper and reveal were open shells with a view onto the
        # exhaust. Bridge their actual section edges in the assembled car.
        body='Pivot_Body_Assembly' if self.fk else 'Body'
        lid='Pivot_Hatch' if self.fk else 'Liftback'
        self.part(body,'Civic_Hatch_Sill_Return' if self.fk else 'Liftback sill, latch and seal')
        if self.fk:
            rim=A([[2079,656,0],[2078,656,180],[2072,657,334],[2053,671,440],[2024,721,511],[1956,778,560],[1929,798,575],[1882,930,632],[1911,1025,651]])
            skirt=A([[2140,610,0],[2135,611,180],[2123,609,334],[2107,616,440],[2094,646,504],[2086,712,552],[2059,735,610],[1990,894,666],[1940,1015,680]])
            # Keep the new lip behind the tailgate's hem in the closed pose.
            for s in (-1,1):
                q=A([1,1,s])
                self.patch('paint',np.stack([rim+Y*4,rim+X*6-Y*9,rim*.68+skirt*.32-Y*15,skirt-X*15-Y*10,skirt+X*3])*q,X)
                self.patch('inner',np.stack([rim-7*X,rim-19*X-15*Y,skirt-35*X-34*Y,skirt-3*X])*q,X)
                self.hose([A(pt)*q for pt in [(1965,774,590),(1950,795,599),(1917,865,620),(1909,935,636),(1905,981,641)]],11,'tube')
                for x,y,z in [(1944,808,600),(1909,935,636)]:
                    self.pin('loom',A([x,y,z*s]),A([x+11,y,z*s]),8)
            c=A([1996,680,0])
        else:
            c=A([2026,733,0])
            self.pad('tube',c-Y*29,Y,Z,921,101,49,41)
            self.pad('loom',c-Y*6,Y,Z,895,83,14,31)
            for s in [-1,1]:
                rim=A([[2034,736,0],[2041,749,159],[2039,799,227],[2037,831,413],[1987,855,504],[1920,865,559],[1711,914,583],[1540,965,584],[1248,1051,591],[954,1142,562],[811,1226,541]])*[1,1,s]
                self.hose(rim,11,'tube')
                self.patch('loom',np.stack([rim,rim-X*20-Y*31,rim-X*31-Y*72+Z*11*s]),X)
                self.pad('tube',A([2008,736,348*s]),-X,Z,242,178,68,31)
                self.pad('loom',A([1942,691,0]),-X,Z,958,155,42,19)
                self.pin('tube',A([1799,885,600*s]),A([1799,920,600*s]),16)
        self.pad('shadow',c,Y,Z,139,74,16,19)
        self.pad('steel',c+Y*8,Y,Z,61,36,7,9)
        self.hose([c+Y*b+Z*a for a,b in [(-14,8),(-14,32),(0,34),(14,32),(14,8)]],4.6,'edge')
        for s in [-1,1]:
            self.part(body,'Civic_Hatch_Sill_Return' if self.fk else 'Liftback sill, latch and seal')
            for z in range(84,394,13):self.pad('tube',c+Z*s*z+Y*.7-X*9,Y,X,55,5,3.8,1.3)
            p=(A([1170.,1322.,403*s]) if self.fk else A([774.,1301.,382*s]))
            self.part(body,('Civic_Hatch_Hinge_' if self.fk else 'Liftback hinge ')+('L' if s>0 else 'R'))
            self.pad('inner',p-X*13-Y*41,Y,Z,63,61,31,9)
            self.pad('inner',p-X*7-Y*17,Z,X,31,58,33,10)
            self.pin('steel',p-Z*36,p+Z*36,9,16)
            self.part(lid,('Civic_Hatch_Clevis_' if self.fk else 'Hatch hinge arm ')+('L' if s>0 else 'R'))
            self.pad('inner',p+X*33-Y*11,Y,X,86,53,14,14)
            for q in (-1,1):self.pin('inner',p+q*Z*18,p+q*Z*33,14)
            self.fastener(p+X*52-Y*18,5,-Y)
        self.part(lid,'Civic_Hatch_Liner' if self.fk else 'Hatch trim, latch and motor cover')
        if self.fk:
            q=A([2033,815,0])
            self.pad('tube',q,-X,Z,935,270,66,61)
            self.pad('loom',q-X*33,-X,Z,875,227,29,53)
            self.pad('tube',q-X*41,-X,Z,415,121,25,53)
            self.pad('tube',A([1260,1282,0]),-Y,Z,978,132,35,42)
            for s in [-1,1]:
                self.pad('tube',A([2034,714,s*303]),-X,Z,143,54,76,15)
                self.pad('shadow',A([1991,714,s*303]),-X,Z,123,33,14,13)
                self.pin('tube',A([2062,778,s*533]),A([2014,778,s*533]),14)
            lock=A([2065,666,0])
        else:
            q=A([1920,878,0])
            self.pad('tube',q,-Y,Z,1070,226,43,59)
            self.pad('loom',q-Y*21,-Y,Z,951,172,26,38)
            self.pad('tube',A([1517,1040,-205]),-Y,Z,111,100,34,32)
            lock=A([2025,790,0])
        self.pad('tube',lock,-Y,Z,111,88,55,22)
        self.pad('zinc',lock-Y*31,-Y,Z,57,51,13,9)
        self.pad('shadow',lock-Y*37,-Y,Z,23,36,9,5)
        for s in [-1,1]:self.fastener(lock+Z*37*s-Y*28,5,-Y)
        if not self.dc:return
        # Two separate telescoping members carry their own sockets and
        # rotate around the body-side and glass-side studs, respectively.
        for s,tag in [(1,'L'),(-1,'R')]:
            foot=A([1552.,977.,594*s])
            head=A([1060.,1162.,579*s])
            v=unit(head-foot)
            for part,parent,c,d in [('Tube',body,foot,v),('Rod',lid,head,-v)]:
                name='Lift'+part+tag
                self.move(name,c,parent)
                self.nodes[self.groups[name][0]]['extras']=dict(restDirection=d.tolist())
                self.part(name,'Lift support '+part+' '+tag)
                self.pin('tube',c-Z*13,c+Z*13,14)
                self.pin('zinc',c-Z*16,c+Z*16,6.5)
                if part=='Tube':
                    self.pin('tube',c,c+d*414,11)
                    self.turn('loom',c,d,[(11,29),(12,30),(12,44),(11,45)],20)
                    self.pin('darksteel',c+d*410,c+d*423,12)
                    self.pin('loom',c+d*421,c+d*427,8)
                else:
                    self.pin('tube',c,c+d*41,10)
                    self.pin('edge',c+d*39,c+d*418,5.1)
                self.part(parent,'Lift support anchor '+part+' '+tag)
                self.pad('darksteel',c+s*Z*23,Z,X,47,38,26,12)
                self.pin('zinc',c,c+Z*s*41,7.4)

    def integra_edges(self):
        for s,ledge,corner,side in [(1,155,327,'Left'),(-1,176,321,'Right')]:
            a=s*Z
            # The original thin ledge ended abruptly above the latch. Fold
            # the trim over the painted steel and finish its cut end.
            self.renew(ledge,'Padded upper rail, '+side)
            self.mats['dash']=16
            axis=unit(A([1,.041,0]))
            self.pad('dash',A([-77,837,757*s]),axis,a,115,66,1259,18)
            self.pad('tube',A([-76,868,792*s]),axis,a,44,21,1262,9)
            self.part('Door'+side,'Door reveal, weather seal and buffers, '+side)
            self.pad('inner',A([-145,233,742*s]),Y,X,1245,49,49,33)
            self.pad('inner',A([539,857,790*s]),X,a,74,63,46,16)
            self.pad('tube',A([535,871,735*s]),X,a,72,48,38,12)
            self.hose([A(pt)*[1,1,s] for pt in [
                (-744,816,749),(-777,672,768),(-803,417,736),(-786,276,724),(-760,250,722),(-722,241,725),(-655,240,727),
                (-399,240,727),(40,240,727),(328,240,727),(399,241,727),(467,246,728),(502,271,731),(551,420,741),
                (575,585,762),(573,734,763),(550,846,746)]],7.2,'tube')
            for x,y,z in [(564,521,755),(565,768,757)]:
                self.pin('tube',A([x,y,s*z])-12*a,A([x,y,s*z])+17*a,13)
                self.pin('loom',A([x,y,s*z])-16*a,A([x,y,s*z])-10*a,8)
            # Pull the rear corners of the ledge back inside the measured
            # plan curve of the lamp. The old corner pierced the lens.
            self.renew(corner,'Tail lamp sealing ledge, '+side)
            v,f,n,uv,_=self.get(corner)
            limit=np.interp(abs(v[:,2]),[420,502,577,611,670,704,724],[2050,2050,2031,2012,1974,1944,1924])
            v[:,0]-=np.clip((v[:,0]-1760)/290,0,1)*(2050-limit)
            self.mesh('tube',v,f,n)
            self.part('Body','Quarter-panel jamb return, '+side)
            self.pad('inner',A([1930,859,615*s]),X,a,90,77,104,27)
            self.pad('loom',A([1813,780,548*s]),Z,X,409,157,60,30)
            self.patch('inner',A([[[1970,906,656],[1973,879,595],[1982,848,540],[2020,837,474]],
                                   [[1980,865,654],[1986,853,595],[1993,839,540],[2022,823,474]],
                                   [[1980,823,654],[1993,822,595],[2010,819,540],[2026,818,474]]])*[1,1,s],X)

def build(src,dest):
    d=Openings(src)
    if d.fk:d.fk_cards()
    d.doors()
    if d.dc:d.integra_edges()
    if not d.em:d.hatch()
    if not d.fk:d.hood()
    if d.em:
        d.em_cards()
        d.trunk()
    d.fuel()
    d.write(dest)
    print(dest,flush=True)

if __name__=='__main__':
    source,destination=map(Path,sys.argv[1:3])
    if source.resolve()==destination.resolve():raise ValueError('Choose a separate output directory')
    for stem in ('civic','integra','honda_civic_type_r'):
        path=source/(stem+'.glb')
        if path.is_file():build(path,destination/path.name)
