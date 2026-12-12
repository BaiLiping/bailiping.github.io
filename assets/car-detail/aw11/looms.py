"""Reconstructed AW11 engine loom.

Photo 194 and the second 1988, overhead 120, show the tape-wrapped timing
end, the sleeved branch past the fuel-pressure regulator, the throttle plug
and hose clips. The occupied sockets, wire colours and bundles below the rail
are illustrative where hidden. No wiring diagram or service instructions.
"""
from loom_parts import *
from camshafts import CYL
import markings


def injector_branch(g):
    key=H+'FuelInjection'
    feeder=[(-1357,-299,606),(-1325,-299,606),(-1291,-283,628),(-1259,-284,649),
            (-1234,-283,678),(-1212,-275,690),(-1192,-258,681),(-1178,-241,682),
            (-1173,-206,686),(-1171,-171,685),(-1173,-145,691),(-1172,-121,693)]
    conduit(g,key,feeder,7.35,tape=13.,n=15)
    p=np.array(feeder[0])
    g.part(key,'rubber',lathe(p,X,[(19,-5),(19,2),(21,4),(22,7),(20,9),(16,11),(13,15),
                         (12,23),(11.3,25),(8.2,25)],24))
    # The final branch goes under the charge elbow, close to the head casting.
    conduit(g,key,[(-1172,-127,693),(-1167,-117,681),(-1152,-113,677),
                  (-1139,-103,674),(-1138,-84,672),(-1138,-58,675),
                  (-1140,-40,682),(-1145,-27,693)],3.91,tape=12,n=11)
    tail=[(-1192,-258,681),(-1186,-264,683),(-1170,-276,689),(-1167,-295,688)]
    conduit(g,key,tail,5.1,tape=9.)
    stops=[(-1167,-295,688),(-1173,-206,686),(-1172,-121,693),(-1145,-27,693)]
    for i,y in enumerate(CYL):
        end=plug(g,key,(-1147,y,666),Z,-X,16.3,13.8,14.,'terminal','plugSky')
        q=np.array(stops[i])
        start=end+Z*(7.8 if i<2 else 11)
        middle=.5*(end+q)+Z*(10 if i!=3 else 14)
        cores(g,key,[end,start,middle,q],Y,
              [('wireIvory','wireRed'),('wireGreen','wireOchre'),('wireRed','wireIvory'),('wireBlue','wireGreen')][i])
        # Each pair emerges from its own short rubber sleeve.
        g.part(key,'loomTape',tube([q,middle,start],3.7,11,4))
    # Timing end takes a broad dog-leg over the regulator branch and seats
    # inside the black cover at the edge of the timing belt.
    key=H+'TimingEnd'
    path=[(-1211,-275,690),(-1228,-301,685),(-1227,-319,677),(-1209,-342,671),
          (-1187,-354,672),(-1162,-353,680),(-1153,-352,704),(-1153,-364,717),
          (-1154,-386,719),(-1155,-413,716),(-1150,-428,708),(-1131,-432,698),(-1114,-430,694)]
    conduit(g,key,path,9.2,tape=11.4,n=15)
    boot(g,key,path[-1],unit([1.,.04,-.35]),10.,height=12)
    # Woven ID band. The colour and number follow the red car, photo 120.
    a=np.array([-1155.,-351.5,696.])
    d=unit([.34,0,.94])
    g.part(key,'harnessMark',cylinder(a-6*d,a+7*d,9.64,20))
    g.part(key,'wireRed',text3d('4',a+np.cross(d,Y)*9.85,-Y,d,6.8,8.5,.4))
    # Split branch to the alternator along the front lip of the timing guard.
    path=[(-1114,-430,694),(-1103,-430,676),(-1079,-435,658),(-1054,-432,652),
          (-1026,-432,654),(-981,-429,656),(-942,-426,655),(-909,-429,661),
          (-888,-419,671),(-867,-397,680),(-843,-385,680),(-828,-380,675)]
    conduit(g,key,path,6.45,pitch=4.9,n=11)
    tie(g,key,(-980,-429,656),X,6.4,-Y)
    tie(g,key,(-1079,-435,658),unit([1,.1,-.4]),6.55,-Y)
    q=plug(g,key,(-822,-378,651),Z,Y,13,12,12,mat='green')
    cores(g,key,[q,(-822,-378,669),(-824,-379,673),path[-1]],X,('wireIvory','wireOchre','wireGreen'),3.)
    # Small distributor sockets under the metal rain shield.
    for y,h,colors in [(-325,670,('wireRed','wireGreen')),(-263,649,('wireBlue','wireIvory'))]:
        u=unit([.55,-.84,-.05])
        q=plug(g,key,(-847.,y,648.),u,Z,13.,12.,16.,mat='green')
        end=q+u*13
        cores(g,key,[q,q+u*6,end],np.cross(u,Z),colors)
        path=[end,end+u*9,(-811,y-39,h+4),(-811,-358,686),(-833,-383,678)]
        conduit(g,key,path,4.2,mat='rubber',n=10)
        boot(g,key,end,u,4.,height=9)


def intake_branch(g):
    key=H+'Throttle'
    # Pale four-pin connector and the visible coloured tails following the
    # side of the throttle casting. The ABV capsule sits just below.
    p=plug(g,key,(-1298.,-187.,622.),-Y,Z,21.,17.,18.,mat='plugSky')
    q=np.array([-1306.,-220.,652.])
    cores(g,key,[p,(-1302,-212,628),(-1303,-216,639),q],X,
          ('wireGreen','wireIvory','wireRed','wireBlue'),3.6)
    conduit(g,key,[q,(-1317,-225,675),(-1310,-241,683),(-1294,-258,684),
                  (-1273,-266,670),(-1258,-284,649)],5.4,tape=10.)
    a=plug(g,key,(-1241.,-214.,624.),-Y,Z,18.,13.,15.)
    cores(g,key,[a,(-1241,-237,627),(-1243,-245,638),(-1245,-251,648)],X,
                                       ('wireIvory','wireRed','wireGreen'))
    conduit(g,key,[(-1245,-251,648),(-1246,-262,658),(-1253,-276,658),(-1258,-284,649)],5.2,tape=10)
    # Blue VSV connector and the switched SC12 clutch.
    key=H+'Blower'
    a=plug(g,key,(-1296,-310,587),Z,-X,15.,13.,13.,mat='blue')
    cores(g,key,[a,(-1296,-310,612),(-1297,-305,621),(-1298,-295,624)],Y,('wireRed','wireGreen'))
    conduit(g,key,[(-1297,-306,622),(-1297,-295,624),(-1297,-289,624),(-1291,-283,628)],4.1,n=10)
    path=[(-1291,-283,628),(-1276,-309,627),(-1269,-341,621),(-1276,-370,600),
          (-1285,-389,586),(-1284,-397,571)]
    conduit(g,key,path,5.8,pitch=4.1,n=11)
    p=plug(g,key,(-1275,-388,550),unit([-.23,-.33,1]),-X,14,12,13.,mat='terminal')
    cores(g,key,[p,(-1281,-395,566),path[-1]],X,('wireIvory','wireBlue'))
    tie(g,key,(-1269,-341,621),unit([0,-1,-.37]),5.8,-X)


def front_branch(g):
    key=H+'Bulkhead'
    # Main trunk across the back of the cabin. Wire routes behind the
    # charge-air cooler are approximations, as the pack hides those portions.
    path=[(-1155,-413,716),(-1137,-434,694),(-1121,-437,689),(-1101,-439,681),(-1078,-441,681),(-1012,-445,690),
          (-961,-464,664),(-891,-465,670),(-827,-456,677),(-775,-433,684),
          (-747,-391,686),(-740,-335,687),(-739,-229,687),(-737,-134,697),
          (-736,-34,704),(-750,55,695),(-792,135,684),(-853,160,675),(-907,178,668)]
    conduit(g,key,path,9.7,pitch=5.75,n=12)
    for i in [3,6,9,11,13,14]:
        p=np.array(path[i])
        d=unit(np.subtract(path[i+1],path[i-1]))
        boot(g,key,p-d*9,d,9.8,height=19)
        tie(g,key,p,d,10.3,Z,mat='looseClip')
        if i in (9,11):
            g.part(key,'black',box(p+[29,0,0],(55,19,3.8),1.6,1))
            bolt(g,key,p+[47,0,2],Z,5.5)
    # Ring terminal fastened to a local earth lug.
    p=np.array([-825.,-500.,757.])
    g.part(key,'paint',box(p-Y*5,(36,12,39),2.1,2))
    q=lug(g,key,p,Y,X)
    conduit(g,key,[q,(-781,-485,754),(-763,-442,722),(-765,-423,685)],4.1,n=11)
    # Coil primary. The high-tension lead is part of the ignition assembly.
    key=H+'Coil'
    a=plug(g,key,(-1035,-458,656),unit([.94,.37,.09]),Z,16,13,20,'terminal')
    cores(g,key,[a,(-1003,-446,661),(-996,-443,672),(-998,-446,683)],Y,('wireOchre','wireRed','wireIvory'))
    boot(g,key,(-998,-446,681),unit([.2,-.18,.95]),4.5)
    g.part(key,'iron',lathe((-1054,-465,663),Z,[(13,-6),(19,-5),(15,0),(13,4)],24))
    # The auxiliary plug seen under the filler neck and its retainer.
    p=np.array([-1097.,-449.,649.])
    g.part(key,'zinc',box(p+[-2,-9,-12],(36,46,4),1.9,1))
    g.part(key,'plastic',box(p+[-4,0,0],(35,25,24),2.8,2))
    a=plug(g,key,p-X*21,-X,Z,21.,19.,24.,mat='blue')
    cores(g,key,[a,(-1151,-449,649),(-1156,-447,659),(-1159,-432,667)],Y,('wireIvory','wireBlue','wireRed'))
    conduit(g,key,[(-1158,-435,666),(-1159,-414,678),(-1156,-388,698),(-1153,-364,717)],5.,tape=11,n=11)
    bolt(g,key,(-1097,-475,639),Z,6.1)


def left_branch(g):
    key=H+'AirMeter'
    path=[(-907,178,668),(-915,214,641),(-929,214,610),(-985,212,580),
          (-1081,201,584),(-1111,194,595)]
    conduit(g,key,path,8.,pitch=5.7)
    tie(g,key,path[3],unit([-1.,-.12,0]),8,Z)
    key=H+'AirMeter_Connector'
    a=plug(g,key,(-1143,194,595),X,Z,46.,21.,23.,mat='terminal')
    cores(g,key,[a,(-1116,194,595),path[-1]],Y,
          ('wireBlue','wireIvory','wireRed','wireOchre','wireGreen','wireBlue','wireIvory'),4.)
    key=H+'WaterOutlet'
    # Side-entry plug above the separate sender blade at the heater stub.
    a=plug(g,key,(-973,52,621),X,Z,15.,14.,17.,mat='terminal')
    cores(g,key,[a,(-948,52,622),(-945,52,630),(-950,52,644)],Y,('wireRed','wireIvory'))
    g.part(key,'rubber',lathe((-980,52,592),X,[(5.5,-1),(5.9,0),(5.8,11),(4.5,15),(3.,18)],18))
    conduit(g,key,[(-965,52,592),(-952,52,592),(-940,52,600),(-937,52,615),
                          (-940,52,635),(-945,52,643),(-951,52,646)],1.9,mat='wireGreen',n=10)
    path=[(-949,52,641),(-956,52,652),(-970,54,664),(-996,55,674),
          (-1029,60,678),(-1054,71,669),(-1067,88,652),(-1068,128,629),
          (-1065,177,594),(-1068,203,584)]
    conduit(g,key,path,4.9,pitch=3.9,n=11)
    boot(g,key,path[0],unit([-.58,0.,.84]),4.94,height=12)
    # Battery / fuse box connection and starter cable under the cooler.
    key=H+'PowerFeed'
    path=[(-907,178,668),(-899,190,688),(-901,206,726),(-894,217,742),(-864,224,738)]
    conduit(g,key,path,7.8,mat='loomTape')
    tie(g,key,path[2],unit([.7,.3,.7]),7.75,-X)
    path=[(-901,204,718),(-917,254,676),(-920,311,624),(-921,375,618),
          (-911,427,618),(-890,461,624)]
    conduit(g,key,path,10.,pitch=5.1,n=12)
    for index in (1,3):
        q=np.array(path[index])
        d=unit(np.subtract(path[index+1],path[index-1]))
        boot(g,key,q,d,10.,height=16)


def build(g):
    materials(g)
    import starter
    starter.build(g)
    injector_branch(g)
    intake_branch(g)
    front_branch(g)
    left_branch(g)
