"""Usage: python3 build-openings.py cabin.glb openings.glb"""
from openings import *

sources={
 '8b1278ff080f882ea5808d7833dd4f9bcb38b7f688128d9bb9051db879c69329':('chev',18),
 '57f591eed79429bc0852baf2e2c6b2bba864fd0359b8876e899a3f4ad97e4a52':('ford',1000),
 'e45801d1317f02a9c1aa832186b6f35c15ee01fafc3386c0bb7b83e786bc7861':('tesla',18)}
if __name__=='__main__':
    if len(sys.argv)!=3:raise SystemExit(__doc__)
    src,dest=sys.argv[1:]
    digest=sha256(Path(src).read_bytes()).hexdigest()
    if digest not in sources:raise SystemExit('Expected output of american-cabin/build.py. SHA-256 '+digest)
    car,scale=sources[digest]
    g=Closures(src,scale,digest)
    if car=='tesla':charge(g)
    else:filler(g,car=='chev')
    doors(g,car)
    if car=="tesla":liftgate(g)
    if car=="ford":truck_bed(g)
    supports(g,car)
    g.save(dest)
