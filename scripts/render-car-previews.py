"""Render assembled vehicle previews from a local copy of the site.

Serve the repository root at http://127.0.0.1:8231/ or set URL. Run with
Python 3, Playwright and Chrome. Optionally pass slug fragments to render a
subset, or set OUT to write a separate directory of stills for review.
"""
import base64
import os
import re
import sys
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ["OUT"]) if "OUT" in os.environ else None
if OUT:
    OUT.mkdir(parents=True, exist_ok=True)
URL = os.environ.get("URL", "http://127.0.0.1:8231").rstrip("/")
AZIMUTH = float(os.environ.get("AZIMUTH", 49))
PITCH = float(os.environ.get("PITCH", 5.5))
SSR = 2
# The added falloff runs only on the floor shader. Mesh colors and trim are
# untouched, including at the edges of a wide car or the tires of a tall SUV.
FALLOFF = f"""
        vec2 posterPos = gl_FragCoord.xy / vec2({1200*SSR:.1f}, {630*SSR:.1f});
        vec2 border = min(posterPos, 1.0 - posterPos);
        shade *= smoothstep(.015, .116, border.x) * smoothstep(.028, .100, border.y);
        outgoingLight *= 1.0 - shade;"""

SHOT = """([sign,scale,azimuth,pitch,ss,format])=>{
 const {renderer,scene,camera}=qa, {floor,setBackdrop,update}=qaFloor;
 const cam=camera.clone();
 cam.clearViewOffset();
 cam.up.set(0,1,0);
 cam.zoom=1;
 renderer.setPixelRatio(1);
 scene.background.setHex(0xffffff);
 if (scene.fog) scene.fog.color.setHex(0xffffff);
 setBackdrop(0xffffff);
 floor.visible=true;
 update();
 floor.visible=false;
 scene.updateMatrixWorld(true);
 // Measure visible meshes in the assembled pose. Relative camera distance
 // preserves the same perspective for a 4 m coupe and a 6 m pickup.
 const lo=cam.position.clone().setScalar(Infinity),hi=lo.clone().setScalar(-Infinity);
 const corner=cam.position.clone();
 scene.traverseVisible(o=>{
   if(!o.isMesh || o===floor || !o.geometry?.attributes.position)return;
   if(!o.geometry.boundingBox)o.geometry.computeBoundingBox();
   const b=o.geometry.boundingBox;
   for(let j=0;j<8;j++){
     corner.set((j&1?b.max:b.min).x,(j&2?b.max:b.min).y,(j&4?b.max:b.min).z).applyMatrix4(o.matrixWorld);
     if(corner.length()*scale>6800)continue;
     lo.min(corner);hi.max(corner);
   }
 });
 const length=hi.x-lo.x;
 const target=hi.clone().add(lo).multiplyScalar(.5);
 const yaw=azimuth*Math.PI/180, el=pitch*Math.PI/180;
 const eye=cam.position.set(sign*Math.cos(yaw)*Math.cos(el),Math.sin(el),-sign*Math.sin(yaw)*Math.cos(el));
 eye.multiplyScalar(2.36*length).add(target);
 cam.lookAt(target);
 cam.near=length*.15;
 cam.far=length*9;
 cam.fov=22;
 const w=1600,h=1050;
 cam.aspect=w/h;
 renderer.setSize(w,h,false);
 cam.updateProjectionMatrix();cam.updateMatrixWorld(true);
 renderer.shadowMap.needsUpdate=true;
 renderer.render(scene,cam);
 const canvas=document.createElement('canvas'),ctx=canvas.getContext('2d',{willReadFrequently:true});
 canvas.width=w;canvas.height=h;
 ctx.drawImage(renderer.domElement,0,0);
 const px=ctx.getImageData(0,0,w,h).data;
 let l=w,t=h,r=0,d=0;
 for(let y=0;y<h;y++)for(let x=0;x<w;x++){
    const i=(y*w+x)*4;
    if(px[i]+px[i+1]+px[i+2]<724){l=Math.min(l,x);r=Math.max(r,x);t=Math.min(t,y);d=Math.max(d,y)}
 }
 if(l<3 || t<3 || r>w-4 || d>h-4 || r<=l || d<=t)throw Error('Clipped or empty silhouette '+[l,t,r,d]);
 // Fit the painted silhouette, reserving extra white for the floor shadow.
 // Re-render this frustum at 2x so no shadow gets clipped by the scout frame.
 const ratio=Math.max((r-l+1)/1090,(d-t+1)/513);
 cam.setViewOffset(w,h,(l+r+1)*.5-600*ratio,(t+d+1)*.5-301*ratio,1200*ratio,630*ratio);
 cam.updateProjectionMatrix();
 renderer.setSize(1200*ss,630*ss,false);
 floor.visible=true;
 update();
 renderer.shadowMap.needsUpdate=true;
 renderer.render(scene,cam);
 canvas.width=1200;canvas.height=630;
 ctx.fillStyle='white';ctx.fillRect(0,0,1200,630);
 ctx.imageSmoothingEnabled=true;ctx.imageSmoothingQuality='high';
 ctx.drawImage(renderer.domElement,0,0,1200,630);
 const pixels=ctx.getImageData(0,0,1200,630).data;
 for(let y=0;y<630;y++)for(let x=0;x<1200;x++){
   if(x>=10&&x<1190&&y>=10&&y<620)continue;
   const i=4*(y*1200+x);
   if(pixels[i]+pixels[i+1]+pixels[i+2]!==765) throw Error('Nonwhite perimeter at '+x+','+y);
 }
 return [[Math.round((r-l+1)/ratio),Math.round((d-t+1)/ratio),Math.round(length*scale)],canvas.toDataURL('image/'+format,.965).split(',')[1]];
}"""


def capture(browser, glb):
    car = glb.parent.name
    page = browser.new_page(
        viewport=dict(width=1640, height=1000), reduced_motion="reduce"
    )
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    def handler(route):
        u = route.request.url
        if (
            route.request.resource_type == "document"
            or "/studio.js" in u
            or "/lighting.js" in u
        ):
            resp = route.fetch()
            data = re.sub(
                r"renderer\.render\(scene,\s*camera\)",
                r"(window.qa={scene,renderer,camera},renderer.render(scene,camera))",
                resp.text(),
            )
            data = data.replace(
                "return { floor, addCaster, update, setBackdrop };",
                "return window.qaFloor={ floor, addCaster, update, setBackdrop };",
            )
            if "/lighting.js" in u:
                assert "outgoingLight *= 1.0 - shade;" in data
                data = data.replace("outgoingLight *= 1.0 - shade;", FALLOFF)
            return route.fulfill(response=resp, body=data)
        route.continue_()

    page.route(URL + "/**", handler)
    try:
        page.goto(f"{URL}/{car}/", wait_until="domcontentloaded")
        page.wait_for_function(
            "()=> window.qa && window.qaFloor && qa.renderer.info.render.calls>0 && !document.querySelector('#exploded-view,#explode').closest('[inert]')",
            timeout=30000,
        )
        page.wait_for_timeout(450)
        page.locator("#reset,[data-command=r]").first.evaluate("b=>b.click()")
        page.wait_for_timeout(1150)
        scale = 1000 if car.startswith(("acura", "ford", "honda-civic-c")) else 18
        sign = -1 if car.startswith(("acura", "honda-civic-c")) else 1
        image_type = "jpeg"
        bounds, encoded = page.evaluate(
            SHOT, [sign, scale, AZIMUTH, PITCH, SSR, image_type]
        )
        if errors:
            raise RuntimeError(errors)
        print(car, *bounds, flush=True)
        target = OUT / (car + ".jpg") if OUT else glb.with_name("preview.jpg")
        target.write_bytes(base64.b64decode(encoded))
    finally:
        page.close()


if __name__ == "__main__":
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            channel="chrome",
            args=[
                "--enable-gpu",
                "--ignore-gpu-blocklist",
                "--use-angle=vulkan",
                "--enable-unsafe-swiftshader",
            ],
        )
        for glb in sorted(ROOT.glob("*/*.glb")):
            if glb.name != "technical-model.glb" and (
                not sys.argv[1:] or any(s in glb.parent.name for s in sys.argv[1:])
            ):
                capture(browser, glb)
        browser.close()
