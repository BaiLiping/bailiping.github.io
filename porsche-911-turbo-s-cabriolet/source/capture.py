"""Capture model-only renders through the page's Compare registration (adapted from the home workspace tool).

Usage: capture.py --web DIR --port P --frames 0,4,12|ext|all --tag TAG [--scale 2] [--out DIR]
Writes <out>/<tag>/<frame-id>.jpg at native/scale size.
"""
import argparse, io, json, subprocess, sys, time, socket
from pathlib import Path
from PIL import Image
from playwright.sync_api import sync_playwright

def parse_frames(spec, views):
    if spec == 'all': return list(range(len(views)))
    if spec == 'ext': return [i for i, v in enumerate(views) if v.get('group') == 'Exterior']
    out = []
    for part in spec.split(','):
        if '-' in part:
            a, b = part.split('-'); out.extend(range(int(a), int(b) + 1))
        else: out.append(int(part))
    return out

def port_open(p):
    s = socket.socket();
    try:
        s.connect(('127.0.0.1', p)); return True
    except OSError: return False
    finally: s.close()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--web', required=True)
    ap.add_argument('--port', type=int, default=8901)
    ap.add_argument('--frames', default='ext')
    ap.add_argument('--tag', required=True)
    ap.add_argument('--scale', type=float, default=2.0)
    ap.add_argument('--out', default=str(Path(__file__).resolve().parents[1] / 'renders'))
    ap.add_argument('--photo', type=float, default=0.0, help='photo share 0..100 (0 = model only)')
    a = ap.parse_args()
    web = Path(a.web)
    srv = None
    if not port_open(a.port):
        srv = subprocess.Popen([sys.executable, '-m', 'http.server', str(a.port), '--bind', '127.0.0.1', '--directory', str(web.resolve().parent)],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(50):
            if port_open(a.port): break
            time.sleep(0.1)
    views = json.loads((web / 'porsche-views.json').read_text())
    out = Path(a.out) / a.tag
    out.mkdir(parents=True, exist_ok=True)
    errors = []
    origin = f'http://127.0.0.1:{a.port}/{web.resolve().name}/'
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(channel='chrome', headless=True,
                                         args=['--enable-webgl', '--ignore-gpu-blocklist', '--enable-unsafe-swiftshader'])
            page = browser.new_page(viewport={'width': 1280, 'height': 720}, device_scale_factor=1, reduced_motion='reduce')
            page.on('pageerror', lambda e: (print(str(e),flush=True),errors.append(str(e))))
            page.on('console', lambda m: (print(m.text[:600],flush=True),errors.append('console ' + m.text)) if m.type == 'error' else None)
            ids = parse_frames(a.frames, views)
            page.set_default_timeout(120000)
            page.goto(origin + '?frame='+str(ids[0])+'&compare=1#porsche-views')
            page.wait_for_function('window.__studioDiag?.loaded && document.documentElement.classList.contains("compare-photos")', timeout=180000)
            page.add_style_tag(content='#studio-header,#photo-footer,#comparison-controls,.photo-frame::after{display:none!important}'
                                       '#photo-room{inset:0!important;grid-template-rows:100%!important}#photo-room figure{width:100%;height:100%}')
            page.eval_on_selector('#comparison-split', '(el,v)=>{el.value=String(v);el.dispatchEvent(new Event("input"))}', a.photo)
            for i in ids:
                view = views[i]
                w, h = round(view['width'] / a.scale), round(view['height'] / a.scale)
                if page.viewport_size != {'width': w, 'height': h}:
                    page.set_viewport_size({'width': w, 'height': h})
                if i != ids[0]:
                    page.locator('#photo-angle').select_option(index=i, force=True)
                page.wait_for_function('id=>document.querySelector("#photo").complete && document.querySelector("#photo").currentSrc.includes(id+".webp") && window.__studioDiag.selectedView===document.querySelector("#photo-angle").selectedOptions[0].text', arg=view['id'], timeout=120000)
                page.evaluate('()=>new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(done)))')
                page.wait_for_function('window.__studioDiag.framingSettled', timeout=120000)
                page.evaluate('()=>new Promise(done=>setTimeout(done,150))')
                box = page.locator('.photo-frame').bounding_box()
                if max(abs(box['width'] - w), abs(box['height'] - h), abs(box['x']), abs(box['y'])) > 1.5:
                    print('WARN box', i, box, w, h)
                image = Image.open(io.BytesIO(page.screenshot(type='png', timeout=120000))).convert('RGB')
                path = out / (view['id'] + '.webp')
                image.save(path, quality=91, method=3)
                print(i, path, flush=True)
            browser.close()
    finally:
        if srv: srv.terminate()
    if errors:
        print('ERRORS:', errors[:20])
        if any('Shader Error' in e or 'WebGLProgram' in e or 'ReferenceError' in e for e in errors): raise RuntimeError('Viewer failed to render')

if __name__ == '__main__':
    main()
