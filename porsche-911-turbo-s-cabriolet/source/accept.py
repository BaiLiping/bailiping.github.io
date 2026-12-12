from playwright.sync_api import sync_playwright
from pathlib import Path
import sys
w,h=map(int,sys.argv[1].split('x'))
mobile=w<1000
errs=[]
out=Path('checks')
out.mkdir(exist_ok=True)
with sync_playwright() as pw:
    b=pw.chromium.launch(channel='chrome',headless=True,args=['--enable-webgl','--ignore-gpu-blocklist','--enable-unsafe-swiftshader'])
    s=b.new_page(viewport=dict(width=w,height=h),is_mobile=mobile,has_touch=mobile,reduced_motion='reduce' if w==390 else 'no-preference')
    s.set_default_timeout(120000)
    s.on('pageerror',lambda e: errs.append(str(e)))
    s.on('console',lambda m: errs.append(m.text[:900]) if m.type=='error' else None)
    def diag():
        return s.evaluate('window.__studioDiag')
    def snap(k):
        s.screenshot(path=str(out/f'{w}-{k}.png'))
    def check(e):
        s.wait_for_function('window.__studioDiag?.loaded && ('+e+')',timeout=170000)
    s.add_init_script('''let phases=[]; window.__phases=phases; function sample(){let d=window.__studioDiag; if(d?.loaded)phases.push([d.explode,d.introActive]); if(!d?.loaded || d.introActive||!phases.length)requestAnimationFrame(sample)} requestAnimationFrame(sample);''')
    s.goto('http://127.0.0.1:8800/porsche-911-turbo-s-cabriolet/#model')
    check('!document.querySelector("#bar").inert')
    first=diag()
    print(first,errs,s.evaluate('window.__phases'))
    assert sum(p.startswith('Pivot_') for p in first['pivots'])==22 and first['referenceViewCount']==64
    snap('opening')
    if w==390:
        assert first['explode']==1 and not first['introActive']
        s.locator('#exploded-view').tap()
    else:
        snap('transition')
    check('window.__studioDiag.explode===0 && !window.__studioDiag.introActive')
    snap('assembled')
    for el in ['#exploded-view','#tools [data-command="i"]','#more > summary','#tools [data-command="r"]']:
        box=s.locator(el).bounding_box()
        print(el,box)
        assert box and box['x']>=-1 and box['x']+box['width']<=w+1
    if w==1280:
        for i,k in enumerate(['doorL','doorR','hood','fuel','lid','wing','roof']):
            s.locator('#more > summary').click()
            s.locator('[data-panel="'+k+'"]').click()
            assert diag()['panels'][k]==1
        snap('open')
        s.keyboard.press('x')
        check('window.__studioDiag.xray>.97')
        snap('xray')
        s.keyboard.press('r')
        assert not any(diag()['panels'].values())
    else:
        s.locator('#tools [data-command="i"]').tap()
        assert diag()['interiorView']
        s.locator('#tools [data-command="r"]').tap()
        assert not diag()['interiorView']
    s.goto('http://127.0.0.1:8800/porsche-911-turbo-s-cabriolet/?frame=35&compare=1#porsche-views')
    check('window.__studioDiag.selectedView?.includes("Front profile") && window.__studioDiag.framingSettled')
    snap('split')
    key=diag()['selectedView']
    s.locator('#match-view').click()
    s.wait_for_url('**#model')
    assert diag()['selectedView']==key
    snap('match')
    print(diag(),errs)
    assert not errs,errs
    b.close()
