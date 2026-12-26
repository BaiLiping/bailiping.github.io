// Run with a local static server at the site root. The same renderer supplies
// the print fallbacks and the sandboxed, embedded experiments.
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const path=require('node:path');
const routes=require('./live-demos.json');
const base=new URL('/score-kalman-filter/',process.env.SCORE_SITE||'http://127.0.0.1:8765');
const traces={
  shape:[['one-well',/46.5%/],['two-wells',/10.3%/]],
  probe:[['peak',/peak/],['valley',/valley/],['slope',/1.34/],['scale',/1.34/]],
  balance:[['precise',/1.17/],['noisy',/0.81/]],
  score:[['quart',/0.000/],['quad',/1.797/]],
  closure:[['solve',/31.2660/],['c',/7.7237/,.25]],
  update:[['apply-update',/50.0%/],['right',/96.0%/],['R',/75.3%/,2.5]],
  recovery:[['negative',/1.400/],['zero',/0.000/],['positive',/−0.20/]],
  track:[['next',/Fit the score/i],['next',/Add the reading/i],['next',/0.0297/],['skip',/0.0476/]]
};
(async()=>{
  const browser=await chromium.launch({channel:process.env.PLAYWRIGHT_CHANNEL});
  try {
    const page=await browser.newPage({viewport:{width:1136,height:475},deviceScaleFactor:2});
    const errors=[];
    page.on('pageerror',e=>errors.push(e.message));
    async function checkLayout(key){
      const size=await page.evaluate(()=>{
        const panel=document.querySelector('aside');
        return {width:document.documentElement.scrollWidth,height:document.documentElement.scrollHeight,
          panelOverflow:panel.scrollHeight-panel.clientHeight};
      });
      assert.ok(size.width<=1136 && size.height<=475 && size.panelOverflow<=1,key+' '+JSON.stringify(size));
      assert.doesNotMatch(await page.locator('main').innerHTML(),/NaN|Infinity|undefined/);
    }
    for (const route of routes) {
      const key=new URL(route.source,base).searchParams.get('lab');
      await page.goto(new URL(route.src,base).toString());
      await page.waitForSelector('html[data-ready=true] .chart svg');
      await page.evaluate(()=>document.fonts.ready);
      await checkLayout(key);
      const answer=page.locator('#answer');
      const initial=await answer.innerText();
      if(process.env.SCORE_UPDATE_FALLBACKS==='1'){
        await page.screenshot({path:path.join(__dirname,'fallback',key+'.png')});
      }
      for(const [id,expected,value] of traces[key]){
        const control=page.locator('#'+id);
        if(value===undefined) await control.click();
        else await control.evaluate((e,v)=>{e.value=v;e.dispatchEvent(new Event('input'))},value);
        assert.match(await answer.innerText(),expected,key+'/'+id);
        await checkLayout(key+'/'+id);
      }
      for(const slider of await page.locator('input').all()){
        for(const position of ['Home','End']){
          await slider.press(position);
          await checkLayout(key+'/'+await slider.getAttribute('id')+'/'+position);
        }
      }
      await page.locator('#reset').click();
      assert.equal(await answer.innerText(),initial);
      await page.setViewportSize({width:390,height:844});
      await page.goto(new URL(route.source,base).toString());
      await page.waitForSelector('html[data-ready=true] .chart svg');
      assert.equal(await answer.innerText(),initial);
      assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),key+' mobile overflow');
      await page.setViewportSize({width:1136,height:475});
      console.log('Passed',key);
    }
    await page.setViewportSize({width:390,height:844});
    for(const route of routes){
      await page.goto(new URL('#/'+route.slide,base).toString());
      await page.waitForSelector('#phone-reader[data-id="'+route.slide+'"] a[href*="live/"]',{timeout:6000});
      assert.equal(await page.locator('#phone-reader a').last().getAttribute('href'),route.source);
    }
    await page.goto(new URL('study.html',base).toString());
    await page.waitForFunction(()=>!document.querySelector('.math-tex:not(:has(mjx-container))'));
    assert.equal(await page.locator('[data-mml-node=merror]').count(),0);
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
    assert.deepEqual(errors,[]);
  } finally {await browser.close();}
})().catch(error=>{console.error(error);process.exitCode=1;});
