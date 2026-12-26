// Run from the site root with Playwright available on NODE_PATH.
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const out=process.env.LATENT_QA_DIR||'/tmp/latent-field-qa';
const base=process.env.LATENT_BASE_URL||'http://127.0.0.1:8786/latent-field-tracking/';
fs.mkdirSync(out,{recursive:true});
(async()=>{
 const browser=await chromium.launch({channel:'chrome',headless:true});
 const issues=[];
 try{
  async function open(path,width=1280,height=720){
   const page=await browser.newPage({viewport:{width,height}});
   page.setDefaultTimeout(10000);
   page.on('pageerror',err=>issues.push(err.message));
   page.on('console',m=>{if(m.type()==='error')issues.push(m.text());});
   page.on('response',r=>{if(r.status()>=400)issues.push([r.status(),r.url()]);});
   await page.goto(base+path);
   return page;
  }
  const page=await open('');
  await page.waitForSelector('section.present .bento-slide');
  const ids=await page.evaluate(()=>JSON.parse(document.querySelector('#bento-doc').textContent).slides.map(s=>s.id));
  const labs=await page.evaluate(()=>JSON.parse(document.querySelector('#bento-inline-live-map').textContent));
  assert.equal(ids.length,28);assert.equal(labs.length,2);
  const at=i=>page.waitForFunction(id=>document.querySelector('section.present .bento-slide')?.dataset.slideId===id,ids[i]);
  async function goto(i){
   await page.evaluate(n=>location.hash='#/'+n,i);await at(i);
   await page.waitForFunction(()=>[...document.querySelectorAll('section.present .math-tex')].every(e=>e.querySelector('mjx-container')));
   await page.waitForTimeout(140);
  }
  const capture=name=>page.screenshot({path:out+'/'+name+'.png'});
  async function layout(f){
   const clipped=await f.evaluate(()=>[...document.querySelectorAll('body,.shell,.controls,.results,.side-panel,.main-plot,.metrics,.double-plots,.scope')].filter(e=>e.scrollHeight>e.clientHeight+1||e.scrollWidth>e.clientWidth+1).map(e=>[e.className,e.scrollHeight,e.clientHeight,e.scrollWidth,e.clientWidth]));
   if(clipped.length)issues.push([f.url(),clipped]);
  }
  async function mounted(){
   const handle=await page.waitForSelector('section.present iframe[data-ready]');
   const f=await handle.contentFrame();
   await f.waitForSelector('.metrics strong');
   await layout(f);
   return f;
  }
  for(const [i,id] of ids.entries()){
   await goto(i);
   if(id.endsWith('-live'))await mounted();
   else assert.equal(await page.locator('section.present iframe').count(),0);
   const failures=await page.evaluate(()=>[...document.querySelectorAll('section.present .bento-el-text')].flatMap(e=>{
    const child=e.firstElementChild,box=e.getBoundingClientRect(),inner=child.getBoundingClientRect();
    const right=Math.max(inner.right-box.right,child.scrollWidth-child.clientWidth),bottom=inner.bottom-box.bottom;
    const raw=/\\[([]/.test(child.innerText);
    return bottom>3||right>3||raw?[{id:e.dataset.elId,bottom,right,raw}]:[];
   }));
   if(failures.length)issues.push({id,failures});
   assert.equal(await page.locator('section.present [data-mml-node="merror"]').count(),0);
   await capture(String(i+1).padStart(2,'0')+'-'+id);
  }
  for(const lab of labs){
   const i=lab.slideIndex;
   await goto(i-1);await page.locator('.reveal').focus();await page.keyboard.press('ArrowRight');await at(i);
   const f=await mounted();
   const val=sel=>f.locator(sel+' strong').allTextContents();
   const focus=lab.slide==='covariance-live'?'#separation':'#learn-snr';
   if(lab.slide==='covariance-live'){
    assert.deepEqual(await val('#cov-metrics'),['8.0°','7.0°','1','0.74°']);
    await f.locator('[data-separation="30"]').click();
    assert.equal((await val('#cov-metrics'))[2],'2');
    assert.equal(await f.locator('#angle-chart circle').count(),2);
    await capture('apart');
    for(const threshold of ['0.1','0.95']){
     await f.locator('#threshold').fill(threshold);
     assert.equal((await val('#cov-metrics'))[0],'15.5°');
    }
    for(const extreme of [['2','-10','1'],['50','20','128']]){
     await f.locator('#separation').fill(extreme[0]);await f.locator('#snr').fill(extreme[1]);
     await f.locator('#snapshots').selectOption(extreme[2]);await layout(f);
    }
    await f.locator('#resample').click();assert.equal(await f.locator('#cov-seed').inputValue(),'8');
    await f.locator('#cov-reset').click();assert.equal((await val('#cov-metrics'))[0],'8.0°');
   }else{
    await f.locator('#step').click();
    const fit=await val('#learn-metrics');assert.equal(fit[0],fit[1]);assert.notEqual(fit[2],fit[3]);
    await f.locator('#learn-reset').click();
    const run=async()=>{await f.locator('#run').click();await f.waitForFunction(()=>!document.querySelector('#run').disabled);};
    await run();await layout(f);
    assert.deepEqual((await val('#learn-metrics')).slice(0,2),['0.0393','0.0396']);
    await capture('learned');
    await f.locator('#learning-on').uncheck();await run();
    assert.deepEqual((await val('#learn-metrics')).slice(0,2),['0.0396','0.0396']);
    for(const snr of ['-6','16']){
     await f.locator('#learn-snr').fill(snr);
     await f.locator('#step').click();await layout(f);
    }
    await f.locator('#play').click();await f.waitForFunction(()=>document.querySelector('#frame-label').textContent.startsWith('Frame 3'));
    await f.locator('#play').click();assert.equal(await f.locator('#play').getAttribute('aria-pressed'),'false');
   }
   await f.locator(focus).focus();await page.keyboard.press('ArrowRight');await at(i);
   await page.keyboard.press('Escape');await page.waitForFunction(()=>document.activeElement.classList.contains('reveal'));
   await f.locator(focus).focus();await page.keyboard.press('PageUp');await at(i-1);
   await page.keyboard.press('PageDown');await at(i);
   const fresh=await mounted();await fresh.locator(focus).focus();await page.keyboard.press('PageDown');await at(i+1);
  }
  await goto(0);await page.locator('section.present [data-el-id="browse"]').click();await at(1);
  for(const [n,lab] of labs.entries()){
   await page.locator('section.present [data-el-id="demo-'+(n?7:2)+'"]').click();
   await at(lab.slideIndex-1);await page.locator('section.present [data-el-id="contents"]').click();await at(1);
  }
  await page.locator('section.present [data-el-id="extension"]').click();await at(27);
  await goto(7);await mounted();
  await page.evaluate(()=>window.dispatchEvent(new Event('beforeprint')));
  assert.equal(await page.locator('#bento-print .bp-page').count(),28);
  assert.equal(await page.locator('#bento-print iframe').count(),0);
  assert.equal(await page.locator('#bento-print img[src*="fallback"]').count(),2);
  await page.pdf({path:out+'/print.pdf',printBackground:true,preferCSSPageSize:true});
  await page.evaluate(()=>window.dispatchEvent(new Event('afterprint')));
  for(const path of ['live/?lab=covariance','live/?lab=learning','study.html']){
   const p=await open(path,390,844);
   await p.waitForFunction(()=>document.querySelector('mjx-container'));
   await p.evaluate(()=>window.MathJax.startup.promise);
   assert.equal(await p.locator('[data-mml-node="merror"]').count(),0);
   assert.ok(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),'narrow page overflow '+path);
   await p.screenshot({path:out+'/mobile-'+(path.split('=').at(-1))+'.png',fullPage:path.startsWith('live')});await p.close();
  }
  console.log(JSON.stringify({slides:ids.length,labs:labs.length,issues},null,2));assert.deepEqual(issues,[]);
 }finally{await browser.close();}
})().catch(err=>{console.error(err);process.exit(1)});
