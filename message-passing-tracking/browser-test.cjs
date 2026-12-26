// Requires Playwright through NODE_PATH. Screenshots stay outside the site.
const {chromium}=require('playwright'),assert=require('node:assert/strict'),fs=require('node:fs'),M=require('./model.js'),G=require('./graph.js');
const base=process.env.TRACKING_BASE_URL||'http://127.0.0.1:8793/message-passing-tracking/',out=process.env.TRACKING_QA_DIR||'/tmp/tracking-qa';fs.mkdirSync(out,{recursive:true});
const close=(a,b,tolerance=.00006)=>assert.ok(Math.abs(a-b)<tolerance,`${a} != ${b}`);
(async()=>{
 const browser=await chromium.launch({headless:true,...(process.env.BP_CHROMIUM?{executablePath:process.env.BP_CHROMIUM}:{})});
 try{
  const page=await browser.newPage({viewport:{width:1280,height:720}}),errors=[],overflow=[];
  page.setDefaultTimeout(15000);
  page.on('pageerror',e=>errors.push(e.message));page.on('console',m=>{if(m.type()==='error')errors.push(m.text());});
  await page.goto(base);await page.waitForSelector('.reveal section.present .bento-slide');
  const ids=await page.evaluate(()=>JSON.parse(document.querySelector('#bento-doc').textContent).slides.map(s=>s.id));assert.equal(ids.length,20);
  const math=async frame=>{await frame.waitForFunction(()=>[...document.querySelectorAll('.math-tex')].every(e=>e.querySelector('mjx-container')));assert.equal(await frame.locator('[data-mml-node="merror"]').count(),0);};
  async function navigate(i){await page.evaluate(n=>{location.hash='#/'+n;},i);await page.waitForFunction(id=>document.querySelector('section.present .bento-slide')?.dataset.slideId===id,ids[i]);await page.waitForTimeout(160);await math(page);}
  for(let i=0;i<ids.length;i++){
   await navigate(i);if(ids[i].endsWith('-live')){await page.waitForSelector('section.present iframe[data-ready]');const f=await (await page.locator('section.present iframe[data-ready]').elementHandle()).contentFrame();await f.waitForSelector('#next');await math(f);}
   const issues=await page.evaluate(()=>[...document.querySelectorAll('section.present .bento-el-text')].flatMap(e=>{const r=e.getBoundingClientRect(),inner=e.firstElementChild.getBoundingClientRect();return inner.bottom>r.bottom+3||inner.right>r.right+3?[{id:e.dataset.elId,bottom:inner.bottom-r.bottom,right:inner.right-r.right}]:[]}));
   if(issues.length)overflow.push({slide:ids[i],issues});await page.screenshot({path:`${out}/${String(i+1).padStart(2,'0')}-${ids[i]}.png`});
  }
  const labs=await page.evaluate(()=>JSON.parse(document.querySelector('#bento-inline-live-map').textContent));
  assert.equal(labs.length,4);
  assert.match(await page.title(),/Message Passing for Multitarget Tracking/);
  assert.ok(page.url().startsWith(base));
  async function mounted(lab){
   await page.waitForSelector(`section.present iframe[data-ready][src*="${lab.src.slice(2)}"]`);
   const f=await (await page.locator('section.present iframe[data-ready]').elementHandle()).contentFrame();
   await f.waitForSelector('#next');await math(f);return f;
  }
  async function checkGuided(f){
   await math(f);
   const clipped=await f.evaluate(()=>{
    const rect=s=>document.querySelector(s).getBoundingClientRect();
    const bottom=rect('.guide-footer').top;
    return ['#explanation p:last-child','#visual','#visual>*:last-child'].filter(s=>rect(s).bottom>bottom+1)
      .concat([...document.querySelectorAll('.guided,.guide-body,.worked,.guide-nav,.guide-footer')].filter(e=>e.scrollWidth>e.clientWidth+1).map(e=>e.className));
   });
   assert.deepEqual(clipped,[],f.url()+' clipped '+clipped);
  }
  for(const lab of labs.slice().filter(l=>l.introSlide!=='schedule')){
   const demo=new URL(lab.src,base).searchParams.get('demo');
   await navigate(lab.slideIndex-1);assert.equal(await page.locator('section.present iframe').count(),0);
   await page.locator('.reveal').focus();await page.keyboard.press('ArrowRight');
   const f=await mounted(lab);
   for(let p=0;p<5;p++){
    if(p)await f.locator('#next').click();
    assert.equal(await f.locator('#app').getAttribute('data-index'),String(p));
    await checkGuided(f);
    await page.screenshot({path:`${out}/${demo}-${p}.png`});
   }
   await f.locator('#next').click();assert.equal(await f.locator('#app').getAttribute('data-index'),'0');
   await f.locator('[data-page="3"]').click();await f.locator('#prev').click();assert.equal(await f.locator('#app').getAttribute('data-index'),'2');
   if(demo==='scan'){
    await f.locator('[data-position="0.3"]').click();
    await f.locator('#next').click();
    const v=await f.locator('.bar-row strong').allTextContents();
    assert.equal(v[1],v[2]);assert.equal(v[4],v[5]);assert.equal(v[1],'38.29%');
    await f.locator('[data-position="1"]').click();
    assert.equal(await f.locator('.bar-row strong').nth(1).textContent(),'58.35%');
   }else if(demo==='pair'){
    close(+await f.locator('.pair-label strong').textContent(),M.trace(M.run()).reply);
    await f.locator('#next').click();close(+await f.locator('.pair-label strong').textContent(),M.trace(M.run()).updated);
   }else{
    assert.equal(await f.locator('[data-cell]').count(),7);assert.equal(await f.locator('.impossible').count(),2);
    for(const cell of M.run().exact.rows){
     const el=f.locator(`[data-cell="${cell.a.join('')}"]`);
     assert.equal(await el.textContent(),(100*cell.probability).toFixed(2)+'%');
     await el.click();assert.equal(await el.getAttribute('aria-pressed'),'true');
     await checkGuided(f);
    }
    await f.locator('[data-cell="10"]').click();
    for(const n of [1,3,12]){
     await f.locator('#iterations').selectOption(String(n));await checkGuided(f);
     assert.match(await f.locator('.grid-key').textContent(),/Exact 52.18%/);
     assert.equal(await f.locator('[data-sweep]').count(),12);
     assert.equal(await f.locator('[data-sweep="'+n+'"]').getAttribute('r'),'5');
     assert.ok((await f.locator('.grid-key').textContent()).includes('BP '+(100*M.run({iterations:n}).da.aBeliefs[0][1]).toFixed(2)+'%'));
    }
   }
   for(const z of ['-0.2','1.2']){
    await f.locator('#z2').fill(z);assert.equal(Number(await f.locator('#z2-value').textContent()),+z);await checkGuided(f);
   }
   await f.locator('#reset').click();assert.equal(await f.locator('#z2').inputValue(),'0.62');
   await f.locator('#z2').focus();await page.keyboard.press('ArrowRight');assert.equal(await f.locator('#z2').inputValue(),'0.63');
   await page.keyboard.press('PageUp');await page.waitForFunction(([id,i])=>document.querySelector('section.present .bento-slide')?.dataset.slideId===id&&location.hash==='#/'+i,[lab.introSlide,lab.slideIndex-1]);
  }
  // Cover, Contents and the common footer exercise Bento's internal links.
  async function follow(from,element,to){
   await navigate(ids.indexOf(from));
   await page.locator(`section.present [data-el-id="${element}"]`).click();
   await page.waitForFunction(([id,i])=>document.querySelector('section.present .bento-slide')?.dataset.slideId===id&&location.hash==='#/'+i,[to,ids.indexOf(to)],{timeout:3500});
  }
  const links=await page.evaluate(()=>JSON.parse(document.querySelector('#bento-doc').textContent).slides.slice(0,2).flatMap(s=>s.elements
    .filter(e=>/^(toc-\d|route-\d|entry-|demo-)/.test(e.id)).map(e=>[s.id,e.id,e.link])));
  for(const [from,element,to] of links)await follow(from,element,to);
  await follow('graph','chrome-index','contents');
  await follow('overview','deck-extension-shortcut','s-extensions');
  const schedule=ids.indexOf('schedule-live'),graphLab=labs.find(l=>l.slideIndex===schedule);
  await navigate(schedule-1);assert.ok(!page.frames().some(f=>f.url().includes('embed=region')));await page.keyboard.press('ArrowRight');await page.waitForSelector('section.present iframe[data-ready]');
  let frame=await mounted(graphLab);await frame.waitForSelector('#step');assert.equal(await frame.locator('#step option').count(),17);
  const model=M.run(),steps=M.steps();
  const expected=(s,j,m,kind='legacy')=>s.id==='prior'?M.priors[j]:['predict','copy'].includes(s.id)?model.alpha[j]:s.id==='beta'?model.beta[j]:s.id==='xi'?model.xi[m]:s.id==='initial'?model.da.initial[j][m].values:s.id==='nu'?model.da.rounds[s.iteration-1].nu[j][m]:s.id==='phi'?model.da.rounds[s.iteration-1].phi[j][m]:s.id==='kappa'?model.da.kappa[j]:s.id==='iota'?model.da.iota[m]:s.id==='gamma'?model.gamma[j]:s.id==='zeta'?model.zeta[m]:kind==='legacy'?model.legacy[j]:model.newTargets[m];
  for(let index=0;index<steps.length;index++){
   const s=steps[index];await frame.locator('#step').selectOption(String(index));
   for(const [j,m] of [[0,0],[1,1],[0,1],[1,0]]){
    await frame.locator('#j').selectOption({value:String(j)});await frame.locator('#m').selectOption({value:String(m)});
    const values=await frame.locator('#vector strong').allTextContents();values.forEach((v,y)=>close(Number(v),expected(s,j,m)[y]));
    assert.deepEqual(await frame.locator('.active-path').evaluateAll(es=>es.map(e=>[e.dataset.from,e.dataset.to])),G.paths(s,j,m));
    if(['predict','beta','xi','initial','nu','phi','gamma','zeta'].includes(s.id))for(const entry of [0,1,2]){
     await frame.locator(`[data-entry="${entry}"]`).click();
     const terms=await frame.locator('.arithmetic tbody .term').allTextContents();const raw=Number(await frame.locator('.arithmetic tfoot .term').textContent());
     close(terms.reduce((sum,t)=>sum+Number(t),0),raw,.0003);
     if(!['initial','nu','phi'].includes(s.id))close(raw,expected(s,j,m)[entry]);
    }
   }
   await math(frame);
   const clipping=await frame.evaluate(()=>{const top=document.querySelector('.parameters').getBoundingClientRect().top;return ['#note','#vector','#beliefs'].filter(s=>!document.querySelector(s).hidden).map(s=>({selector:s,bottom:document.querySelector(s).getBoundingClientRect().bottom,limit:top})).filter(r=>r.bottom>r.limit+1);});
   if(clipping.length)overflow.push({step:index,clipping});
   await page.screenshot({path:`${out}/step-${String(index+1).padStart(2,'0')}-${s.id}.png`});
  }
  const existence=await frame.locator('tfoot td').allTextContents();close(+existence[2],1-model.legacy[1][0]);close(+existence[3],1-model.exact.legacy[1][0]);
  await frame.locator('[data-kind="new"]').click();(await frame.locator('#vector strong').allTextContents()).forEach((v,y)=>close(Number(v),model.newTargets[0][y]));
  await frame.locator('[data-candidate="3"]').click();assert.equal(await frame.locator('#m').inputValue(),'1');
  await frame.locator('[data-group="2"]').click();assert.equal(await frame.locator('#app').getAttribute('data-step'),'initial');
  await frame.locator('[data-node="psi01"]').click();assert.equal(await frame.locator('#j').inputValue(),'0');assert.equal(await frame.locator('#m').inputValue(),'1');
  await frame.locator('[data-node="psi10"]').focus();await page.keyboard.press('Enter');assert.equal(await frame.locator('#j').inputValue(),'1');assert.equal(await frame.locator('#m').inputValue(),'0');
  for(const key of ['z2','pD','birth'])for(const val of key==='z2'?['-0.2','1.2']:key==='pD'?['0.05','0.99']:['0','1']){await frame.locator('#'+key).fill(val);assert.equal(Number(await frame.locator('#'+key+'-value').textContent()),Number(val));}
  for(const iterations of [1,2,5,8,12]){await frame.locator('#iterations').selectOption(String(iterations));assert.equal(await frame.locator('#step option').count(),11+2*iterations);}
  await frame.locator('[data-group="4"]').click();assert.match(await frame.locator('#check').textContent(),/largest state error/);await math(frame);await page.screenshot({path:`${out}/extreme-beliefs.png`});
  await frame.locator('#reset').click();assert.equal(await frame.locator('#z2').inputValue(),'0.62');assert.equal(await frame.locator('#step').inputValue(),'0');assert.equal(await frame.locator('#iterations').inputValue(),'3');
  await frame.locator('#next').click();assert.equal(await frame.locator('#app').getAttribute('data-step'),'predict');await frame.locator('#prev').click();assert.equal(await frame.locator('#step').inputValue(),'0');
  await frame.locator('#play').click();await frame.waitForFunction(()=>document.querySelector('#step').value==='1');await frame.locator('#play').click();await page.waitForTimeout(2800);assert.equal(await frame.locator('#step').inputValue(),'1');
  await frame.locator('#z2').focus();const url=page.url();await page.keyboard.press('ArrowRight');assert.equal(page.url(),url);assert.equal(await frame.locator('#z2').inputValue(),'0.63');
  await page.keyboard.press('Escape');await page.waitForFunction(()=>document.activeElement.classList.contains('reveal'));
  await frame.locator('#pD').focus();await page.keyboard.press('PageUp');await page.waitForFunction(i=>document.querySelector('section.present .bento-slide')?.dataset.slideId==='schedule'&&location.hash==='#/'+i,schedule-1);await page.keyboard.press('PageDown');await page.waitForSelector('section.present iframe[data-ready]');
  frame=await mounted(graphLab);await frame.waitForSelector('#pD');await frame.locator('#pD').focus();await page.keyboard.press('PageDown');await page.waitForFunction(i=>document.querySelector('section.present .bento-slide')?.dataset.slideId==='beliefs'&&location.hash==='#/'+i,ids.indexOf('beliefs'));
  await navigate(schedule);await math(page);await page.emulateMedia({media:'print'});await page.waitForFunction(()=>[...document.querySelectorAll('#bento-print .math-tex')].every(e=>e.querySelector('mjx-container')));assert.equal(await page.locator('#bento-print .bp-page').count(),ids.length);assert.equal(await page.locator('section.present iframe').isVisible(),false);assert.equal(await page.locator('#bento-print img').count(),labs.length);assert.equal(await page.locator('#bento-print img').evaluateAll(imgs=>imgs.every(i=>i.complete&&i.naturalWidth)),true);await page.locator('#bento-print .bp-page').nth(schedule).screenshot({path:`${out}/print-fallback.png`});await page.emulateMedia({media:'screen'});
  await page.locator('.reveal').focus();await page.keyboard.press('o');await page.waitForTimeout(350);assert.ok(await page.locator('.reveal.overview').count());await page.screenshot({path:`${out}/overview.png`});await page.keyboard.press('o');
  await page.goto(base+'study.html');await page.waitForSelector('article .math-tex mjx-container');await math(page);assert.equal(await page.locator('article').count(),ids.length);assert.equal(await page.locator('article#graph').evaluate(e=>getComputedStyle(e).display),'block');assert.ok(await page.locator('article#graph .diagram').evaluate(e=>e.getBoundingClientRect().width>600));
  for(const viewport of [{width:1024,height:768},{width:390,height:844}]){
   const p=await browser.newPage({viewport});
   p.on('pageerror',e=>errors.push(e.message));p.on('console',m=>{if(m.type()==='error')errors.push(m.text());});
   for(const demo of ['scan','pair','exact']){
    await p.goto(base+'live/?demo='+demo);await p.waitForSelector('#next');
    for(let i=0;i<5;i++){
     if(i)await p.locator('#next').click();await math(p);
     assert.ok(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),'Horizontal overflow '+demo+' '+i);
     if(i===2)await p.screenshot({path:out+'/'+demo+'-'+viewport.width+'.png',fullPage:true});
    }
   }
   await p.goto(base+'live/');await p.waitForSelector('#next');await math(p);assert.ok(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));await p.locator('#step').selectOption('7');await math(p);await p.screenshot({path:`${out}/direct-${viewport.width}.png`,fullPage:true});await p.locator('[data-group="4"]').click();await p.locator('[data-kind="new"]').click();await math(p);assert.ok(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));await p.screenshot({path:`${out}/belief-${viewport.width}.png`,fullPage:true});await p.close();
  }
  const narrow=await browser.newPage({viewport:{width:1024,height:768}});await narrow.goto(base+'#/'+schedule);await narrow.waitForSelector('section.present iframe[data-ready]');await narrow.waitForTimeout(600);await narrow.screenshot({path:`${out}/narrow-deck.png`});await narrow.close();
  // Reveal switches to scrolling on portrait phones. Deep links above ten
  // must still mount the requested experiment at a usable size.
  for(const lab of labs){
   const phone=await browser.newPage({viewport:{width:390,height:844},isMobile:true,hasTouch:true});
   phone.on('pageerror',e=>errors.push(e.message));phone.on('console',m=>{if(m.type()==='error')errors.push(m.text());});
   await phone.goto(base+'#/'+lab.slideIndex);
   const live=phone.locator('section.present [data-experiment] iframe[data-ready]');
   await live.waitFor({timeout:10000});await phone.waitForFunction(i=>location.hash==='#/'+i,lab.slideIndex);
   // Let Reveal finish its opening transition and touch layout.
   await phone.waitForTimeout(1400);
   assert.ok((await live.boundingBox()).width>350);
   const labFrame=await (await live.elementHandle()).contentFrame();await math(labFrame);
   await phone.screenshot({path:out+'/portrait-start-'+lab.slide+'.png'});
   const button=await labFrame.locator('#next').boundingBox();
   await phone.touchscreen.tap(button.x+button.width/2,button.y+button.height/2);
   await labFrame.waitForSelector('#app[data-index="1"]',{timeout:3500});await math(labFrame);
   assert.equal(await labFrame.locator('#app').getAttribute('data-index'),'1');
   await phone.screenshot({path:out+'/portrait-'+lab.slide+'.png'});
   await phone.locator('#tracking-pager button').first().tap();
   await phone.waitForFunction(id=>document.querySelector('section.present .bento-slide')?.dataset.slideId===id,lab.introSlide);
   await phone.waitForSelector('section.present + .phone-note');
   assert.ok(await phone.locator('section.present + .phone-note').evaluate(e=>e.scrollWidth<=e.clientWidth));
   if(lab===labs.at(-1)){
    await phone.locator('#tracking-pager .contents').tap();
    await phone.locator('section.present + .phone-note a[href="#exact"]').tap();
    await phone.waitForFunction(()=>document.querySelector('section.present .bento-slide')?.dataset.slideId==='exact');
   }
   await phone.close();
  }
  console.log(JSON.stringify({slides:ids.length,labs:labs.length,steps:steps.length+15,errors,overflow,output:out},null,2));assert.deepEqual(errors,[]);assert.deepEqual(overflow,[]);
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exit(1);});
