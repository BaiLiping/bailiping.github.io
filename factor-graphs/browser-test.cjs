// Run with Playwright available through NODE_PATH; output stays outside the site.
const {chromium}=require('playwright'),assert=require('node:assert/strict'),fs=require('node:fs');
const BP=require('./model.js');
const base=process.env.BP_BASE_URL||'http://127.0.0.1:8793/factor-graphs/';
const out=process.env.BP_QA_DIR||'/tmp/factor-graphs-qa';fs.mkdirSync(out,{recursive:true});
(async()=>{
 const browser=await chromium.launch({headless:true,...(process.env.BP_CHROMIUM?{executablePath:process.env.BP_CHROMIUM}:{})});
 const page=await browser.newPage({viewport:{width:1280,height:720}}),errors=[],overflow=[];
 page.on('pageerror',e=>errors.push(e.message));page.on('console',m=>{if(m.type()==='error')errors.push(m.text());});
 await page.goto(base);await page.waitForSelector('.reveal section.present .bento-slide');
 const ids=await page.evaluate(()=>JSON.parse(document.querySelector('#bento-doc').textContent).slides.map(s=>s.id));assert.equal(ids.length,20);
 const labs=await page.evaluate(()=>JSON.parse(document.querySelector('#bento-inline-live-map').textContent));
 assert.equal(labs.length,4);
 assert.match(await page.title(),/Factor Graphs/);
 const atSlide=id=>page.waitForFunction(value=>document.querySelector('section.present .bento-slide')?.dataset.slideId===value,id);
 const typeset=async target=>{await target.waitForFunction(()=>[...document.querySelectorAll('.math-tex')].every(e=>e.querySelector('mjx-container')));
  assert.equal(await target.locator('[data-mml-node="merror"]').count(),0);};
 const checkLab=async f=>{
  await typeset(f);
  const clipped=await f.evaluate(()=>[...document.querySelectorAll('.guide,.lab,.schedule-workspace,.status,.parameters,.example-grid')].filter(e=>e.scrollWidth>e.clientWidth+1||e.scrollHeight>e.clientHeight+1||e.getBoundingClientRect().bottom>innerHeight+1).map(e=>e.className));
  assert.deepEqual(clipped,[],f.url()+' content overflow: '+clipped);
 };
 async function mounted(demo){
  await page.waitForSelector(`section.present iframe[data-ready][src*="demo=${demo}&"]`);
  const f=page.frames().find(f=>f.url().includes('demo='+demo+'&'));
  await f.waitForSelector('.lab');await checkLab(f);return f;
 }
 async function navigate(i){await page.evaluate(n=>{location.hash='#/'+n;},i);await page.waitForFunction(id=>document.querySelector('section.present .bento-slide')?.dataset.slideId===id,ids[i]);await page.waitForTimeout(180);await page.waitForFunction(()=>[...document.querySelectorAll('section.present .math-tex')].every(e=>e.querySelector('mjx-container')));}
 for(let i=0;i<ids.length;i++){
  await navigate(i);
  if(ids[i].endsWith('-live'))await mounted(new URL(labs.find(l=>l.slideIndex===i).src,base).searchParams.get('demo'));
  const issues=await page.evaluate(()=>[...document.querySelectorAll('section.present .bento-el-text')].flatMap(e=>{const r=e.getBoundingClientRect(),child=e.firstElementChild,ir=child.getBoundingClientRect();return ir.bottom>r.bottom+3||ir.right>r.right+3?[{id:e.dataset.elId,extraBottom:ir.bottom-r.bottom,extraRight:ir.right-r.right}]:[]}));
  if(issues.length)overflow.push({slide:ids[i],issues});
  assert.equal(await page.locator('section.present [data-mml-node="merror"]').count(),0);
  await page.screenshot({path:`${out}/${String(i+1).padStart(2,'0')}-${ids[i]}.png`});
 }

 // Enter every pair from the intro. Controls own their keys, while Page Up
 // and Page Down belong to the presentation even from inside the lab.
 for(const lab of labs){
   const demo=new URL(lab.src,base).searchParams.get('demo');
   await navigate(lab.slideIndex-1);
   assert.equal(await page.locator('section.present iframe').count(),0);
   await page.locator('.reveal').focus();
   await page.keyboard.press('ArrowRight');await atSlide(lab.slide);
   const f=await mounted(demo);
   await f.locator('#next').click();
   assert.match(await f.locator('#phase-title').textContent(),/^2\//);
   await f.locator('#prev').click();assert.match(await f.locator('#phase-title').textContent(),/^1\//);
   await f.locator('#next').focus();await page.keyboard.press('Escape');
   await page.waitForFunction(()=>document.activeElement.classList.contains('reveal'));
   await f.locator('#next').focus();await page.keyboard.press('PageUp');await atSlide(lab.introSlide);
   await page.keyboard.press('PageDown');await atSlide(lab.slide);
   const fresh=await mounted(demo);
   assert.match(await fresh.locator('#phase-title').textContent(),/^1\//);
   await fresh.locator('#reset').focus();await page.keyboard.press('PageDown');await atSlide(ids[lab.slideIndex+1]);
 }
 await navigate(ids.indexOf('marginal-problem-live'));
 const lamp=await mounted('lamp');
 for(const [reading,pct] of [['unknown','42.9%'],['0','25.0%'],['1','66.7%']]){
   await lamp.locator(`[data-reading="${reading}"]`).click();
   for(let i=1;i<=4;i++){
     await lamp.locator(`[data-phase="${i}"]`).click();await checkLab(lamp);
   }
   assert.ok((await lamp.locator('h2').textContent()).includes(pct));
 }
 await page.screenshot({path:out+'/lamp-on.png'});
 await lamp.locator('#reset').click();assert.equal(await lamp.locator('[data-reading="unknown"]').getAttribute('aria-pressed'),'true');
 await navigate(ids.indexOf('beliefs-live'));
 const combine=await mounted('combine');
 for(const [i,entries] of [[1,['4','3']],[2,['12','15']],[3,['5.664','7.92']],[4,['5.664','7.92']]]){
   await combine.locator(`[data-phase="${i}"]`).click();await checkLab(combine);
   assert.deepEqual(await combine.locator('tfoot td').allTextContents(),entries);
 }
 assert.match(await combine.locator('#lamp-probability').textContent(),/58.3%/);
 await page.screenshot({path:out+'/combined.png'});
 await combine.locator('#next').click();await checkLab(combine);
 assert.equal(await combine.locator('.cases button').count(),32);
 for(const i of [0,1]){
   const values=await combine.locator('.cases').nth(i).locator('button').allTextContents();
   assert.equal(values.length,16);
   assert.ok(Math.abs(values.reduce((s,n)=>s+Number(n),0)-BP.run().raw.x3[i])<1e-10);
 }
 await page.screenshot({path:out+'/enumeration.png'});
 for(const row of BP.run().exact.rows){
   const bits=Object.values(row.x).join('');
   await combine.locator(`[data-setting="${bits}"]`).click();
   await checkLab(combine);
   assert.equal(await combine.locator('[data-setting][aria-pressed=true]').getAttribute('data-setting'),bits);
   const detail=await combine.locator('#case-detail .formula [data-latex]').getAttribute('data-latex');
   assert.equal(Number(detail.split('=').at(-1)),Number(row.weight.toFixed(6)));
 }
 await combine.locator('#sensor-mode').selectOption('conditional');
 for(let i=1;i<=5;i++){
   await combine.locator('[data-phase="'+i+'"]').click();await checkLab(combine);
   if(i===4)assert.match(await combine.locator('#lamp-probability').textContent(),/52.8%/);
 }
 assert.equal(await combine.locator('.cases button').count(),32);
 assert.match(await combine.locator('#case-detail .formula [data-latex]').getAttribute('data-latex'),/frac/);
 await page.screenshot({path:out+'/conditional.png'});
 await combine.locator('#reset').click();assert.equal(await combine.locator('#sensor-mode').inputValue(),'weights');
 await navigate(ids.indexOf('schedule'));assert.ok(!page.frames().some(f=>f.url().includes('embed=region')),'Intro must not mount a live frame');
 await page.keyboard.press('ArrowRight');await page.waitForSelector('iframe[src*="demo=schedule"]');
 let frame=await mounted('schedule');
 assert.equal(await frame.locator('#message').inputValue(),'A>x1');
 assert.match(await frame.locator('#phase-title').textContent(),/1\/5/);
 assert.equal(await frame.locator('.message-calculation tbody tr').count(),1);
 for(let phase=1;phase<=5;phase++){
  await frame.locator(`[data-phase="${phase}"]`).click();
  assert.equal(await frame.locator('.beliefs .pending').count(),[5,5,4,2,0][phase-1]);
  for(const m of BP.run().phases[phase-1]){
   await frame.locator('#message').selectOption(BP.key(m.from,m.to));const values=await frame.locator('#vector strong').allTextContents();
   values.forEach((v,i)=>assert.ok(Math.abs(Number(v)-m.values[i])<.00006));
   for(const output of [0,1]){
    await frame.locator(`[data-retained="${output}"]`).click();
    await checkLab(frame);const terms=await frame.locator('.message-calculation tbody .term').allTextContents();
    assert.equal(terms.length,m.terms[output].length);
    terms.forEach((v,i)=>assert.ok(Math.abs(Number(v)-m.terms[output][i].weight)<.00006));
    assert.ok(Math.abs(Number(await frame.locator('.message-calculation tfoot .term').textContent())-m.values[output])<.00006);
   }
  }
 }
 await frame.waitForFunction(()=>[...document.querySelectorAll('.math-tex')].every(e=>e.querySelector('mjx-container')));await page.screenshot({path:`${out}/schedule-step5.png`});
 for(const key of ['a','b','q'])for(const value of key==='q'?['0.5','0.99']:['0.05','0.95']){await frame.locator('#'+key).fill(value);assert.equal(Number(await frame.locator('#'+key+'-value').textContent()),Number(value));}
 assert.match(await frame.locator('#verification').textContent(),/32 configurations/);
 await frame.locator('#reset').click();await frame.locator('[data-phase="2"]').click();
 await frame.locator('[data-variable="x3"]').click();
 assert.match(await frame.locator('.belief-calculation caption').textContent(),/2 of 3/);
 assert.match(await frame.locator('#message-note').textContent(),/Partial belief/);
 assert.ok(Math.abs(Number((await frame.locator('#vector strong').allTextContents())[1])-15/27)<.00006);
 await frame.locator('[data-phase="3"]').click();
 assert.equal(await frame.locator('.belief-calculation tbody tr').count(),3);
 assert.match(await frame.locator('#message-note').textContent(),/Exact marginal/);
 assert.ok(Math.abs(Number((await frame.locator('#vector strong').allTextContents())[1])-7.92/13.584)<.00006);
 await frame.waitForFunction(()=>[...document.querySelectorAll('.math-tex')].every(e=>e.querySelector('mjx-container')));await page.screenshot({path:`${out}/schedule-belief.png`});
 await frame.locator('[data-view="message"]').click();await frame.locator('#message').selectOption('x3>C');
 assert.deepEqual(await frame.locator('#vector strong').allTextContents(),['12','15']);
 await frame.locator('#a').fill('0.95');await frame.locator('#q').fill('0.5');
 assert.deepEqual(await frame.locator('#vector strong').allTextContents(),['12','15']);
 await frame.locator('#reset').click();assert.equal(await frame.locator('#a').inputValue(),'0.3');assert.match(await frame.locator('#phase-title').textContent(),/1\/5/);
 await frame.locator('#play').click();await frame.waitForFunction(()=>document.querySelector('#phase-title').textContent.startsWith('2/5'));await frame.locator('#play').click();
 const paused=await frame.locator('#phase-title').textContent();await page.waitForTimeout(2000);assert.equal(await frame.locator('#phase-title').textContent(),paused);
 await frame.locator('#a').focus();const slideURL=page.url();await page.keyboard.press('ArrowRight');assert.equal(page.url(),slideURL);assert.equal(await frame.locator('#a').inputValue(),'0.31');
 await page.keyboard.press('Escape');await page.waitForFunction(()=>document.activeElement.classList.contains('reveal'));
 await frame.locator('#b').focus();await page.keyboard.press('PageUp');await page.waitForFunction(()=>document.querySelector('section.present .bento-slide')?.dataset.slideId==='schedule');
 await page.keyboard.press('PageDown');await page.waitForFunction(()=>document.querySelector('section.present .bento-slide')?.dataset.slideId==='schedule-live');
 frame=await mounted('schedule');await frame.locator('#a').focus();await page.keyboard.press('PageDown');await page.waitForFunction(()=>document.querySelector('section.present .bento-slide')?.dataset.slideId==='tree-exactness');
 await navigate(ids.indexOf('factor-message-live'));frame=await mounted('factor');
 assert.equal(await frame.locator('#terms tr').count(),4);
 for(const output of [0,1]){
   await frame.locator(`[data-output="${output}"]`).click();
   let subtotal=0;
   for(let i=1;i<=5;i++){
     await frame.locator(`[data-phase="${i}"]`).click();await checkLab(frame);
     if(i<=4)subtotal+=BP.run().messages['C>x3'].terms[output][i-1].weight;
     assert.ok(Math.abs(Number(await frame.locator('#term-sum .term').textContent())-subtotal)<1e-10);
   }
 }
 await frame.locator('#q').fill('0.5');assert.equal(await frame.locator('#term-sum .term').textContent(),'0.5');
 assert.deepEqual(await frame.locator('#factor-bars b').allTextContents(),['0.5','0.5']);
 await frame.locator('#reset').click();await frame.locator('[data-pair="2"]').click();await checkLab(frame);
 await page.screenshot({path:`${out}/factor-message.png`});
 for(const key of ['a','b','q'])for(const value of key==='q'?['0.5','0.99']:['0.05','0.95']){await frame.locator('#'+key).fill(value);await checkLab(frame);}
 // The shared print style reveals static fallbacks and hides the live frame.
 await page.waitForFunction(()=>[...document.querySelectorAll('#bento-print .math-tex')].every(e=>e.querySelector('mjx-container')));
 await page.emulateMedia({media:'print'});assert.equal(await page.locator('section.present iframe').isVisible(),false);assert.equal(await page.locator('#bento-print .bp-page').count(),ids.length);await page.locator('#bento-print .bp-page').nth(ids.indexOf('schedule-live')).screenshot({path:`${out}/print-schedule.png`});await page.locator('#bento-print .bp-page').nth(ids.indexOf('factor-message-live')).screenshot({path:`${out}/print-fallback.png`});await page.emulateMedia({media:'screen'});
 await page.locator('.reveal').focus();await page.keyboard.press('o');await page.waitForTimeout(400);assert.ok(await page.locator('.reveal.overview').count());await page.screenshot({path:`${out}/overview.png`});await page.keyboard.press('o');
 const narrow=await browser.newPage({viewport:{width:1024,height:768}});await narrow.goto(base+'#/'+ids.indexOf('schedule-live'));await narrow.waitForSelector('iframe[src*="demo=schedule"]');await narrow.waitForTimeout(500);await narrow.screenshot({path:`${out}/narrow-deck.png`});await narrow.close();
 await page.goto(base+'study.html');await typeset(page);await page.waitForSelector('article .math-tex mjx-container');assert.equal(await page.locator('article').count(),ids.length);assert.equal(await page.locator('[data-mml-node="merror"]').count(),0);
 for(const demo of ['lamp','factor','combine','schedule']){
  const mobile=await browser.newPage({viewport:{width:390,height:844}});await mobile.goto(base+'live/?demo='+demo);await mobile.waitForSelector('#next');await mobile.waitForFunction(()=>[...document.querySelectorAll('.math-tex')].every(e=>e.querySelector('mjx-container')));
  assert.ok(await mobile.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),'Mobile route must not overflow');
  if(await mobile.locator('#q').count())await mobile.locator('#q').fill('0.99');await mobile.locator('#next').click();await mobile.locator('#reset').click();await mobile.waitForFunction(()=>[...document.querySelectorAll('.math-tex')].every(e=>e.querySelector('mjx-container')));await mobile.screenshot({path:`${out}/mobile-${demo}.png`,fullPage:true});await mobile.close();
 }
 console.log(JSON.stringify({slides:ids.length,liveDemos:labs.length,overflow,errors,output:out},null,2));
 await browser.close();assert.deepEqual(errors,[]);assert.deepEqual(overflow,[]);
})().catch(e=>{console.error(e);process.exit(1);});
