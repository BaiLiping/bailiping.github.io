// Exercise the canonical Bento runtime and shared numerical models in Chromium.
const {chromium}=require('playwright'),http=require('node:http'),fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const root=path.resolve(__dirname,'..','..');
const qa=process.env.KALMAN_QA_DIR || path.join(root,'kalman-qa');
fs.mkdirSync(qa,{recursive:true});
// Preserve the generated preview for independent inspection even after failure.
for(const folder of ['kalman-filter-derivations','assets','mpc-detection-to-bounce-count-slides/assets/vendor'])fs.cpSync(path.join(root,folder),path.join(qa,'preview',folder),{recursive:true});
const server=http.createServer((req,res)=>{let f=path.resolve(root,'.'+decodeURIComponent(new URL(req.url,'http://local').pathname));if(!f.startsWith(root+path.sep)){res.writeHead(403);return res.end();}if(fs.existsSync(f)&&fs.statSync(f).isDirectory())f=path.join(f,'index.html');if(!fs.existsSync(f)){res.writeHead(404);return res.end();}res.writeHead(200,{'Content-Type':{'.html':'text/html','.js':'text/javascript','.mjs':'text/javascript','.css':'text/css','.json':'application/json','.svg':'image/svg+xml'}[path.extname(f)]||'application/octet-stream'});fs.createReadStream(f).pipe(res);});
(async()=>{await new Promise(resolve=>server.listen(8092,'127.0.0.1',resolve));const browser=await chromium.launch({headless:true,channel:process.env.PLAYWRIGHT_CHANNEL});let current;const messages=[];try{
 // Capture print figures from exactly the same deterministic renderers as the frames.
 for(const demo of ['tracking','scalar','geometry']){
  const track=demo==='tracking';
  const page=current=await browser.newPage({viewport:track?{width:1136,height:475}:{width:1132,height:494},deviceScaleFactor:2});
  await page.goto('http://127.0.0.1:8092/kalman-filter-derivations/live/?demo='+demo+'&embed=region');
  await page.waitForSelector(track?'#trajectory svg':'.canvas-card canvas');
  await page.waitForFunction(()=>window.MathJax?.tex2svgPromise && !document.querySelector('.math-tex:not([data-math-rendered])'));
  const directory=process.env.KALMAN_UPDATE_FALLBACKS==='1'?path.join(__dirname,'..','fallback'):qa;
  fs.mkdirSync(directory,{recursive:true});
  const image={path:path.join(directory,demo+'.png')};
  if(track)await page.screenshot(image);
  else await page.locator('.canvas-card').screenshot(image);
  await page.close();
  current=null;
 }
 for(const mode of ['bayes','mse','wls','kl','graphs']){
  const p=current=await browser.newPage({viewport:{width:1132,height:492},deviceScaleFactor:2}),errors=[];p.on('pageerror',e=>{errors.push(e.message);console.log('PAGEERROR',mode,e.message);});p.on('console',m=>{if(m.type()==='error'){messages.push(m.text());console.log('CONSOLE',mode,m.text());}});
  const response=await p.goto(`http://127.0.0.1:8092/kalman-filter-derivations/live/families.html?demo=${mode}&embed=region`);assert.equal(response.status(),200);
  await p.waitForFunction(()=>window.KalmanFamilyLab);
  await p.evaluate(()=>document.fonts.ready);
  const target=process.env.KALMAN_UPDATE_FALLBACKS==='1'?path.join(__dirname,'..','fallback',mode+'.png'):path.join(qa,mode+'-initial.png');
  await p.screenshot({path:target});
  console.log('STARTUP',mode,JSON.stringify(await p.evaluate(()=>({ready:document.readyState,api:typeof KalmanFamilies,lab:typeof KalmanFamilyLab,body:document.body.innerText.slice(0,500),scripts:[...document.scripts].map(s=>s.src)}))));
  await p.waitForFunction(()=>window.KalmanFamilyLab,undefined,{timeout:5000});
  if(mode==='mse'){await p.selectOption('#shape','two-point');assert.equal(await p.evaluate(()=>KalmanFamilyLab.getResult().bayesRisk),0);await p.click('[data-action="optimum"]');assert.ok(Math.abs(await p.evaluate(()=>KalmanFamilyLab.getResult().cross))<1e-10);}
  if(mode==='wls'){
   assert.equal(await p.inputValue('#R'),'0.5625');
   assert.equal(await p.textContent('#out-R'),'0.5625');
   await p.click('[data-action="newton"]');assert.ok(Math.abs(await p.evaluate(()=>KalmanFamilyLab.getResult().gradient))<1e-10);
   assert.ok(Math.abs(Number(await p.inputValue('#x'))-1.3216981132075472)<1e-10);
  }
  if(mode==='kl'){await p.click('[data-action="mean"]');assert.ok(await p.evaluate(()=>KalmanFamilyLab.getResult().gap)>.1);await p.click('[data-action="posterior"]');assert.ok(Math.abs(await p.evaluate(()=>KalmanFamilyLab.getResult().gap))<1e-10);}
  if(mode==='graphs'){await p.click('[data-action="all"]');assert.equal(await p.evaluate(()=>KalmanFamilyLab.getResult().active.length),1);}
  assert.deepEqual(errors,[],mode);const sizes=await p.evaluate(()=>({width:document.documentElement.scrollWidth,viewport:innerWidth,panels:[...document.querySelectorAll('aside,.stage')].map(e=>({height:e.clientHeight,scroll:e.scrollHeight}))}));assert.ok(sizes.width<=sizes.viewport);assert.ok(sizes.panels.every(p=>p.scroll<=p.height+1));console.log('LAB',mode,JSON.stringify(sizes));
  await p.screenshot({path:path.join(qa,`${mode}.png`)});await p.click('[data-action="reset"]');await p.close();current=null;
 }
 const precision=current=await browser.newPage({viewport:{width:1132,height:494}});
 await precision.goto('http://127.0.0.1:8092/kalman-filter-derivations/live/?demo=equivalence&embed=region');
 await precision.locator('#eq-stress').click();
 assert.equal(await precision.inputValue('#eq-condition'),'7');
 assert.equal(await precision.inputValue('#eq-digits'),'6');
 await precision.waitForFunction(()=>document.querySelector('#status').textContent.includes('separate'));
 assert.ok(await precision.locator('.control-panel').evaluate(e=>e.scrollHeight<=e.clientHeight+1));
 await precision.locator('#eq-reset').click();
 assert.equal(await precision.inputValue('#eq-digits'),'16');
 await precision.close();current=null;
 const p=current=await browser.newPage({viewport:{width:1440,height:900}}),errors=[];p.on('pageerror',e=>{errors.push(e.message);console.log('DECKERROR',e.message);});
 await p.goto('http://127.0.0.1:8092/kalman-filter-derivations/#family-comparison');await p.waitForFunction(()=>location.hash==='#/1');
 assert.equal(await p.evaluate(()=>JSON.parse(document.getElementById('bento-doc').textContent).slides.length),35);
 await p.waitForFunction(()=>window.MathJax&&MathJax.startup&&MathJax.startup.promise);await p.evaluate(()=>MathJax.startup.promise);
 const math=await p.evaluate(async()=>{const doc=JSON.parse(document.getElementById('bento-doc').textContent),errors=[];let count=0;for(const slide of doc.slides)for(const el of slide.elements){if(!el.html)continue;const node=document.createElement('div');node.innerHTML=el.html;for(const span of node.querySelectorAll('.math-tex')){const text=span.textContent.trim(),source=text.slice(2,-2);const svg=await MathJax.tex2svgPromise(source,{display:span.classList.contains('math-display')});count++;if(svg.querySelector('[data-mml-node="merror"]'))errors.push({slide:slide.id,element:el.id,source,error:svg.textContent});}}return{count,errors};});
 assert.deepEqual(math.errors,[]);console.log('MATHJAX',JSON.stringify(math));
 for(const id of ['overview','family-comparison','group-bayes','group-mse','group-wls','group-kl','group-graphs','group-numerical']){
  await p.evaluate(id=>{location.hash='#'+id;},id);await p.waitForTimeout(650);await p.screenshot({path:path.join(qa,`${id}.png`)});
 }
 await p.goto('http://127.0.0.1:8092/kalman-filter-derivations/#bayes-lab');await p.waitForFunction(()=>location.hash==='#/6');
 const bayes=p.frameLocator('iframe[src*="families.html?demo=bayes"][data-ready="true"]');
 await bayes.locator('#shape').waitFor();
 await bayes.locator('#shape').selectOption('gaussian');
 assert.match(await bayes.locator('#explain').textContent(),/coincide/);
 assert.deepEqual(errors,[]);await p.screenshot({path:path.join(qa,'embedded.png')});await p.close();current=null;
 for(const width of [1280,390]){
  const page=current=await browser.newPage({viewport:{width,height:width===390?844:720},isMobile:width===390,hasTouch:width===390});
  page.on('pageerror',err=>errors.push(err.message));
  await page.goto('http://127.0.0.1:8092/kalman-filter-derivations/#tracking-live');
  const embed=page.frameLocator('iframe[src*="demo=tracking"]');
  const result=embed.locator('#track-numbers');
  await result.waitFor();
  assert.match(await result.innerText(),/65.4%/);
  await embed.locator('#previous').click();
  assert.match(await result.innerText(),/Missing/);
  assert.match(await result.innerText(),/Update skipped/);
  await embed.locator('#next').click();
  await embed.locator('#outage').uncheck();
  assert.match(await result.innerText(),/44.6%/);
  await embed.locator('#track-reset').click();
  await embed.locator('#step').press('Home');
  assert.match(await result.innerText(),/50.0%/);
  assert.match(await result.innerText(),/11.00 cm/);
  await embed.locator('#track-reset').click();
  await page.screenshot({path:path.join(qa,'tracking-'+width+'.png')});
  if(width===1280){
   await embed.locator('#Q').press('Escape');
   await page.waitForFunction(()=>document.activeElement?.classList.contains('reveal'));
   await embed.locator('#step').press('PageUp');
   await page.waitForSelector('section.present [data-slide-id="tracking"]');
   assert.equal(await page.locator('iframe[src]').count(),0);
  }else{
   // The scalar fallback is taller than the phone viewport. The lab must
   // become ready without scrolling past that fallback first.
   await page.goto('about:blank');
   await page.goto('http://127.0.0.1:8092/kalman-filter-derivations/#/3');
   await page.waitForSelector('section.present iframe[data-ready="true"]',{timeout:6000});
   await page.frameLocator('section.present iframe').locator('#scalar-swap').click();
   assert.match(await page.frameLocator('section.present iframe').locator('#scalar-gain').innerText(),/0.23585/);
   await page.locator('#kalman-navigation button[value="overview"]').click();
   await page.waitForFunction(()=>document.querySelector('.reveal-scroll').scrollTop===0);
  }
  await page.close();
  current=null;
 }
 assert.deepEqual(errors,[]);
 console.log('Canonical deck, 35 slides, named routes, MathJax and inline mounting passed.');
}catch(e){if(current&&!current.isClosed()){await current.screenshot({path:path.join(qa,'failure.png')});fs.writeFileSync(path.join(qa,'failure.html'),await current.content());}throw e;}finally{fs.writeFileSync(path.join(qa,'console.json'),JSON.stringify(messages,null,2));await browser.close();server.close();}})().catch(e=>{console.error(e);server.close();process.exitCode=1;});
