/** Capture the initial embedded view for print, slide overview and offline
 * playback. Run from a checkout served on loopback. The only dependency is
 * Playwright with Chrome. No server, site CSS or live settings are modified. */
import {createRequire} from 'node:module';
import {mkdir, readFile, writeFile} from 'node:fs/promises';
const require = createRequire(import.meta.url);
const {chromium} = require(process.env.BAILIPING_PLAYWRIGHT_MODULE || 'playwright');
const server = process.env.RADIO_TEST_URL || 'http://127.0.0.1:8765';
const root = new URL('../../', import.meta.url);
const folders = ['mpc-detection-to-bounce-count-slides','snapshot-radio-slam','radio-cramer-rao-slides'];
const browser = await chromium.launch({channel:'chrome',headless:true});
try {
  for (const folder of folders) {
    const dir = new URL(folder+'/',root);
    const labs = JSON.parse(await readFile(new URL('live-demos.json',dir)));
    await mkdir(new URL('fallback',dir),{recursive:true});
    for (const lab of labs) {
      const {width,height} = lab.bounds;
      const page = await browser.newPage({viewport:{width,height},deviceScaleFactor:2,reducedMotion:'reduce'});
      const errors = [];
      page.on('pageerror',e=>errors.push(e));
      await page.goto(new URL(lab.src,server+'/'+folder+'/').href,{waitUntil:'networkidle'});
      await page.evaluate(async () => {
        await document.fonts.ready;
        await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
      });
      if (errors.length || !(await page.locator('body').innerText()).trim()) throw errors[0] || new Error('Empty lab '+lab.slide);
      const cdp = await page.context().newCDPSession(page);
      const {data} = await cdp.send('Page.captureScreenshot',{format:'webp',quality:94,clip:{x:0,y:0,width,height,scale:2}});
      const path = new URL('fallback/'+lab.slide+'.webp',dir);
      await writeFile(path,Buffer.from(data,'base64'));
      console.log(path.pathname);
      await page.close();
    }
  }
} finally {
  await browser.close();
}
