'use strict';

// Run against the local site or pass a deployed article URL for the same checks.
const assert = require('node:assert/strict');
const {chromium} = require(process.env.PLAYWRIGHT_MODULE || 'playwright');
const article = process.argv[2] || 'http://127.0.0.1:8000/eo-derivation/';

async function check(browser, width, height) {
  const phone = width < 600;
  const page = await browser.newPage({viewport:{width,height}, isMobile:phone, hasTouch:phone});
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  const find = page.locator('#find');

  async function at(id, expectedWidth = width) {
    await page.waitForFunction(id => {
      const top = document.getElementById(id).getBoundingClientRect().top;
      const bar = document.querySelector('.mobile-bar').offsetHeight;
      return location.hash === '#' + id && top >= bar - 1 && top < innerHeight - 30 &&
        document.querySelector('.toc a[aria-current]')?.hash === location.hash &&
        !document.querySelector('.guide.open');
    }, id);
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), expectedWidth);
  }
  async function search(query) {
    if (phone) await page.locator('.search-button').tap();
    else await page.keyboard.press('/');
    assert(await find.evaluate(field => field === document.activeElement));
    await find.fill(query);
    await find.press('Enter');
  }

  await page.goto(article + '#grbp');
  await page.evaluate(() => MathJax.startup.promise.then(() => document.fonts.ready));
  await at('grbp');
  assert.equal(await page.locator('mjx-merror').count(), 0);
  assert.equal(await page.locator('.directory .entry').count(), 5);
  const wrapped = await page.locator('.badge').evaluateAll(labels => {
    const text = document.createRange();
    return labels.filter(label => {
      text.selectNodeContents(label);
      return text.getClientRects().length !== 1;
    }).map(label => label.textContent);
  });
  assert.deepEqual(wrapped, [], 'Model names should stay on one line');
  const broken = await page.evaluate(() => [...document.querySelectorAll('a[href^="#"]')]
    .map(a => a.hash.slice(1)).filter(id => !document.getElementById(id)));
  assert.deepEqual(broken, []);
  for (const [query, id] of [
    ['equation A.9','grbp-result'], ['GrBP graph','grbp-factor-graph'],
    ['S4 result','s4-result'], ['S1 scans','s1-scans']
  ]) {
    await search(query);
    await at(id);
  }
  assert(await page.locator('#s1-scans').evaluate(scans => scans.open));
  await page.goBack();
  await at('s4-result');
  if (phone) await page.locator('.contents-button').tap();
  await page.locator('.toc [href="#overview"]').click();
  await at('overview');
  await search('GrBP result slide');
  await page.locator('#grbp-final.active').waitFor();
  await page.locator(phone ? '[data-article]' : '.slide.active .slide-footer a').first().click();
  await page.waitForURL(article + '#grbp-result');
  await page.evaluate(() => MathJax.startup.promise.then(() => document.fonts.ready));
  await at('grbp-result');
  if (phone) {
    await page.setViewportSize({width:height, height:width});
    await at('grbp-result', height);
    await page.setViewportSize({width,height});
    await at('grbp-result');
  }
  assert.equal(page.context().pages().length, 1);
  assert.deepEqual(errors, []);
  await page.close();
  console.log('Navigation passed at ' + width + 'px');
}

(async () => {
  const browser = await chromium.launch({headless:true, executablePath:process.env.CHROME_BIN || '/usr/bin/google-chrome'});
  try {
    await check(browser, 1440, 900);
    await check(browser, 390, 844);
    await check(browser, 320, 680);
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
