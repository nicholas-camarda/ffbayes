import assert from 'node:assert/strict';
import { demoCommand, withDashboard } from './browser_fixture.mjs';

await withDashboard(demoCommand, async (browser, port) => {
  const page = await browser.newPage({viewport:{width:1060,height:760}});
  const url = 'http://127.0.0.1:'+port+'/';
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  await page.route('**/*', route => {
    if (route.request().url().startsWith(url)) return route.continue();
    errors.push('External request');
    return route.abort();
  });
  await page.addInitScript(() => localStorage.setItem('ffbayes-profile', 'untouched'));
  await page.goto(url, {waitUntil:'networkidle'});
  const fit = page.locator('#fit-name');
  assert.equal(await fit.textContent(), 'Ari Vale');
  const pick = async (name, action, number) => {
    await page.locator('#player-search').fill(name);
    await page.getByRole('button',{name:action+' · '+name}).click();
    await page.waitForFunction(n => document.querySelector('#current-pick').value===String(n) &&
      document.querySelector('#ready').getAttribute('aria-busy')==='false', number);
  };
  await pick('Ari Vale','Taken',2);
  assert.equal(await fit.textContent(),'Bo Birch');
  assert.equal(await page.locator('#next-pick-hero').textContent(),'Next pick 19');
  assert.equal(await page.locator('#wait-value').textContent(),'1%');
  async function capture(width, height) {
    assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth),width);
    if(process.env.DEMO_CAPTURES) await page.screenshot({
      path:process.env.DEMO_CAPTURES+'/'+width+'.png',clip:{x:0,y:0,width,height},
    });
  }
  await capture(1060,747);
  await page.setViewportSize({width:390,height:844});
  await pick('Bo Birch','Taken',3);
  await pick('Bo Birch','Mine',3);
  await page.locator('#last-action').filter({hasText:'#2 · Bo Birch · Mine'}).waitFor();
  assert.equal(await fit.textContent(),'Wes North');
  assert.equal(await page.locator('#wait-value').textContent(),'80%');
  await capture(390,797);
  assert.equal(await page.evaluate(()=>localStorage.getItem('ffbayes-profile')), 'untouched');
  await page.reload({waitUntil:'networkidle'});
  assert.equal(await page.locator('#current-pick').inputValue(),'3');
  await page.locator('#settings-toggle').click();
  await page.locator('#snapshot').click();
  await page.locator('#status').filter({hasText:'Snapshot written to'}).waitFor();
  assert.deepEqual(errors,[]);
});
