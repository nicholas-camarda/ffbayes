import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, readdirSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { chromium } from 'playwright';
import { demoCommand, withFixture } from './browser_fixture.mjs';

const shared = mkdtempSync(join(tmpdir(), 'ffbayes-mode-'));
const browser = await chromium.launch();
const saved = () => readFileSync(join(shared, readdirSync(shared).find(f=>f.endsWith('.json'))),'utf8');
const failures = [];
let port, url;
const regular = run => withFixture('tests/serve_draft_2026_fixture.py',run,10000,{
  FFBAYES_FIXTURE_SHARED:shared, FFBAYES_REUSE_PORT:String(port || 0),
});
const open = async () => {
  const page = await browser.newPage();
  await page.goto(url);
  await page.locator('#board tr').first().waitFor({timeout:5000});
  assert.equal(await page.locator('#league').inputValue(),'demo');
  return page;
};
async function click(page, selector) {
  const [response] = await Promise.all([
    page.waitForResponse(r => r.request().method()==='POST'),
    page.locator(selector).first().click(),
  ]);
  await page.waitForFunction(()=>document.querySelector('#ready').getAttribute('aria-busy')==='false');
  return response.status();
}
async function prepare() {
  const writer = await open();
  const stale = await open();
  assert.equal(await click(writer,'[data-action=taken]'),200);
  assert.equal(await click(stale,'#undo'),409);
  assert.ok(await stale.locator('#reopen').isVisible());
  const same = await open();
  assert.equal(await click(writer,'[data-action=mine]'),200);
  assert.equal(await click(same,'#undo'),409);
  assert.equal(await click(same,'#reopen'),200);
  assert.equal(await same.locator('#current-pick').inputValue(),'3');
  return {writer,stale,html:await (await writer.request.get(url)).text()};
}
async function checkSwitch({writer,stale,html}, label) {
  const board = async () => (await writer.request.post(url+'api/board',{data:{profile_id:'demo'}})).json();
  const before = await board();
  const initial = await browser.newPage();
  await initial.route(url,route=>route.fulfill({contentType:'text/html',body:html}),{times:1});
  await initial.goto(url);
  await initial.locator('#blocked:visible, #board tr').first().waitFor({timeout:5000});
  const action = await click(writer,'[data-action=taken]');
  if(await writer.locator('#reopen').isVisible()) await click(writer,'#reopen');
  const reopen = await click(stale,'#reopen');
  // On the broken build this undoes a pick belonging to the other mode.
  if(await stale.locator('#undo').isVisible()) await click(stale,'#undo');
  console.log(label,{action,reopen});
  if(action!==409 || reopen!==409) failures.push(label+' did not reject both requests');
  for(const [name,page] of Object.entries({initial,writer,stale})){
    if(!await page.locator('#blocked').isVisible() ||
       !/reload the page/i.test(await page.locator('#blocked').textContent()) ||
       await page.locator('#ready').isVisible() || await page.locator('#board tr').count()){
      failures.push(label+' accepted '+name);
    }
    await page.reload();
    await page.locator('#board tr').first().waitFor({timeout:5000});
    assert.equal(await page.locator('#league option:checked').textContent(),label);
    const pick=await page.locator('#current-pick').inputValue();
    if(pick!=='3') failures.push(label+' changed to pick '+pick);
  }
  const after = await board();
  if(JSON.stringify(before.runtime_state)!==JSON.stringify(after.runtime_state)) failures.push(label+' history changed');
  if(failures.length)return;
  // Even possession of a valid revision cannot authorize a wrong-mode browser.
  const opposite = before.input_mode==='demo'?'regular':'demo';
  for(const headers of [{'X-FFBayes-Mode':opposite},{Origin:url.slice(0,-1)}]){
    for(const [endpoint,fields] of [
      ['board',{current_pick:4}], ['action',{action:{type:'reset',confirm:true}}], ['snapshot',{}],
    ]){
      const response=await writer.request.post(url+'api/'+endpoint,{
        headers,data:{profile_id:'demo',revision:after.persistence.revision,...fields},
      });
      assert.equal(response.status(),409);
    }
  }
  assert.deepEqual((await board()).runtime_state,after.runtime_state);

  // A successful board with inconsistent mode metadata must also be discarded.
  await initial.route('**/api/board',async route=>{
    const response=await route.fetch();
    const data=await response.json();
    data.input_mode=opposite==='demo'?'demo':'offline';
    await route.fulfill({response,json:data});
  },{times:1});
  await initial.reload();
  await initial.locator('#blocked').filter({hasText:/reload the page/i}).waitFor({timeout:5000});
  assert.equal(await initial.locator('#board tr').count(),0);
}
try {
  let first, second, original;
  await regular(async p=>{
    port=p;
    url='http://127.0.0.1:'+p+'/';
    first=await prepare();
    original=saved();
  });
  await withFixture([...demoCommand,'--port',String(port)],async()=>{
    second=await prepare();
    await checkSwitch(first,'Synthetic demo');
  });
  await regular(async()=>{
    await checkSwitch(second,'Regular draft');
    if(saved()!==original) failures.push('Regular checkpoint bytes changed');
  });
  assert.deepEqual(failures,[]);
} finally {
  await browser.close();
  rmSync(shared,{recursive:true,force:true});
}
