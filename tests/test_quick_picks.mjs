import assert from 'node:assert/strict';
import { withDashboard } from './browser_fixture.mjs';

await withDashboard('tests/serve_draft_2026_fixture.py', async (browser, port) => {
  const page = await browser.newPage({viewport:{width:390,height:844}});
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  const changes = [];
  page.on('request', request => {
    if (request.url().endsWith('/api/action')) changes.push(request.postDataJSON().action);
  });
  await page.goto('http://127.0.0.1:'+port+'/', {waitUntil:'networkidle'});
  const search = page.getByRole('searchbox', {name:'Find a player, team or position'});
  const filter = page.getByRole('combobox', {name:'Player list'});
  const first = page.locator('#board tr').first();
  const atPick = async pick => {
    await page.waitForFunction(n => document.querySelector('#current-pick').value===String(n) &&
      document.querySelector('#ready').getAttribute('aria-busy')==='false',pick);
  };
  const inside = async (locator, width) => {
    const box=await locator.boundingBox();
    assert.ok(box && box.x>=0 && box.x+box.width<=width+0.5 && box.y>=0 && box.y+box.height<=844,
      'clipped action at '+width+' '+JSON.stringify(box));
  };
  assert.equal(await page.locator('#analysis').getAttribute('open'),null);
  assert.equal(await page.locator('#board tr').count(),290);
  await page.locator('#set-slot').click();
  assert.equal(await page.evaluate(()=>document.activeElement.id),'draft-slot');
  await page.locator('#draft-slot').fill('2');
  await page.locator('#sync-clock').click();
  await page.locator('#settings-panel').waitFor({state:'hidden'});
  for(const width of [320,390,768,835,1024,1440]){
    await page.setViewportSize({width,height:844});
    assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth),width);
    for(const action of ['taken','mine','queue'])await inside(first.locator('[data-action='+action+']'),width);
    await inside(page.locator('#undo'),width);
    await inside(search,width);
    assert.ok(await page.locator('.table-wrap').evaluate(w=>w.scrollWidth <= w.clientWidth+1),
      'player table needs horizontal scrolling at '+width);
  }
  await page.setViewportSize({width:390,height:844});
  await page.locator('#settings-toggle').click();
  await page.locator('#snapshot').click();
  await page.locator('#status').filter({hasText:'Snapshot written to'}).waitFor();
  assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth),390,
    'The exported file path must wrap on phones');
  await page.locator('#settings-toggle').click();
  await filter.focus();
  await page.keyboard.press('Tab');
  assert.equal(await page.evaluate(()=>document.activeElement.className),'skip-results');
  await page.keyboard.press('Enter');
  assert.equal(await page.evaluate(()=>document.activeElement.id),'analysis-summary');
  await page.keyboard.press('Enter');
  assert.ok(await page.locator('#analysis').evaluate(el=>el.open));
  await page.keyboard.press('Enter');
  await page.keyboard.press('/');
  assert.equal(await search.evaluate(input=>input===document.activeElement),true);
  await search.fill('not a player');
  assert.ok(await page.locator('#no-matches').isVisible());
  await search.press('Enter');
  await search.fill('Alex Taylor');
  assert.equal(await page.locator('#board tr').count(),2);
  await search.press('Shift+Enter');
  assert.deepEqual(changes,[]);
  await search.press('Escape');
  assert.equal(await page.locator('#board tr').count(),290);
  await search.fill('NE');
  assert.equal(await page.locator('#board tr').count(),145);
  await search.fill('D/ST LA');
  assert.equal(await page.locator('#board tr').count(),10);
  const defense=Number(await first.getAttribute('data-player-id'));
  assert.ok(defense < 0);
  await first.getByRole('button',{name:/^Taken/}).click();
  await atPick(2);
  assert.equal(changes[0].player_id,defense);
  assert.equal(await search.inputValue(),'');
  await search.fill("renee o'neil");
  assert.equal(await page.locator('#board tr').count(),1);
  assert.match(await first.textContent(),/Renée O’Neil/);
  assert.ok(Number(await first.locator('.rank').textContent())>100);
  await search.press('Shift+Enter');
  await atPick(3);
  assert.equal(changes[1].disposition,'mine');
  assert.equal(await page.evaluate(()=>document.activeElement.id),'player-search');
  await filter.selectOption('mine');
  assert.equal(await page.locator('#board tr').count(),1);
  await first.getByRole('button',{name:/^Taken/}).click();
  await atPick(3);
  assert.equal(await page.locator('#roster-label').textContent(),'My roster (0)');
  await search.fill("renee oneil");
  await search.press('Enter');
  assert.equal(changes.length,3,'Enter cannot reclassify a recorded player');
  await search.fill('Alex Taylor TE');
  await search.press('Enter');
  await atPick(4);
  assert.equal(changes[3].disposition,'taken');
  await page.locator('#undo').click();
  await atPick(3);
  await filter.selectOption('available');
  assert.equal(await page.locator('#board tr').count(),288);
  const last = page.locator('#board tr').last();
  await last.locator('[data-action=taken]').click();
  await atPick(4);
  await inside(page.locator('#undo'),390);
  await inside(page.locator('#fit-name'),390);
  assert.equal(await page.evaluate(()=>document.activeElement.id),'player-search');
  await inside(search,390);
  assert.equal(await page.locator('#player-filter').inputValue(),'all');
  // A single available player in a filtered list is insufficient when input
  // normalizes to an empty query. Check the request boundary, not only the UI.
  await first.locator('[data-action=queue]').click();
  await page.locator('#queue-label').filter({hasText:'Queue (1)'}).waitFor();
  await filter.selectOption('queued');
  assert.equal(await page.locator('#board tr').count(),1);
  const beforeEmpty = changes.length;
  for (const key of ['Enter','Shift+Enter']) {
    await search.fill('-');
    await search.press(key);
    assert.equal(await page.locator('#ready').getAttribute('aria-busy'),'false',
      'empty search must never submit a queued player');
    assert.equal(changes.length,beforeEmpty,'empty search must never mark a queued player');
  }
  await search.press('Escape');
  const committed = await page.locator('#last-action').textContent();
  assert.match(committed, /#3/);
  await page.route('**/api/action',route=>route.fulfill({
    status:409, headers:{'X-FFBayes-Mode':'regular'}, json:{error:'Stale draft revision. Reload the board.'},
  }),{times:1});
  await page.locator('#board [data-owned=available]').last().locator('[data-action=mine]').click();
  await page.locator('#status').filter({hasText:'Stale draft revision'}).waitFor();
  assert.equal(await page.locator('#last-action').textContent(),'');
  assert.equal(await page.locator('#recommendation-panel').isVisible(),false);
  await inside(page.locator('#status'),390);
  const reload = page.getByRole('button',{name:'Reload saved draft'});
  await inside(reload,390);
  await reload.press('Enter');
  await atPick(4);
  assert.equal(await page.locator('#last-action').textContent(),'Recovered · '+committed);
  assert.equal(await page.evaluate(()=>document.activeElement.id),'player-search');
  assert.deepEqual(errors,[]);
});
