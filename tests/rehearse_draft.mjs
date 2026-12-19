import assert from 'node:assert/strict';
import { withDashboard } from './browser_fixture.mjs';

// Ten teams, sixteen rounds, manager at two. Reserve a legal roster up front.
// Other teams take the highest remaining initial rank, except for a late-ranked opener.
function plannedPicks(rows) {
  const positions = ['QB','RB','WR','TE','WR','RB','RB','WR','DST','K','QB','RB','WR','TE','RB','WR'];
  const roster = new Map();
  const reserved = new Set();
  positions.forEach((position, index) => {
    const ownPick = index * 10 + (index % 2 === 0 ? 2 : 9);
    const player = rows.find(row => row.position === position && !reserved.has(row.espn_id));
    assert.ok(player, 'missing fixture position '+position);
    reserved.add(player.espn_id);
    roster.set(ownPick, player);
  });
  const others = rows.filter(row => !reserved.has(row.espn_id));
  others.unshift(others.pop());
  return Array.from({length:160}, (_,i) => {
    const pick = i + 1;
    const player = roster.get(pick) || others.shift();
    return { pick, player, disposition:roster.has(pick) ? 'mine' : 'taken' };
  });
}

for (const width of [1440,390]) {
  await withDashboard('tests/serve_draft_2026_fixture.py',async(browser,port)=>{
    const page = await browser.newPage({viewport:{width,height:width===390 ? 844 : 900}});
    const url = 'http://127.0.0.1:'+port+'/';
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    await page.goto(url,{waitUntil:'networkidle'});
    await page.locator('#set-slot').click();
    await page.locator('#draft-slot').fill('2');
    async function update(path, act) {
      const [response] = await Promise.all([page.waitForResponse(r=>r.url()===url+path), act()]);
      const payload = await response.json();
      assert.equal(response.status(), 200, payload.error);
      await page.waitForFunction(()=>document.querySelector('#ready').getAttribute('aria-busy')==='false');
      return payload;
    }
    const start = await update('api/board',()=>page.locator('#sync-clock').click());
    const order = plannedPicks(start.decision_table);
    assert.ok(order[0].player.board_rank > 100);
    const expected = [];
    const search = page.locator('#player-search');
    const elapsed = [];
    const began = performance.now();
    for (const {pick,player,disposition} of order) {
      const id = player.espn_id;
      const first = performance.now();
      await search.fill(player.name);
      const button = page.locator('#board tr[data-player-id="'+id+'"] button[data-action="'+disposition+'"]');
      const box = await button.boundingBox();
      assert.ok(box && box.x >= 0 && box.x + box.width <= width, 'Pick action clipped on pick '+pick);
      const payload = await update('api/action',()=>button.click());
      elapsed.push(performance.now()-first);
      expected.push({pick,player_id:id,disposition});
      assert.deepEqual(payload.runtime_state.actions, expected);
      assert.equal(payload.current_pick, pick+1);
      assert.equal(await search.inputValue(), '');
      if(pick===4) {
        const correct = async action => {
          await search.fill(player.name);
          const target = page.locator('#board tr[data-player-id="'+id+'"] button[data-action="'+action+'"]');
          return update('api/action',()=>target.click());
        };
        assert.equal((await correct('mine')).current_pick,5);
        assert.deepEqual((await correct('taken')).runtime_state.actions, expected);
      }
      if(pick===83){
        await page.reload({waitUntil:'networkidle'});
        assert.equal(await page.locator('#current-pick').inputValue(),'84');
      }
      if(pick%40===0)console.log(width, 'completed',pick,'picks in',Math.round((performance.now()-began)/1000),'s');
    }
    await page.locator('#current-pick-hero').filter({hasText:'Draft complete'}).waitFor();
    await page.locator('#settings-toggle').click();
    const snapshot = await update('api/snapshot',()=>page.locator('#snapshot').click());
    // Only read the file produced inside the disposable fixture directory.
    const {readFileSync}=await import('node:fs');
    const payload = JSON.parse(readFileSync(snapshot.path,'utf8'));
    assert.deepEqual(payload.runtime_state.actions, expected);
    const mine=expected.filter(r=>r.disposition==='mine').map(r=>r.player_id);
    assert.equal(mine.length,16);
    assert.deepEqual(new Set(payload.runtime_state.your_ids),new Set(mine));
    assert.equal(payload.runtime_state.taken_ids.length,144);
    assert.equal(payload.timing_status,'draft_complete');
    assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth),width);
    assert.deepEqual(errors,[]);
    const sorted = elapsed.toSorted((a,b)=>a-b);
    console.log(JSON.stringify({width,picks:160,medianMs:Math.round(sorted[79]),p95Ms:Math.round(sorted[151])}));
  });
}
