import assert from 'node:assert/strict';
import { withDashboard } from './browser_fixture.mjs';

await withDashboard('tests/serve_draft_2026_fixture.py', async (browser, port) => {
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
  const consoleErrors = [];
  page.on('console', (message) => { if (message.type() === 'error') consoleErrors.push(message.text()); });
  await page.goto(`http://127.0.0.1:${port}/`, { waitUntil: 'networkidle' });
  await page.locator('#ready').waitFor({ state: 'visible' });
  await page.locator('#analysis > summary').click();
  await page.locator('#settings-toggle').click();
  for (const panel of ['#recommendation-panel', '#timing-frontier', '#positional-cliffs', '#comparative-explainer', '#roster-panel', '#queue-panel', '#freshness-panel', '#provenance-details']) {
    await page.locator(panel).waitFor({ state: 'visible' });
  }
  assert.equal(await page.locator('#adp-summary').textContent(), '20 ADP values tied · 6/290 eligible each (2.1%)');
  if (await page.locator('#provenance-details').getAttribute('open') !== null) throw new Error('Technical provenance should be collapsed by default');
  if (await page.locator('#provenance').isVisible()) throw new Error('Raw provenance JSON should not be prominent by default');
  if ((await page.locator('#freshness').textContent()).includes('{')) throw new Error('Data health should be human-readable, not raw JSON');
  if (await page.locator('#frontier .frontier-row').count() < 1) throw new Error('Timing frontier visual rows are missing');
  if (await page.locator('#frontier .metric-track').count() < 3) throw new Error('Timing frontier metric bars are missing');
  if (await page.locator('#cliffs .cliff-card').count() < 1) throw new Error('Positional cliff visual cards are missing');
  if (await page.locator('#comparative .comparative-row').count() < 1) throw new Error('Market/model comparison visual rows are missing');
  if (await page.locator('#comparative .rank-marker').count() < 2) throw new Error('Market/model rank markers are missing');
  const comparativeBox = await page.locator('#comparative-explainer').boundingBox();
  const healthBox = await page.locator('#freshness-panel').boundingBox();
  if (!comparativeBox || !healthBox || healthBox.y <= comparativeBox.y) throw new Error('Data health should follow market/model comparison');
  const marketGuide = await page.locator('.market-guide').textContent();
  if (!marketGuide.includes('League-aware math') || !marketGuide.includes('ADP is the average draft position')) throw new Error('Novice market/model explanation is missing');
  if (!(await page.locator('.explain-callout').textContent()).includes('investigate')) throw new Error('Market/model action guidance is missing');

  await page.waitForFunction(() => document.querySelector('#status')?.textContent?.includes('Current pick 1'));
  await page.locator('#draft-slot').fill('2');
  await page.locator('#recalculate').click();
  await page.waitForFunction(() => document.querySelector('#status')?.textContent?.includes('Current pick 1') && document.querySelector('#status')?.textContent?.includes('next pick 2'));

  const firstId = await page.locator('#board tr').first().getAttribute('data-player-id');
  const recommendationBefore = await page.locator('#recommendation').textContent();
  const frontierBefore = await page.locator('#frontier').textContent();
  const cliffsBefore = await page.locator('#cliffs').textContent();
  await page.locator(`#board tr[data-player-id="${firstId}"] button[data-action="taken"]`).click();
  await page.waitForFunction(() => document.querySelector('#status')?.textContent?.includes('Current pick 2') && document.querySelector('#status')?.textContent?.includes('next pick 19'));
  await page.waitForFunction((id) => document.querySelector(`#board tr[data-player-id="${id}"]`)?.textContent?.includes('taken'), firstId);
  await page.reload({ waitUntil: 'networkidle' });
  await page.waitForFunction(() => document.querySelector('#status')?.textContent?.includes('Current pick 2') && document.querySelector('#status')?.textContent?.includes('next pick 19'));
  if (await page.locator('#draft-slot').inputValue() !== '2') throw new Error('Draft slot was not recovered after browser reload');
  if (!(await page.locator(`#board tr[data-player-id="${firstId}"]`).textContent()).includes('taken')) throw new Error('Recorded pick was not recovered after browser reload');
  const recommendationAfter = await page.locator('#recommendation').textContent();
  if (recommendationBefore === recommendationAfter) throw new Error('Recommendation panel did not recompute after a confirmed pick');
  if (frontierBefore === await page.locator('#frontier').textContent()) throw new Error('Timing frontier did not recompute');
  if (cliffsBefore === await page.locator('#cliffs').textContent()) throw new Error('Positional cliffs did not recompute');

  const secondId = await page.locator('#board tr').nth(1).getAttribute('data-player-id');
  await page.locator(`#board tr[data-player-id="${secondId}"] button[data-action="mine"]`).click();
  await page.waitForFunction(() => document.querySelector('#status')?.textContent?.includes('Current pick 3'));
  await page.waitForFunction((id) => document.querySelector(`#board tr[data-player-id="${id}"]`)?.textContent?.includes('mine'), secondId);
  if (!(await page.locator('#recommendation').textContent()).includes('Roster utility')) throw new Error('Roster-aware recommendation evidence is missing');

  const thirdId = await page.locator('#board tr').nth(2).getAttribute('data-player-id');
  await page.locator(`#board tr[data-player-id="${thirdId}"] button[data-action="queue"]`).click();
  await page.waitForFunction(() => document.querySelector('#status')?.textContent?.includes('Current pick 3'));
  await page.waitForFunction((id) => document.querySelector(`#board tr[data-player-id="${id}"]`)?.textContent?.includes('queued'), thirdId);

  await page.locator('#undo').click();
  await page.waitForFunction(() => document.querySelector('#status')?.textContent?.includes('Current pick 2'));
  await page.waitForFunction((id) => !document.querySelector(`#board tr[data-player-id="${id}"]`)?.textContent?.includes('mine'), secondId);

  await page.locator('#league').selectOption('family');
  await page.waitForTimeout(100);
  await page.waitForFunction(() => document.querySelector('#status')?.textContent?.includes('Current pick 1'));
  if (await page.locator('#draft-slot').inputValue() !== '') throw new Error('League state leaked draft slot across profiles');
  await page.waitForFunction((id) => !document.querySelector(`#board tr[data-player-id="${id}"]`)?.textContent?.includes('taken'), firstId);
  await page.reload({ waitUntil: 'networkidle' });
  await page.waitForFunction(() => document.querySelector('#status')?.textContent?.includes('Current pick 1'));
  if (await page.locator('#league').inputValue() !== 'family') throw new Error('Selected league was not preserved after browser reload');

  consoleErrors.length = 0;
  await page.locator('#settings-toggle').click();
  await page.locator('#draft-slot').fill('0');
  await page.locator('#recalculate').click();
  await page.waitForFunction(() => document.querySelector('#status')?.textContent?.includes('draft_slot'));

  consoleErrors.length = 0;
  await page.locator('#draft-slot').fill('9');
  await page.locator('#current-pick').fill('9');
  await page.locator('#recalculate').click();
  await page.waitForFunction(() => document.querySelector('#status')?.textContent?.includes('Current pick 9'));
  const correctedId = await page.locator('#board tr').first().getAttribute('data-player-id');
  await page.locator(`#board tr[data-player-id="${correctedId}"] button[data-action="taken"]`).click();
  await page.waitForFunction(() => document.querySelector('#status')?.textContent?.includes('Current pick 10'));
  await page.locator('#settings-toggle').click();
  await page.locator('#snapshot').click();
  await page.waitForFunction(() => document.querySelector('#status')?.textContent?.includes('Snapshot written'));
  page.once('dialog', (dialog) => dialog.accept());
  await page.locator('#new-draft').click();
  await page.waitForFunction(() => document.querySelector('#status')?.textContent?.includes('Current pick 1') && document.querySelector('#status')?.textContent?.includes('prior state archived'));
  if (await page.locator('#draft-slot').inputValue() !== '9') throw new Error('Reset did not preserve the selected draft slot');

  // Two tabs start from the same state. A late undo must not remove a newer pick.
  const missing = await page.request.post(new URL('/api/action', page.url()).href, {
    data: {profile_id: 'family', action: {type: 'undo'}},
  });
  if (missing.status() !== 400 || !(await missing.json()).error.includes('revision')) throw new Error('Unversioned browser write accepted');
  const other = await browser.newPage();
  await other.goto(page.url(), { waitUntil: 'networkidle' });
  await other.locator('#league').selectOption('family');
  await other.waitForFunction(() => document.querySelector('#draft-slot').value === '9');
  const current = page.locator('#current-pick');
  await current.fill('152');
  await page.locator('#sync-clock').click();
  await page.waitForFunction(() => document.querySelector('#next-pick-hero').textContent === 'Your last turn');
  if ((await page.locator('#board').textContent()).includes('slot required')) throw new Error('Known slot shown as missing');
  const target = page.locator('#board tr').first().locator('button[data-action="mine"]');
  await target.evaluate(button => { button.click(); button.click(); });
  await page.waitForFunction(() => document.querySelector('#current-pick').value === '153');
  if (await page.locator('#next-pick-hero').textContent() !== 'No later pick') throw new Error('Final turn was mislabelled');
  await other.locator('#undo').click();
  await other.locator('#status').filter({hasText: 'Reload'}).waitFor();
  await other.reload({waitUntil: 'networkidle'});
  if (await other.locator('#current-pick').inputValue() !== '153') throw new Error('Stale undo consumed a pick');
  await other.locator('#settings-toggle').click();
  await other.locator('#current-pick').fill('152');
  await other.locator('#sync-clock').click();
  await other.locator('#status').filter({hasText: 'Undo last pick'}).waitFor();
  if (await other.locator('#current-pick').inputValue() !== '153') throw new Error('Rejected rewind changed the visible pick');
  await other.close();

  await page.locator('#settings-toggle').click();
  await current.fill('160');
  await page.locator('#sync-clock').click();
  await page.locator('#status').filter({hasText: 'Current pick 160'}).waitFor();
  await page.locator('#board button[data-action="taken"]:enabled').nth(1).click();
  await page.locator('#current-pick-hero').filter({hasText: 'Draft complete'}).waitFor();
  if (!(await page.locator('#recommendation').textContent()).includes('Draft complete')) throw new Error('Completed draft still recommends a player');
  if (await page.locator('#board button[data-action="taken"]:disabled').count() < 1) throw new Error('Complete draft permits a new pick');
  await page.locator('#undo').click();
  await page.locator('#status').filter({hasText: 'Current pick 160'}).waitFor();

  if (consoleErrors.length) throw new Error(`Browser console errors: ${consoleErrors.join('; ')}`);
  // A blocked league must never display or reset the previously visible board.
  await page.locator('#league').selectOption('recovery');
  await page.locator('#status').filter({hasText: 'unreadable'}).waitFor();
  for (const panel of ['#recommendation-panel', '#roster-panel', '#board-panel', '#timing-frontier', '#freshness-panel', '#current-pick-hero']) {
    if (await page.locator(panel).isVisible()) throw new Error('Previous league still visible in blocked state: '+panel);
  }
  if (await current.inputValue() !== '' || await page.locator('#draft-slot').inputValue() !== '') throw new Error('Previous league clock still visible');
  if (await page.locator('#undo').isEnabled() || await page.locator('#snapshot').isEnabled()) throw new Error('Blocked draft accepts actions');
  let confirmation;
  page.once('dialog', async dialog => { confirmation = dialog.message(); await dialog.dismiss(); });
  await page.locator('#new-draft').click();
  if (!confirmation?.includes('recovery')) throw new Error('Reset prompt must identify the selected league');
  await page.locator('#league').selectOption('family');
  await page.locator('#status').filter({hasText: 'Current pick 160'}).waitFor();
  if (!await page.locator('#roster-panel').isVisible() || !await page.locator('#undo').isEnabled()) throw new Error('Healthy league did not recover');
  await page.locator('#league').selectOption('recovery');
  await page.locator('#status').filter({hasText: 'unreadable'}).waitFor();
  page.once('dialog', dialog => dialog.accept());
  await page.locator('#new-draft').click();
  await page.locator('#status').filter({hasText: 'prior state archived'}).waitFor();
  if (await current.inputValue() !== '1' || !await page.locator('#board-panel').isVisible()) throw new Error('Confirmed reset did not reopen this league');

  console.log('2026 interactive dashboard browser smoke passed');
});

await withDashboard('tests/serve_draft_2026_fixture.py', async (browser, port) => {
  const page = await browser.newPage({ viewport: { width: 390, height: 844 } });
  const base = `http://127.0.0.1:${port}`;
  await page.goto(base);
  await page.locator('#preview-note').filter({hasText: 'Read-only preview'}).waitFor();
  await page.locator('#board tr').first().waitFor();
  await page.locator('#settings-toggle').click();
  for (const id of ['draft-slot', 'current-pick', 'sync-clock', 'recalculate', 'undo', 'snapshot', 'new-draft']) {
    if (!(await page.locator('#' + id).isDisabled())) throw new Error('Preview write control enabled: ' + id);
  }
  if (await page.locator('#board button:enabled').count()) throw new Error('Preview player action enabled');
  const requests = [];
  page.on('request', request => requests.push(new URL(request.url()).pathname));
  const search = page.locator('#player-search');
  await search.fill('WR 1');
  await search.press('Enter');
  await search.press('Shift+Enter');
  await page.locator('#league').selectOption('family');
  await page.locator('#league-settings').filter({hasText: 'Second league'}).waitFor();
  await page.locator('#board tr').first().waitFor();
  if (await page.evaluate(() => localStorage.getItem('ffbayes-profile')) !== null) {
    throw new Error('Preview stored the selected league');
  }
  if (requests.some(path => path === '/api/action' || path === '/api/snapshot')) throw new Error('Preview triggered a write request');
  for (const [path, extra] of [
    ['/api/board', {draft_slot: 1}],
    ['/api/action', {action: {type: 'record', player_id: 1000, disposition: 'mine'}}],
    ['/api/snapshot', {}],
  ]) {
    const response = await page.request.post(base + path, {
      data: {profile_id: 'family', revision: 'new', ...extra},
    });
    if (response.status() !== 400 || !(await response.json()).error.includes('Read-only preview')) {
      throw new Error('Preview API accepted a write attempt: ' + path);
    }
  }
  console.log('2026 read-only dashboard preview passed');
}, { FFBAYES_FIXTURE_PREVIEW: '1' });

await withDashboard('tests/serve_draft_2026_fixture.py', async (browser, port) => {
  for (const [width, slot, pick, league] of [[1440, 10, 10, 'bill'], [390, 1, 20, 'family']]) {
    const page = await browser.newPage({ viewport: { width, height: 844 } });
    await page.goto(`http://127.0.0.1:${port}/`, { waitUntil: 'networkidle' });
    await page.locator('#settings-toggle').click();
    if (league === 'family') {
      await page.locator('#league').selectOption(league);
      await page.waitForLoadState('networkidle');
    }
    await page.locator('#draft-slot').fill(String(slot));
    await page.locator('#current-pick').fill(String(pick - 1));
    await page.locator('#recalculate').click();
    await page.locator('#status').filter({hasText: 'next pick ' + pick}).waitFor();
    const wait = page.locator('#wait-value');
    assert.match(await wait.innerText(), /%/);
    await page.locator('#board button[data-action="taken"]').first().click();
    await wait.filter({hasText: 'Back-to-back picks'}).waitFor();
    await page.locator('#analysis > summary').click();
    await page.locator('#alternatives > summary').click();
    for (const selector of ['#wait-panel', '#frontier', '#board']) {
      const content = await page.locator(selector).innerText();
      assert.match(content, /Back-to-back picks/);
      assert.doesNotMatch(content, /%|Unavailable|No later estimate|Draft now|Can wait|back_to_back/i);
    }
    assert.doesNotMatch(await page.locator('#board tr[data-owned="taken"]').first().innerText(), /Back-to-back/);
    assert.equal(await page.locator('#frontier .survival').count(), 0);
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), width);
    await page.locator('#board tr[data-owned="available"] button[data-action="mine"]:enabled').first().click();
    await page.locator('#status').filter({hasText: 'Current pick ' + (pick + 1)}).waitFor();
    assert.match(await wait.innerText(), /%/);
    assert.doesNotMatch(await page.locator('#board').innerText(), /Back-to-back/);
    await page.close();
  }
});


await withDashboard('tests/serve_draft_2026_fixture.py', async (browser, port) => {
  const page = await browser.newPage();
  await page.goto(`http://127.0.0.1:${port}/`, {waitUntil: 'networkidle'});
  await page.locator('#analysis > summary').click();
  for (const width of [1440, 390]) {
    await page.setViewportSize({width, height: 844});
    const summary = page.locator('#adp-summary');
    assert.equal(await summary.textContent(), 'Most frequent ADP 10.5 · 289/290 eligible (99.7%)');
    assert.equal(await summary.isVisible(), true);
    assert.equal(await summary.evaluate(el => el.scrollWidth <= el.clientWidth), true);
    assert.match(await page.locator('#freshness-metrics').textContent(), /100%/);
    if (process.env.HEALTH_CAPTURES) await page.locator('#freshness-panel').screenshot({
      path: `${process.env.HEALTH_CAPTURES}/health-${width}.png`,
    });
  }
}, { FFBAYES_FIXTURE_ONE_OUTLIER: '1' });
