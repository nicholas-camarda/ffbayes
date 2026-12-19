import assert from 'node:assert/strict';
import { mkdtempSync, readdirSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { withDashboard, withFixture } from './browser_fixture.mjs';

const script = 'tests/serve_draft_2026_fixture.py';
const shared = mkdtempSync(join(tmpdir(), 'ffbayes-shared-'));
const env = { FFBAYES_FIXTURE_SHARED: shared };
const read = path => readFileSync(join(shared, path), 'utf8');
const saves = () => readdirSync(shared).filter(name => name.endsWith('.json'));
const url = port => 'http://127.0.0.1:' + port;
try {
  await withDashboard(script, async (browser, port) => {
    await withFixture(script, async secondPort => {
      const first = await browser.newPage();
      const second = await browser.newPage();
      await first.goto(url(port), {waitUntil:'networkidle'});
      await second.goto(url(secondPort), {waitUntil:'networkidle'});
      const fit = await first.locator('#fit-name').innerText();
      const row = first.locator('#board tr').filter({hasText:fit}).first();
      await row.locator('[data-action="taken"]').click();
      await first.locator('#current-pick-hero').filter({hasText:'Pick 2'}).waitFor();
      const [bill] = saves();
      const original = read(bill);
      assert.equal(JSON.parse(original).profile_id, 'bill');
      await second.locator('#undo').click();
      await second.locator('#status').filter({hasText:'another dashboard session'}).waitFor();
      assert.equal(await second.locator('#recommendation-panel').isVisible(), false);
      assert.equal(await second.locator('#board tr').count(), 0);
      assert.equal(await second.locator('#new-draft').isDisabled(), true);
      await second.reload({waitUntil:'networkidle'});
      assert.equal(await second.locator('#recommendation-panel').isVisible(), false);
      const reopen = second.getByRole('button', {name:'Reload saved draft'});
      assert.equal(await reopen.evaluate(el => el === document.activeElement), true);
      await reopen.press('Enter');
      await second.locator('#current-pick-hero').filter({hasText:'Pick 2'}).waitFor();
      assert.notEqual(await second.locator('#fit-name').innerText(), fit);
      assert.equal(await second.locator('#fit-name').innerText(), await first.locator('#fit-name').innerText());
      await second.reload({waitUntil:'networkidle'});
      assert.equal(await second.locator('#current-pick').inputValue(), '2');
      assert.equal(read(bill), original);

      const selector = second.getByRole('combobox', {name:'League', exact:true});
      const labels = await selector.locator('option').allTextContents();
      assert.equal(new Set(labels).size, 3, JSON.stringify(labels));
      assert.deepEqual(labels, [
        '1. bill · Twin <draft>', '2. family · Twin <draft>', '3. recovery · family · Twin <draft>',
      ]);
      const confirmReset = async (label, accept) => {
        if (await second.locator('#settings-panel').isHidden()) await second.locator('#settings-toggle').click();
        assert.ok((await second.locator('#league-settings').innerText()).startsWith(label+' · '));
        const dialog = second.waitForEvent('dialog');
        const reset = second.getByRole('button', {name:'Start new draft'}).press('Enter');
        const prompt = await dialog;
        const message = prompt.message();
        if (accept) await prompt.accept();
        else await prompt.dismiss();
        await reset;
        assert.equal(message, 'Start a new draft for '+label+'? The current saved state will be archived.');
      };
      const savePick = async (label, id) => {
        await selector.selectOption({label});
        await second.locator('#current-pick-hero').filter({hasText:'Pick 1'}).waitFor();
        await second.locator('[data-action="mine"]').first().click();
        await second.locator('#current-pick-hero').filter({hasText:'Pick 2'}).waitFor();
        return saves().find(name => JSON.parse(read(name)).profile_id === id);
      };
      await confirmReset(labels[0], false);
      const recovery = await savePick(labels[2], 'recovery');
      const untouched = read(recovery);
      await confirmReset(labels[2], false);
      const family = await savePick(labels[1], 'family');
      const prior = read(family);
      await confirmReset(labels[1], true);
      await second.locator('#status').filter({hasText:'prior state archived'}).waitFor();
      assert.equal(read(bill), original);
      assert.equal(read(recovery), untouched);
      const archives = readdirSync(join(shared, 'archive'));
      assert.equal(archives.length, 1);
      assert.equal(read(join('archive', archives[0])), prior);
      assert.equal(JSON.parse(read(family)).runtime_state.current_pick, 1);

      // A unique third name needs no number or profile ID.
      await second.route('**/api/leagues', async route => {
        const response = await route.fetch();
        const {leagues} = await response.json();
        leagues[2].league_name = 'Draft recovery';
        await route.fulfill({response, json:{leagues}});
      }, {times:1});
      await second.reload({waitUntil:'networkidle'});
      assert.deepEqual(await selector.locator('option').allTextContents(),
        ['bill · Twin <draft>', 'family · Twin <draft>', 'Draft recovery']);

      // Two different ID/name splits produce exactly the same joined text.
      await second.route('**/api/leagues', async route => {
        const response = await route.fetch();
        const {leagues} = await response.json();
        const extra = ['bill · west', 'other'].map(profile_id =>
          ({...leagues[0], profile_id, league_name:'Twin'}));
        leagues[0].league_name = leagues[1].league_name = 'west · Twin';
        await route.fulfill({response, json:{leagues:[...leagues, ...extra]}});
      });
      await second.reload({waitUntil:'networkidle'});
      const options = await selector.locator('option').allTextContents();
      assert.equal(options[0], '1. bill · west · Twin');
      assert.equal(options[3], '4. bill · west · Twin');
      assert.equal(new Set(options).size, 5);
    }, 10000, env);
  }, env);
} finally {
  rmSync(shared, {recursive:true, force:true});
}
