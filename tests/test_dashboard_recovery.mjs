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
      assert.deepEqual(await selector.locator('option').allTextContents(),
        ['bill · Twin <draft>', 'family · Twin <draft>', 'Draft recovery']);
      await selector.selectOption({label:'family · Twin <draft>'});
      await second.locator('#current-pick-hero').filter({hasText:'Pick 1'}).waitFor();
      await second.locator('[data-action="mine"]').first().click();
      await second.locator('#current-pick-hero').filter({hasText:'Pick 2'}).waitFor();
      const family = saves().find(name => name !== bill);
      const prior = read(family);
      assert.equal(JSON.parse(prior).profile_id, 'family');
      if (await second.locator('#settings-panel').isHidden()) await second.locator('#settings-toggle').click();
      const dialog = second.waitForEvent('dialog');
      const reset = second.getByRole('button', {name:'Start new draft'}).press('Enter');
      const prompt = await dialog;
      const message = prompt.message();
      await prompt.accept();
      await reset;
      assert.match(message, /for family · Twin <draft>\?/);
      await second.locator('#status').filter({hasText:'prior state archived'}).waitFor();
      assert.equal(read(bill), original);
      const archives = readdirSync(join(shared, 'archive'));
      assert.equal(archives.length, 1);
      assert.equal(read(join('archive', archives[0])), prior);
      assert.equal(JSON.parse(read(family)).runtime_state.current_pick, 1);
    }, 10000, env);
  }, env);
} finally {
  rmSync(shared, {recursive:true, force:true});
}
