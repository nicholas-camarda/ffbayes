import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { withFixture } from './browser_fixture.mjs';

for (const [scenario, action, expected] of [
  ['early exit', 'sys.exit(3)', /exited before reporting a port \(3\)/],
  ['invalid port', 'print("PORT=65536", flush=True)', /Invalid fixture port/],
  ['timeout', 'pass', /Timed out waiting/],
  ['launch failure', 'print("PORT=1234", flush=True)', /test launch failed/],
]) {
  test(`Fixture cleanup after ${scenario}`, async () => {
    const root = mkdtempSync(join(tmpdir(), 'ffbayes-launch-'));
    const script = join(root, 'fixture.py');
    try {
      writeFileSync(script, `import os, sys, time
from pathlib import Path
Path(__file__).with_suffix('.pid').write_text(str(os.getpid()))
${action}
time.sleep(30)
`);
      await assert.rejects(withFixture(script, () => {
        throw new Error('test launch failed');
      }, scenario === 'timeout' ? 1000 : 10000), expected);
      const pid = Number(readFileSync(join(root, 'fixture.pid'), 'utf8'));
      assert.throws(() => process.kill(pid, 0), { code: 'ESRCH' });
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });
}

test('Interactive draft', () => import('./test_draft_2026_dashboard_browser.mjs'));
test('Hostile text', () => import('./test_draft_2026_dashboard_hostile.mjs'));
test('Full player search and keyboard picks', () => import('./test_quick_picks.mjs'));
test('Shared draft recovery and league identity', () => import('./test_dashboard_recovery.mjs'));
test('Offline demo', () => import('./test_demo.mjs'));
test('Dashboard port reuse across draft modes', () => import('./test_dashboard_mode.mjs'));
