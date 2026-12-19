import { spawn } from 'node:child_process';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { delimiter, join, resolve, sep } from 'node:path';
import { createInterface } from 'node:readline';
import { chromium } from 'playwright';

export const demoCommand = ['-m', 'ffbayes.cli', 'dashboard', '--demo', '--no-browser'];

export async function withFixture(script, run, timeoutMs = 10000, fixtureEnv = {}) {
  const python = process.env.PYTHON || 'python';
  const root = mkdtempSync(join(tmpdir(), 'ffbayes-browser-'));
  try {
    const server = spawn(python.includes(sep) ? resolve(python) : python, Array.isArray(script) ? script : [resolve(script)], {
      cwd: root,
      env: {
        ...process.env,
        ...fixtureEnv,
        TMPDIR: root,
        PYTHONPATH: [resolve('src'), resolve('tests')].join(delimiter),
      },
      stdio: ['ignore', 'pipe', 'inherit'],
    });
    const closed = new Promise(resolve => server.once('close', resolve));
    const lines = createInterface({ input: server.stdout });
    let timer;
    try {
      const port = await new Promise((resolve, reject) => {
        timer = setTimeout(() => reject(new Error('Timed out waiting for fixture service')), timeoutMs);
        server.once('error', reject);
        server.once('exit', code => reject(new Error(`Fixture exited before reporting a port (${code})`)));
        lines.on('line', line => {
          const url = /^http:\/\/127\.0\.0\.1:(\d+)\/$/.exec(line);
          if (url) line = 'PORT=' + url[1];
          if (!line.startsWith('PORT=')) return;
          const port = Number(line.slice(5));
          if (!/^PORT=\d+$/.test(line) || port < 1 || port > 65535) {
            reject(new Error('Invalid fixture port'));
          } else {
            resolve(port);
          }
        });
      });
      clearTimeout(timer);
      await run(port);
    } finally {
      clearTimeout(timer);
      lines.close();
      if (server.exitCode === null && server.signalCode === null) server.kill();
      await closed;
    }
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
}

export function withDashboard(script, check, fixtureEnv = {}) {
  return withFixture(script, async port => {
    const browser = await chromium.launch({ headless: true });
    try {
      await check(browser, port);
    } finally {
      await browser.close();
    }
  }, undefined, fixtureEnv);
}
