# FFBayes documentation

FFBayes is a local fantasy-football draft board. The public repository contains
the engine, validation rules, and a generic example league profile; users keep
their own league settings in ignored `config/leagues/*.local.json` files.

[Rehearse two synthetic picks](DEMO.md#pick-1) or [install the board](../#install-and-first-run).

The [league rules check](LEAGUE_RULES_CHECK.md) compares a profile with a local
ESPN settings JSON before draft day.

## Guide map

- [Dashboard operator guide](DASHBOARD_OPERATOR_GUIDE.md) — setup and draft-day use.
- [Data lineage and paths](DATA_LINEAGE_AND_PATHS.md) — public inputs, run roots, and provenance.
- [Methods and worked examples](METRIC_REFERENCE.md) — equations and interpretation.
- [Output examples](OUTPUT_EXAMPLES.md) — validated payload and snapshot shape.
- [Technical deep dive](TECHNICAL_DEEP_DIVE.md) — implemented model flow.
- [Dashboard architecture](DASHBOARD_FRONTEND_ARCHITECTURE.md) — service and browser responsibilities.
- [Layperson guide](LAYPERSON_GUIDE.md) — plain-language explanation.
- [Baseline evaluation](EVALUATION_BASELINES.md) — policy comparisons with dated inputs.

## How to read a result

The board is decision support, not a promise about player outcomes. Rankings
are produced from the current validated projections, league scoring, roster
demand, replacement levels, scarcity, and market ADP. Recommendations also use
the runtime draft slot and current pick when those values are available.

If a required source is inaccessible, incomplete, stale, or semantically
invalid, the pipeline reports the failure and the dashboard stays blocked. It
does not reuse an older board or invent a neutral value.

## Development checks

From the repository root, run the Python checks in the active environment. These use offline fixtures
and work without Node or a browser.

```bash
python -m pip install -e '.[dev]'
python -m pip check
python -m pytest -q
ruff check tests src
mypy src
```

Run the browser checks separately with Node.js 22 and the same Python
environment. CI uses Ubuntu 24.04. On macOS, use the commands below.
On a fresh Ubuntu 24.04 host, add `--with-deps` to the install command
to install the required system libraries.

```bash
npm ci
npx playwright install chromium --only-shell
npm test
```

`npm test` and `npm run smoke` run the same checks for fixture startup,
the offline demo, draft interactions and literal display of hostile text. Set `PYTHON` to
your environment's Python executable if it is not first on your path.

Run `npm run rehearse` for two complete synthetic 160-pick drafts, one on a
desktop viewport and one on a phone viewport. Each run verifies the recorded
order, ownership, correction, reload and exported snapshot.

For a Conda environment, run the following before the checks.

```bash
conda env create -f environment.yml
conda activate ffbayes
python -m pip install -e .
```

Use `ffbayes dashboard --help` to see launch options. Installation errors such as a missing module require fixing the environment. A **Blocked** board names the failed input or validation check. The offline tests exercise both populated boards and source failures.
