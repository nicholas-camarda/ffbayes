# FFBayes

FFBayes is a reproducible fantasy-football draft board. It combines public
current-season projections and market data with explicit league settings to
produce a local, interactive board.

## Quick start

Use Python 3.10 in a fresh environment. From the repository root, choose
either Conda or pip. Both install PyArrow for the public roster conversion.

With Conda, run the following commands.

```bash
conda env create -f environment.yml
conda activate ffbayes
python -m pip install -e .
```

With pip in an activated virtual environment, run `python -m pip install -e .`.

Preview the dashboard from the same environment.

```bash
ffbayes dashboard --year 2026
```

The command fetches the required public inputs, validates them, starts a local
dashboard, and opens it in the browser. It does not connect to a fantasy
platform, require an account, or use private-league credentials.

## Configure a league

The repository includes [`config/leagues/example_2026.json`](config/leagues/example_2026.json)
as a complete, portable example. It is intentionally not tied to a real league.
Copy it to a local-only file whose name ends in `.local.json`, then edit the
league name, team count, draft format, scoring, roster slots, FLEX eligibility,
bench, IR, and waiver settings. Local profile files are ignored by Git.

```bash
cp config/leagues/example_2026.json config/leagues/my-league.local.json
ffbayes dashboard --year 2026 --record
```

After closing the dashboard, use `ffbayes dashboard --year 2026 --resume` to reopen the same draft offline. For a wheel installation, add `--project-root` with an existing writable project directory and supply your own profile. See [installed setup and rollover](docs/DASHBOARD_OPERATOR_GUIDE.md#installed-setup-and-season-rollover).

When local profiles are present, the command loads them automatically. You can
also choose explicit profile and input files for a new draft.

```bash
mkdir -p runtime/draft_inputs
ffbayes dashboard --year 2026 \
  --profile config/leagues/my-league.local.json \
  --save-input-snapshot runtime/draft_inputs/my-draft.json
```

Use `--input-snapshot` with the original file to [resume offline](docs/DASHBOARD_OPERATOR_GUIDE.md#resume-offline-or-start-with-updated-inputs).

Set your slot under **League & clock**. Search by player, team or position.
For a single available match, Enter records **Taken** and Shift + Enter records
**Mine**. Both only update your local board.

Draft slot and current overall pick are entered in the dashboard at draft time;
they are not stored in the public example profile. A new board starts at overall
pick 1, independent of the draft slot. After you click **Taken** or **Mine**, the
server advances the clock once and refreshes every analytical panel; **Queue**
does not advance it. Use **Undo last pick** for a mistake and **Sync clock** when
joining late or correcting the clock.

## What the command does

1. Fetches the current-season ESPN fantasy player, projection, and ADP feed.
2. Fetches the matching nflverse roster release for current-player checks.
3. Rejects wrong-season, inactive, duplicate, shallow, stale, or incomplete
   inputs before valuation.
4. Applies the selected league's scoring and roster rules.
5. Calculates replacement levels, VOR, scarcity, market blend, and snake-draft
   timing.
6. Serves the board locally. Browser actions are sent back to the Python model.

If a required source or league setting is unavailable, the dashboard reports the
failure and does not substitute stale data, neutral market values, or guessed
availability.

## Model summary

For each player, the engine first converts projected stat lines into league
points:

$$
P_i = \sum_s x_{i,s} w_s + \text{configured bonuses}
$$

Roster demand is built from required starters, an optimization of FLEX slots
across eligible positions, and bench demand allocated in current ADP order. The
replacement level for position $p$ is the projected score at the last roster
slot required for that position:

$$
R_p = P_{p,(D_p)}
$$

where $D_p$ is league-wide demand. Value over replacement is:

$$
\mathrm{VOR}_i = P_i - R_{p(i)}
$$

For the first pick, the board combines standardized VOR and positional drop-off
with ADP rank. After you record your picks, it ranks candidates by their marginal
replacement-adjusted lineup utility; the original market blend breaks ties.
A shared slot-assignment check excludes picks that cannot fit a complete roster. If a draft slot is supplied, next-pick
availability uses an ADP-centered normal approximation with a minimum standard
deviation; without a slot, timing is explicitly marked `slot_required`.

These are decision-support quantities, not guarantees of player performance.
The complete definitions and assumptions are in
[`docs/METRIC_REFERENCE.md`](docs/METRIC_REFERENCE.md) and
[`docs/TECHNICAL_DEEP_DIVE.md`](docs/TECHNICAL_DEEP_DIVE.md).

## Inputs and outputs

Required sources are public:

- ESPN current-season fantasy player/projection/ADP feed
- nflverse current-season roster release, accessed through `nflreadpy`

Required fetches use cache mode `off`. Preview saves nothing. Record only
permitted inputs. Keep `runtime/draft_inputs/` and `runtime/draft_state/`
together with the profile and matching code. **Save private snapshot** writes
a board, summary and verification files under `runtime/exports/dashboard_2026/`.
Keep these local. See the [output map](docs/DATA_LINEAGE_AND_PATHS.md#paths).

## Development checks

Run the Python checks in the active environment. These use offline fixtures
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
draft interactions and literal display of hostile text. Set `PYTHON` to
your environment's Python executable if it is not first on your path.

Run `npm run rehearse` for two complete synthetic 160-pick drafts, one on a
desktop viewport and one on a phone viewport. Each run verifies the recorded
order, ownership, correction, reload and exported snapshot.

A successful installation can still show **Blocked** when current-season
sources are missing, stale or incomplete. Read the reported source and
failure before drafting. A missing module indicates an installation
problem. The offline checks exercise both a populated board and a failed
fetch without relying on current-season availability.

Run `ffbayes dashboard --help` for dashboard options. Use the offline
[`ffbayes check-league` command](docs/LEAGUE_RULES_CHECK.md) to compare a
profile with an authorized local ESPN settings file before draft day.

## Documentation

- [`docs/DASHBOARD_OPERATOR_GUIDE.md`](docs/DASHBOARD_OPERATOR_GUIDE.md):
  running and operating the dashboard.
- [`docs/DATA_LINEAGE_AND_PATHS.md`](docs/DATA_LINEAGE_AND_PATHS.md): inputs,
  artifacts, and reproducibility.
- [`docs/METRIC_REFERENCE.md`](docs/METRIC_REFERENCE.md): field definitions and
  formulas.
- [`docs/TECHNICAL_DEEP_DIVE.md`](docs/TECHNICAL_DEEP_DIVE.md): implemented
  pipeline and mathematical details.
- [`docs/OUTPUT_EXAMPLES.md`](docs/OUTPUT_EXAMPLES.md): generic payload shape.
- [`docs/EVALUATION_BASELINES.md`](docs/EVALUATION_BASELINES.md): fair,
  as-of-aware draft baseline evaluation and reproducible command.

## License

MIT License.
