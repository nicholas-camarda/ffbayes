# Fair baseline evaluation

The first modeling batch includes a small, deterministic draft harness at
`ffbayes.evaluation.baselines`. It compares the frozen static VOR/ADP v1
FFBayes rank (`current_ffbayes`), a raw provider projection rank
(`provider_projection`), ADP (`adp`), the integrated live FFBayes board
(`ffbayes_live`), and a pure roster utility ablation (`roster_aware_vor`).

Every policy receives the same player snapshot, league profile, snake order,
seed, and legal-pick wrapper. For a focal team (configured slot by default, otherwise slot 1), the candidate
policy drafts against the same fixed opponent policy (ADP by default), and
the output reports focal and opponent projected starter points. This is not realized performance or weekly lineup evaluation. A global reservation
check prevents one team from consuming the last player needed to complete
another team's roster. Final rosters are validated against every configured
slot group, including overlapping FLEX and SUPERFLEX groups.

The input file is JSON with this shape:

```json
{
  "cutoff": "2026-08-22T12:00:00Z",
  "profile": { "...": "complete league profile" },
  "source_manifests": [
    {
      "source": "provider snapshot",
      "season": 2026,
      "as_of": "2026-08-22T11:55:00Z",
      "published_at": "2026-08-22T11:55:00Z",
      "fetched_at": "2026-08-22T11:56:00Z",
      "sha256": "64-character lowercase SHA-256 of the original source snapshot",
      "schema_version": "provider-v1",
      "row_count": 400
    }
  ],
  "players": [
    {
      "espn_id": 101,
      "projection_season": 2026,
      "position": "WR",
      "projected_points": 220.0,
      "adp": 12.0,
      "projection_as_of": "2026-08-22T11:55:00Z",
      "adp_as_of": "2026-08-22T11:55:00Z",
      "projection_stats": { "...": "raw stats for current_ffbayes" }
    }
  ]
}
```

Run these commands from the project root. Choose a new output filename.
Use a real output directory. The command creates missing parents privately
and refuses symbolic links in the directory path. Standard macOS temporary
aliases (`/tmp` and `/var`) are supported. Publication requires hard links
and directory-relative file operations. An existing name,
including an alias of the input or a competing result, blocks publication.
After interruption check for the final file before retrying. For a comparison using your own dated inputs,
save the completed JSON as `runtime/evaluation/example.json` first.

```bash
PYTHONPATH=src python -m ffbayes.evaluation.baselines \
  --input runtime/evaluation/example.json \
  --output runtime/evaluation/example.result.json \
  --seed 7 --focal-team 3 --opponent-policy adp
```

The harness rejects duplicate, fractional, boolean, or missing player IDs,
zero IDs, invalid projections or ADP, future-dated feature rows, mismatched source
seasons, and source manifests without explicit timestamps and hashes. When raw
stats are supplied, their profile-scored points must match `projected_points`.
As-of mode requires a cutoff, source manifests, and per-row `projection_as_of`
and `adp_as_of`. This validates declared timestamps; it does not independently
prove a provider's historical publication time or authenticate a source hash.

Use ISO timestamps with an explicit zone (`Z` or `±HH:MM`). For example,
`08:00:00-04:00` on the cutoff date above is exactly noon UTC. Fetch must
follow or coincide with publication. Every declared time, including a
separate `adp_updated_at`, must be at or before cutoff. Repeated cutoff
declarations (`evaluation_cutoff`, `cutoff_at` or top-level `as_of`) must
agree on the instant. A source's own `as_of` can differ from publication.
Source and schema names require
nonblank text. Each source appears once, ignoring surrounding whitespace
and case. Season and source row count are positive JSON integers. A source
may contain more rows than the derived pool. Duplicate JSON keys are invalid.

To check the mechanics without historical data, run the included example.

```bash
PYTHONPATH=src python -m ffbayes.evaluation.baselines \
  --input examples/evaluation_synthetic.json \
  --output runtime/evaluation/synthetic.result.json --synthetic
```

Synthetic reports carry `synthetic_unverified` and cannot claim as-of provenance.
All reports contain policy settings, focal team, code and input digests, and full
pick histories. Team indices are zero-based. For either side, equal policy
ranking keys resolve to the lowest signed player ID. The harness also orders
players by ID before scoring to stabilize floating-point sums.
`legacy_ffbayes` selects the same frozen rank as `current_ffbayes`, with the
requested name preserved in the report.

`--seed` is reserved metadata, and repeated seeds do not create independent
trials in this deterministic harness. Do not interpret projected utility gains
as a demonstrated advantage over platform autodraft or as championship odds.

For repeat comparisons, retain the report and the exact input file.

- `input_file_sha256` hashes the bytes parsed by the CLI. In-memory calls omit
  it. The existing `input_sha256` hashes normalized rows in submitted order
  together with the profile and source declarations.
- `comparison_sha256` binds the requested policy names and order, opponent,
  focal team, seed, cutoff, evaluation version, tie rule, metric scope and
  ordered slot groups and effective scoring keys for each position. Overrides
  replace weights in place and append new keys in their supplied order.
  Floating-point sums can change with that order. If both `profile` and
  `league_profile` appear, their contents and these orders must agree.
  The comparison includes `profile_sha256`, `players_sha256` (normalized
  rows sorted by signed ID), `source_manifests_sha256` (ordered declarations)
  and `code_sha256` (package Python files). Reordering player rows changes the
  file and ordered input digests while preserving comparison identity.
  These hashes cannot authenticate a provider's original files or establish
  that two environments have identical dependencies.

`current_ffbayes` is a compatibility name for the independent static VOR/ADP
rank in `evaluation/static_v1.py`. Its formula matches conventional legacy
profiles and extends replacement demand to the new slot configuration; it is
not an exact replay of the old engine for previously unsupported formats.
All strategies receive the same league-completion constraint wrapper, which
is a benchmark safeguard and not a claim to emulate a platform's autodraft.

The current raw historical files do not establish valid preseason projection
and market snapshots. This batch supplies temporal contracts and a reproducible
policy harness; player-week outcome assembly, rolling model fitting, and real
outcome evaluation still need those data and are not implemented here.

ESPN IDs are nonzero signed integers. Negative defense IDs are preserved through
valuation, evaluation, selections, queues, snapshots, and checkpoint recovery.
Draft slots and overall pick numbers remain positive integers.

## Historical game inventory for analysts

Run locally on a stable UTF-8 CSV before considering an outcome join.

```bash
PYTHONPATH=src python -m ffbayes.evaluation.inventory --input games.csv
```

The command reads one file and prints aggregate JSON. Required columns are
`Season,PlayerID,Tm,G#,Date,Opp,FantPt,FantPtPPR`. Only lowercase `adp` is
optional for the audit. Unused columns may differ by case, such as
`Position` and `position`. Exact duplicates anywhere and competing names for
consumed fields (ignoring case and surrounding spaces) fail. Blank headers,
wrong row widths, empty input, invalid four-digit seasons and detected file
changes during reading stop the report with an error code and exit status 2.
A syntactically complete partial export can still pass.

Read `rows` as available game records. `draft_count` is unknown. Only observed
years appear under `seasons`. Within each year, ADP counts cover all rows,
including repeats. `adp_status` distinguishes an absent column, all missing
values, invalid observations without positives, and flat or varied positive
values. Check missing and invalid counts even with varied ADP. Nonpositive
and nonfinite entries are invalid. `adp_mode_count` counts the most common
positive value without disclosing it. These rows cannot establish eligible
player shares, market freshness, source authenticity or draft-time knowledge.
No season is selected, joined, used for fitting or weighted.

- Fields are trimmed. Player IDs and teams match as exact text, preserving
  leading zeros. A blank ID or team or invalid positive integer game number
  contributes to `missing_key_rows`. Dates accept YYYY-MM-DD or M/D/YYYY.
  Only blanks count as undated. Invalid dates and missing or invalid numeric
  outcomes also exclude rows from comparison. These diagnostics overlap.
  `excluded_rows` counts their union with missing keys once.
- Within a season, player, team and game number, a possible pair requires
  one dated and one undated row with equal numeric scores in both columns.
  Known opponents must agree. A blank opponent permits a possible match.
  Repeats on each side and conflicting dates, known opponents or point totals
  count distinct game keys independently across comparison rows.
- `possible_pairs` measures maximum disjoint capacity. `unmatched_rows` have
  no compatible counterpart. `excess_rows` count remaining candidates beyond
  capacity. Thus `rows = excluded_rows + unmatched_rows + excess_rows + 2 * possible_pairs`.
  If any row has multiple options, `ambiguous_rows` counts all candidates
  in that key and score group and `ambiguous_keys` counts the key once.
  One dated row and two identical undated candidates give one possible pair,
  one excess row and three ambiguous rows. No row is chosen or removed.
  Resolve identity conflicts and explain unmatched records before joining.

## Synthetic forecast and timing replay

Run from the checkout with the project environment active.

```bash
PYTHONPATH=src python -m ffbayes.evaluation.synthetic_forecasts
```

The command prints JSON. In Python, call
`ffbayes.evaluation.synthetic_forecasts.evaluate_synthetic()` for the same
report with UTC datetime objects. Both replay only four built-in examples
marked `synthetic_unverified`. The two three-team and two four-team snake
drafts use one RB, one WR and one DST per team. Each artificial season has
one draft and one extra undrafted player. Teams and picks start at one.
The fixture calendar closes on February 1 of the following year.

Use `fixtures` to trace each observation by draft and signed player ID.
A single snapshot fixes rules, league-point projections and market together
within seven days through cutoff, strictly before pick one. Outcomes use
the same toy point units. These declarations cannot verify publication time,
scoring provenance, actual roster rules or season completeness. The replay
checks the entire planned batch before scoring, including unique pick
histories, owner schedules, increasing times and full legal rosters.

- **Points.** Each forecast enters `errors` once, including undrafted players.
  In `points`, compare mean projected minus actual points with mean absolute
  error by format, position and ADP round. Round one includes ADP through
  team count, round two through twice team count, and so on. A projection
  of 90 and outcome of 100 give −10 signed and 10 absolute. Keep injuries
  and confirmed absences in season totals. A missed season has an explicit
  zero. An unverified outcome has a missing value, contributes to `missing`
  and stays outside both means. A missing record fails the fixture.
- **Timing.** Check `turns` for adjacent picks and each manager's last pick.
  Both contribute no timing rows. For every other turn, `timing` includes
  all players still on the board except the current selection, regardless
  of roster fit. At pick 2 with next pick 5, picks 3 and 4 can remove a
  player. Selection at 5 or later and going undrafted count as survival.
  The baseline predicts survival for ADP at least 5. The [live curve](METRIC_REFERENCE.md#adp-timing)
  still ignores survival so far. Only the evaluated pool accounts for it.
- **Calibration and loss.** In `horizons`, compare mean `live` and `baseline`
  with the `observed` survival fraction by format and number of intervening
  opponent picks. For example, 0.6 predicted versus 0.4 observed overstates
  survival by 20 percentage points in that group. The calibration tables
  split these comparisons by unrounded live probability below versus at
  least 35%, or by baseline prediction. Brier scores average squared
  probability errors on the same rows. Predicting 0.6 for a player who
  disappears costs 0.36. Lower is better.

Means weight scored rows equally. Inspect `drafts` and each metric's
`_by_draft` values for variation across the examples. Repeated turns and
players share outcomes, and the paired toy drafts share construction.
There are too few drafts and no independent sample for inferential intervals.
No fitting or threshold selection occurs. These arithmetic checks provide
no evidence of real forecast performance or reason to change the heuristic.
Real evaluation would require independently verified pre-draft inputs and
complete season outcomes, with whole later drafts held out and any tuning
confined to earlier periods.
