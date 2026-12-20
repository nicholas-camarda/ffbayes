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
