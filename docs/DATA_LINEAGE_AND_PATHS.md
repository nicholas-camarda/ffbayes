# Draft data lineage and paths

This document shows how a dashboard row is connected to the public inputs,
league profile, runtime draft state, and generated snapshot.

## Supported flow

```bash
ffbayes dashboard --year 2026
```

The command previews one fresh set of inputs for the run. Use `--record` and `--resume`
for automatic paths. Alternatively use `--save-input-snapshot` to preserve permitted inputs for a draft or
`--input-snapshot` to load the original source package offline. Every configured
local profile uses the same package and maintains its own draft state.

## Source lineage

| Stage | Source or code | Required contract |
| --- | --- | --- |
| player catalog, projections, ADP | ESPN's public season-specific fantasy endpoint | active current-season players, projection depth, and complete recent ADP |
| identity/status cross-check | nflverse season-specific roster data via `nflreadpy` | stable player identity and current roster status |
| league rules | `config/leagues/example_2026.json` or an ignored `*.local.json` | team count, snake format, scoring, roster, FLEX, bench/IR, and waiver fields |
| board calculation | `src/ffbayes/draft_2026/engine.py` | scoring, demand, replacement, VOR, scarcity, timing, and draft state |
| browser response | local `/api/board` endpoint | validated payload with stable IDs and digests |
| private board snapshot | `runtime/exports/dashboard_2026/<run>/snapshots/` | atomic save after provenance validation |
| local input snapshot | explicit path from `--save-input-snapshot` | ESPN JSON, nflverse roster CSV, both manifests and reconstructed input digest |
| draft checkpoint | `runtime/draft_state/draft-<season>-<profile ID digest>.json` or existing `<season>-<sanitized profile ID>.json` | private ordered history, profile and code binding, input reference and recommendation digest |

Fresh sources are fetched with cache mode `off`. Offline replay uses the
original source snapshot, including the source fetch time for
the ADP age check.

## What is recorded

Each payload records source URLs, seasons, fetch timestamps, cache mode, row and
coverage statistics, source SHA-256 values, code revision, profile digest,
runtime-state digest, and board digest. Runtime state includes draft slot,
current overall pick, taken IDs, your IDs, and queue IDs.

`validate_output_provenance` checks output consistency, including player and
projection counts against the decision rows. Offline replay verifies the
canonical ESPN JSON and roster CSV against their respective digests and
row counts, then rebuilds the player pool and computes its digest and coverage.
The ESPN transport digest describes the original HTTP response bytes. Replay
verifies the canonical JSON digest. The checkpoint uses the two manifests and
recomputed player and coverage evidence to verify the original input reference.

## Paths

- public configuration template: `config/leagues/example_2026.json`
- private local profiles: `config/leagues/*.local.json` (ignored by Git)
- shared engine and versioned schemas for 2026 and 2027 in `src/ffbayes/draft_2026/`
- automatic source package at `runtime/draft_inputs/<year>/<profile-set digest>.json`
- active drafts in `runtime/draft_state/`, with archived resets in its `archive/` directory
- private exports at `runtime/exports/dashboard_<year>/<timestamp>-<unique ID>/snapshots/`
  or `<output-root>/<year>/<timestamp>-<unique ID>/snapshots/` with `--output-root`
- each board JSON has a matching directory with `summary.txt`, `diagnostics.json`,
  `manifest.json` and `replay.json`. These describe the result and cannot replace
  the original input package. The board JSON appears last.
- standalone pipeline runs under `runtime/runs/draft_<year>/`, with separate
  `inputs/` and `outputs/` per profile

Version labels keep their original names across seasons. The requested year,
profile, source manifests, projection year, roster and checkpoint must agree.
New saves also bind the exact input file bytes. Back up the entire project
directory and preserve the code version before upgrading.

## Failure propagation

Transport failures identify the source and affected features. Semantic failures
identify the failed field or coverage statistic. The dashboard shows a blocked
state and does not retain a previous successful board as the current result.
