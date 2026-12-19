# 2026 data lineage and paths

This document shows how a dashboard row is connected to the public inputs,
league profile, runtime draft state, and generated snapshot.

## Supported flow

```bash
ffbayes dashboard --year 2026
```

The command previews one fresh set of inputs for the run. Use
`--save-input-snapshot` to preserve permitted inputs for a draft or
`--input-snapshot` to load the original source package offline. Every configured
local profile uses the same package and maintains its own draft state.

## Source lineage

| Stage | Source or code | Required contract |
| --- | --- | --- |
| player catalog, projections, ADP | ESPN's public 2026 fantasy endpoint | active current-season players, projection depth, and complete recent ADP |
| identity/status cross-check | nflverse 2026 roster data via `nflreadpy` | stable player identity and current roster status |
| league rules | `config/leagues/example_2026.json` or an ignored `*.local.json` | team count, snake format, scoring, roster, FLEX, bench/IR, and waiver fields |
| board calculation | `src/ffbayes/draft_2026/engine.py` | scoring, demand, replacement, VOR, scarcity, timing, and draft state |
| browser response | local `/api/board` endpoint | validated payload with stable IDs and digests |
| private board snapshot | `runtime/runs/dashboard_2026/<timestamp>/snapshots/` | atomic save after provenance validation |
| local input snapshot | explicit path from `--save-input-snapshot` | ESPN JSON, nflverse roster CSV, both manifests and reconstructed input digest |
| draft checkpoint | `runtime/draft_state/draft-<season>-<profile ID digest>.json` or existing `<season>-<sanitized profile ID>.json` | private ordered history, profile and code binding, input reference and recommendation digest |

Fresh sources are fetched with cache mode `off`. Offline replay uses the
explicitly supplied source snapshot, including the source fetch time for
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
- 2026 code: `src/ffbayes/draft_2026/`
- run root: `runtime/runs/dashboard_2026/<timestamp>/`
- snapshots: `<run-root>/snapshots/`
- source manifests: embedded in payloads and retained for the run

## Failure propagation

Transport failures identify the source and affected features. Semantic failures
identify the failed field or coverage statistic. The dashboard shows a blocked
state and does not retain a previous successful board as the current result.
