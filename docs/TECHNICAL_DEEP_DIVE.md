# 2026 draft engine: technical overview

This document describes the implemented current-season board. The code lives under `src/ffbayes/draft_2026/`.

## 1. Input and validation sequence

`ffbayes dashboard --year 2026` performs these steps:

1. Fetch the public ESPN fantasy feed for the requested season.
2. Fetch the current nflverse roster release and reconcile stable identities,
   positions, active status, and team status.
3. Parse projected statistics and ADP. Require minimum current-player and
   projection depth by position.
4. Require unique nonzero integral ESPN IDs, including signed defense IDs.
   Every eligible player must have finite positive ADP and a timestamp within
   the freshness window ending at validation time. Equal ADP values may occur
   across players, and the feed must contain at least two distinct values.
   Required transport or semantic failures block the service.
5. Load one or more explicit `LeagueProfile` objects. The checked-in
   `config/leagues/example_2026.json` is only a portable template; ignored
   `*.local.json` files carry a user's actual settings.
6. Apply each profile to the same validated input snapshot and emit a payload
   with source, profile, state, board, and code digests.

The source adapters and coverage thresholds are implemented in
`src/ffbayes/draft_2026/sources.py`; orchestration and provenance are in
`pipeline.py`.

## 2. League profile contract

Profiles explicitly define season, team count, snake format, optional runtime
draft slot, scoring weights and position overrides, weekly bonuses, starter
slots, FLEX eligibility, bench/IR slots, waiver fields, and settings metadata.
The profile is validated before it can reach the engine. A draft slot may be
`null` until draft day; the live state still starts at overall pick 1, while
snake-pick timing remains unavailable until a slot is supplied.

## 3. Weekly bonus inputs

A profile with weekly bonuses must supply `expected_weekly_periods`, a mapping
from canonical ESPN ID strings to verified scoring-period lists. For example,
`{"101": [1, 3], "-16002": [1, 2, 3]}` describes different coverage for two
players. Supply the expected set for every eligible row from independently
verified schedule and projection coverage information. Scoring checks the
actual provider period IDs against each eligible player's expected set before
applying the weekly thresholds. Empty bye-week records count as absent
projections. Duplicate period IDs, invalid records, and missing or extra
projected periods block bonus scoring. Profiles with an empty `bonuses` list
require only season projections.

## 4. From projections to decisions

The [methods guide](METRIC_REFERENCE.md#scoring) traces scoring, demand,
replacement, scarcity, roster fit and snake timing with worked examples.
The engine in `engine.py` computes these rows. The dashboard service
rebuilds them for each accepted draft change.

## 5. Runtime state and output

State is keyed by profile ID and stable ESPN IDs. `DraftAction` records the
overall pick, player ID, and Taken/Mine disposition. Taken and yours cannot
overlap; unknown IDs are rejected. Queue is separate from action history. Each
successful transition rebuilds the decision table and the canonical `analytics`
object containing recommendation evidence, comparative ranks, positional
cliffs, timing frontier, roster, queue, and freshness. Snapshot export is
atomic and occurs only after `validate_output_provenance` passes, including
state, board, analytics, profile, and source digests.

## 6. What this path does not claim

The 2026 dashboard is a league-aware projection and draft-timing tool. It does
not establish causal effects, guarantee outcomes, or replace a platform login.
The current path does not use a private-league API, historical staged HTML, or a
Bayesian posterior as a hidden substitute for current projections and ADP.
