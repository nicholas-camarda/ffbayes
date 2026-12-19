# 2026 draft engine: technical overview

This document describes the implemented current-season board. The source of
truth is the code under `src/ffbayes/draft_2026/`; this page explains its data
flow and equations so a reviewer can follow a row from inputs to recommendation.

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

## 3. Scoring

For player *i*:

```text
P_i = Σ_s projection_{i,s} × effective_weight_s + weekly_bonus_points_i
```

`effective_weight_s` is the profile's position-specific override when one is
configured, otherwise the global scoring weight. Weekly bonuses are evaluated
from weekly projection stats. A sparse projection can omit stat categories for
other positions. An empty record or a supplied non-finite stat blocks scoring.
An explicit zero contributes zero points.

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

## 4. Demand and replacement

Base position demand is starter slots multiplied by team count. FLEX demand is
allocated one slot at a time to the eligible position with the highest next
projected player after base demand. Bench demand is allocated one slot at a time
among QB/RB/WR/TE by the lowest current ADP. This produces a final demand count
for every valued position (QB, RB, WR, TE, DST, K).

For position *p*, replacement is the projected score at the final demand index:

```text
R_p = sorted_projected_points_p[final_demand_p - 1]
```

The engine requires at least one additional player beyond that index and at
least two distinct non-zero projected values. This makes replacement-level
calculations fail closed when the projection pool is too shallow or has no
signal.

## 5. Value and scarcity

```text
VOR_i = P_i - R_position(i)
```

Scarcity is the local projected-point drop around both starter demand and final
replacement demand. The internal value signal is standardized VOR plus
`0.25 × standardized_scarcity`. Model rank is combined with ADP rank as:

```text
board_priority = 0.60 × model_rank + 0.40 × market_rank
```

This static rank is retained for the first pick. Once players are owned, rows
are ordered by draftability, marginal replacement-adjusted roster utility, and
static rank as a tie-breaker. The exact utility and 5% bench proxy are defined
in `METRIC_REFERENCE.md`; they are not fitted probabilistic forecasts.
This is why changing team count, FLEX slots, scoring, or roster depth can
change replacement levels, scarcity, valuation, and the resulting order.

## 6. Draft timing

For a snake draft, the service computes the user's next pick after the current
overall pick. ADP availability uses a normal approximation:

```text
sigma = max(6, 0.18 × ADP)
availability = 1 - Phi((next_pick - ADP) / sigma)
```

If the snake order assigns both the current pick and the following pick to
the manager, eligible available players get `back_to_back` with null
availability. Otherwise the ADP heuristic gives `draft_now` below `0.35`
and `can_wait` at or above it. The curve ignores survival to the current pick. If the user has not entered a slot, availability is null and the
recommendation is `slot_required`. There is no 50% missing-data fallback.

## 7. Runtime state and output

State is keyed by profile ID and stable ESPN IDs. `DraftAction` records the
overall pick, player ID, and Taken/Mine disposition. Taken and yours cannot
overlap; unknown IDs are rejected. Queue is separate from action history. Each
successful transition rebuilds the decision table and the canonical `analytics`
object containing recommendation evidence, comparative ranks, positional
cliffs, timing frontier, roster, queue, and freshness. Snapshot export is
atomic and occurs only after `validate_output_provenance` passes, including
state, board, analytics, profile, and source digests.

## 8. What this path does not claim

The 2026 dashboard is a league-aware projection and draft-timing tool. It does
not establish causal effects, guarantee outcomes, or replace a platform login.
The current path does not use a private-league API, historical staged HTML, or a
Bayesian posterior as a hidden substitute for current projections and ADP.
