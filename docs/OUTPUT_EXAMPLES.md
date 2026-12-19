# 2026 dashboard output shape

The local dashboard returns this payload from `POST /api/board`. A private
snapshot omits the live persistence status. Values below are illustrative.

## Example payload

```json
{
  "schema_version": "draft_2026_v1",
  "season": 2026,
  "generated_at": "2026-08-23T15:00:00+00:00",
  "league_profile": {
    "profile_id": "example-2026",
    "league_name": "Example League",
    "team_count": 12,
    "draft_format": "snake",
    "draft_slot": 4,
    "scoring_label": "Half PPR",
    "roster_slots": {"QB": 1, "RB": 2, "WR": 2, "TE": 1, "FLEX": 1, "DST": 1, "K": 1},
    "bench_slots": 6,
    "ir_slots": 1,
    "flex_eligible": ["RB", "WR", "TE"]
  },
  "current_pick": 4,
  "next_pick": 21,
  "timing_status": "active",
  "runtime_state": {
    "draft_slot": 4,
    "current_pick": 4,
    "taken_ids": [12345],
    "your_ids": [23456],
    "queue_ids": [34567],
    "actions": [
      {"pick": 1, "player_id": 12345, "disposition": "taken"},
      {"pick": 2, "player_id": 23456, "disposition": "mine"}
    ]
  },
  "replacement": {
    "levels": {"QB": 165.2, "RB": 128.4, "WR": 135.7, "TE": 94.1, "DST": 70.0, "K": 82.0},
    "demand": {"QB": 18, "RB": 48, "WR": 53, "TE": 30, "DST": 12, "K": 12}
  },
  "coverage_report": {
    "status": "passed", "season": 2026, "rows": 1,
    "position_counts": {"WR": 1}, "projection_counts": {"WR": 1},
    "market_top_n": 1, "market_coverage": 1.0
  },
  "decision_table": [
    {
      "board_rank": 1,
      "espn_id": 34567,
      "name": "Example Player",
      "position": "WR",
      "projected_points": 245.1,
      "replacement_level": 135.7,
      "vor": 109.4,
      "scarcity": 8.2,
      "adp": 9.4,
      "availability_next_pick": 0.31,
      "recommendation": "draft_now",
      "roster_status": "available",
      "is_available": true
    }
  ],
  "analytics": {
    "recommendation": {"primary": {"name": "Example Player", "vor": 109.4}, "fallbacks": [], "can_wait": []},
    "comparative": [],
    "comparative_explanation": {"primary": "Example Player", "alternatives": []},
    "positional_cliffs": [],
    "timing_frontier": [],
    "roster": [],
    "roster_position_counts": {},
    "queue": [],
    "freshness": {
      "generated_at": "2026-08-23T15:00:00+00:00",
      "coverage_status": "passed",
      "source_manifests": ["<ESPN manifest>", "<nflverse manifest>"]
    }
  },
  "provenance": {
    "code_revision": "<git revision>",
    "profile_sha256": "<digest>",
    "state_sha256": "<digest>",
    "board_sha256": "<digest>",
    "players_sha256": "<digest of scoring inputs>",
    "inputs_sha256": "<digest of both manifests, player digest and coverage>",
    "analytics_sha256": "<digest>",
    "source_manifests": ["<ESPN manifest>", "<nflverse manifest>"]
  }
}
```

## What to inspect

Confirm the season, profile settings, current and next pick, stable `espn_id`
values, action history, coverage status, source timestamps, analytics sections,
and provenance digests. A new state starts at overall pick 1. If no draft slot
has been entered, availability is `null` and recommendations are
`slot_required`; the payload must not contain a guessed neutral probability.

The derived `timing_status` describes the clock. With a known slot, a null
next pick can mean your last turn, that you have no later pick or that the
draft is complete. The board stops suggesting players after your final turn.
See the [metric reference](METRIC_REFERENCE.md) for an example.

The payload is a validated decision aid generated from the current input
snapshot. Missing canonical comparative metrics, projections, scarcity, or
timing inputs are rejected by the service and are not converted to zeros.
