# Draft methods and worked examples

[Scoring](#scoring) · [Replacement](#roster-demand-and-replacement) · [Ranking](#value-and-scarcity) · [Timing](#adp-timing) · [Roster fit](#roster-aware-utility) · [Outputs](#output-map)

The dashboard values come from `src/ffbayes/draft_2026/engine.py`. A profile
changes the scoring weights, roster demand, FLEX allocation, bench demand, and
snake-pick timing.

A fresh board uses ESPN player projections and average draft position (ADP)
matched to the nflverse roster. [Input checks](TECHNICAL_DEEP_DIVE.md#1-input-and-validation-sequence)
cover season, identity, depth and market freshness. Replay checks freshness
at the original fetch. The [demo](DEMO.md#pick-1) generates its own projections,
ADP and identities, then uses the same scoring, ranking and action code.

## Scoring

For player *i*, projected fantasy points are:

```text
P_i = Σ_s projection_{i,s} × scoring_weight_s + configured bonus points
```

Position-specific scoring overrides replace the global weight for that stat.
A missing category in a valid sparse stat line contributes zero. An empty
line, invalid supplied stat or negative total blocks scoring. [Weekly bonuses](TECHNICAL_DEEP_DIVE.md#3-weekly-bonus-inputs)
require verified coverage. For example, 80 catches add 40 points at half
PPR and 80 at full PPR. A wrong reception weight can change the order even
when the projections match.

## Roster demand and replacement

Base demand for position *p* is:

```text
base_p = starter_slots_p × team_count
```

FLEX demand is allocated greedily across the profile's eligible positions by
the next projected player after base demand. Bench demand is allocated across
QB/RB/WR/TE in current ADP order. The final demand is base starters plus FLEX
allocation plus bench allocation. Bench demand is restricted to positions
that can start in this format. If a position is eligible only through an
overlapping group but receives zero allocated demand, it uses the shared
group replacement boundary rather than a zero-point baseline.

The replacement level for position *p* is the projected score at the final
demand index:

```text
R_p = sorted_projected_points_p[final_demand_p - 1]
```

A position with demand needs a player beyond that index and at least two
distinct projections with at least one nonzero score. For example, ten teams starting two RBs need
20 before FLEX or bench. If those add 28 more, RB48 sets replacement.
That boundary stays fixed as picks come off the board.

## Value and scarcity

Value over replacement is:

```text
VOR_i = P_i - R_position(i)
```

In the demo, Birch projects for 305.0 points against an RB boundary of
138.3, giving 166.7 VOR after rounding. Lake scores fewer points but sits
166.4 above his own WR boundary. Small changes in scoring could flip the pair.

Scarcity adds the drops from the starter and final demand ranks to five
places deeper (or the last player). Drops of 8 and 12 give every player at
that position a scarcity of 20. **Positional cliffs** instead locates the
largest adjacent drop among available, draftable players by projected points.
A cliff after WR8 matters less if you expect to choose among the first three.

The model divides VOR and scarcity by their respective board-wide population
standard deviations (minimum divisor 1), adds VOR's scaled value to one
quarter of scarcity's and ranks higher totals first. The board then blends model rank (60%) and ADP rank
(40%) into `board_priority`. Lower numbers rank first. This market blend keeps
the initial board responsive to both league-adjusted value and current draft cost.
Model rank 5 and market rank 15 give priority 9 and a market gap of 10
places. That gap flags disagreement worth checking against late news.
After your first **Mine**, [marginal utility](#roster-aware-utility) determines
priority and the static blend breaks ties. `board_priority` then records that order.

## ADP timing

The target is your first turn strictly after the displayed overall pick.
Each market row needs a positive ADP dated within the seven days ending at
validation. The feed must contain at least two distinct ADPs.

For an explicit snake-draft next pick *q*, availability uses a normal
approximation centered at ADP with:

```text
σ = max(6, 0.18 × ADP)
availability = 1 - Φ((q - ADP) / σ)
```

Here Φ is the standard normal cumulative distribution. In the demo, Birch
has ADP 3.8 and a spread of 6 picks. At pick 2 the next target is 19,
about 2.53 standard deviations later. The upper tail is about 0.56%,
displayed as 1%. The curve ignores survival to the current pick, opponent
rosters and runs on a position. Read it as a timing heuristic.

When you own the current and immediately following picks, eligible available
players show `back_to_back` with null availability. Otherwise, when a later
pick exists, the heuristic gives `draft_now` below `0.35` availability
and `can_wait` at or above it. A missing estimate remains null. The board shows
`slot_required` for an unknown slot, `last_turn` on your final turn and
`no_later_pick` while others finish. After the final selection it shows
`draft_complete` and stops recommending players.

| Display | What to do |
| --- | --- |
| Draft slot required | Set your slot under League & clock to get timing. |
| Draft now / Can wait | Compare the unrounded estimate with 35%. Even 40% means the player is more likely gone than available under this heuristic. |
| Back-to-back picks | At 10 and 11 in slot 10, no opponent intervenes. Recheck fit after pick 10. |
| Your last turn | Choose for roster fit without a later estimate. |
| No later pick | Your turns are over. Record the remaining opponents. |
| Draft complete | Review ownership and export. |

In a ten-team, sixteen-round snake draft, slot nine picks at 152 in the
last round. There is no later turn at which to estimate availability.
Picks 153 through 160 still count toward the other teams' rosters.

## Draft state

`available`, `taken`, and `mine` are keyed by stable ESPN IDs. A player cannot
be both taken and yours, and unknown IDs are rejected. Queue state is retained
per profile by the dashboard service.

## Interpretation

These are descriptive decision-support metrics. They are not causal effects,
calibrated win probabilities, or guarantees about future performance. A
blocked or unavailable metric means it was not estimable from valid inputs. It
does not mean a measured zero relationship.

## Roster-aware utility

Let `v_i = max(projected_points_i - replacement_level_i, 0)`. Define `L(R)`
as the maximum legal sum of these values across starter slots for roster R.
The current heuristic is `U(R) = L(R) + 0.05 * (sum(v_i in R) - L(R))`.
`marginal_usable_points` is `U(R + candidate) - U(R)`. These units measure roster utility above replacement. `starter_slot_gain` is the change in L and
`bench_insurance_value` is the change in the bench term. The 5% coefficient
is an uncalibrated insurance proxy, not an injury probability.

For example, a candidate worth 30 above replacement displacing a starter
worth 20 adds 10 to the lineup and 1 for the displaced bench player, or
11 total. If the candidate only reaches the bench, the gain is 1.5.
The discount can understate depth when starters miss time. The lineup assignment handles overlapping slot groups
exactly. League-wide replacement demand still uses a heuristic allocation of
overlapping groups, so it does not model opponents or future draft choices.

`is_available` records ownership. `is_draftable` additionally requires a
supported position and enough remaining roster capacity and player supply to
complete starters. A full roster has no draftable candidates. Rows remain
visible after selection or queueing even when they leave the top 100 ranks.

`projection_gap` is the primary player's projection minus the alternative's,
floored at zero. A zero can mean the alternative projects higher. The old
`expected_regret` field remains as a compatibility alias, not decision-theoretic
regret. `position_run_risk` remains a scaled scarcity proxy. Neither field
estimates a calibrated probability. The UI labels the former as Projection gap.

## Generic slot groups

Optional `slot_eligibility` maps each positive roster group to eligible player
positions. For example, use `FLEX: [RB, WR, TE]` and
`SUPERFLEX: [QB, RB, WR, TE]` alongside their separate counts in `roster_slots`.
Include entries for positive fixed-position groups too. K/DST can be zero or
omitted. Existing profiles serialize identically when the optional field is
absent, preserving their saved-draft profile digest. Changing actual settings
still invalidates a checkpoint as intended.

## Output map

| Question | Where to look |
| --- | --- |
| Who fits and why? | **Best fit** and **Why this pick & alternatives** use `analytics.recommendation`. |
| What changed? | The board JSON contains `decision_table` for all players and `runtime_state` for the clock, picks and queue. |
| Who did I draft? | Open `summary.txt` beside the [private snapshot](DASHBOARD_OPERATOR_GUIDE.md#run-artifacts) and compare recorded picks with the platform. |
| Which inputs were checked? | `diagnostics.json` shows coverage. `manifest.json` identifies code and inputs. Complete coverage can still miss news after the fetch. |
| Can I restart? | `replay.json` documents state and verification. Keep the [input package and checkpoints](DATA_LINEAGE_AND_PATHS.md#paths) to resume. |

The model covers snake redraft. It does not estimate weekly outcomes or
fit a Bayesian forecast. See [baseline evaluation](EVALUATION_BASELINES.md)
for the scope of synthetic comparisons.
