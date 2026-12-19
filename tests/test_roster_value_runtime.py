"""Independent small-pool enumeration and request-local reuse checks."""

from itertools import combinations, permutations

import pandas as pd
import pytest

from ffbayes.draft_2026.decision import roster_value
from ffbayes.draft_2026.rules import RosterRules, SlotRule


def _reference(frame, rules, mine, taken, anchors):
    """Enumerate legal player assignments and all possible final rosters."""
    positions = dict(zip(frame.espn_id, frame.position))
    scores = {
        row.espn_id: max(row.projected_points - anchors.get(row.position, 0.0), 0.0)
        if row.position in rules.positions
        else 0.0
        for row in frame.itertuples()
    }
    slots = [slot.eligible_positions for slot in rules.slots for _ in range(slot.count)]

    def lineup(ids):
        return max(
            (len(selected), sum(scores[i] for i in selected))
            for n in range(min(len(ids), len(slots)) + 1)
            for selected in permutations(ids, n)
            for groups in combinations(slots, n)
            if all(positions[i] in group for i, group in zip(selected, groups))
        )

    base = lineup(mine)[1]
    available = set(positions) - mine - taken
    rows = []
    for player, position in positions.items():
        gain = insurance = 0.0
        feasible = False
        if player in available and len(mine) < rules.roster_size:
            added = mine | {player}
            after = lineup(added)[1]
            gain = max(0.0, after - base)
            insurance = 0.05 * (scores[player] - gain)
            feasible = position in rules.positions and any(
                lineup(added.union(rest))[0] == len(slots)
                for rest in combinations(
                    available - {player}, rules.roster_size - len(added)
                )
            )
        rows.append(
            dict(
                espn_id=player,
                marginal_usable_points=max(0.0, gain + insurance),
                starter_slot_gain=gain,
                bench_insurance_value=insurance,
                replacement_anchor=anchors.get(position, 0.0),
                roster_feasible=feasible,
                roster_value_version='roster-marginal-v1',
            )
        )
    return pd.DataFrame(rows).set_index('espn_id')


def _pool():
    return pd.DataFrame(
        {
            'espn_id': pd.array([8, 2, 3, 1, 5, -6, 7, 9], dtype='Int64'),
            'position': ['RB', 'WR', 'RB', 'QB', 'WR', 'DST', 'K', 'QB'],
            'projected_points': [12.0, 12.0, 12.0, 17.0, 5.0, 7.0, 99.0, 7.0],
            'unused': pd.array([None] * 8, dtype='Float64'),
        }
    )


@pytest.mark.parametrize(
    'mine,taken',
    [
        (set(), set()),
        ({3}, {2}),
        ({3, 1}, {-6}),
        ({1, 9, 8}, set()),
        ({3, -6, 1, 2}, set()),
        (set(), {1, 2, 3, 7, 8, 9}),
        (set(), {1, 2, 3, 5, -6, 7, 8, 9}),
    ],
)
def test_every_candidate_matches_enumeration_across_calls(mine, taken):
    frame = _pool()
    anchors = {'RB': 5.0, 'WR': 5.0, 'QB': 7.0, 'DST': 4.0}
    for last in ('DST', 'QB', 'DST'):
        rules = RosterRules(
            2,
            (
                SlotRule('FLEX', 1, ('WR', 'RB')),
                SlotRule('SF', 1, ('QB', 'RB', 'WR')),
                SlotRule(last, 1, (last,)),
            ),
            1,
            0,
        )
        for points in (12.0, 22.0):
            frame.loc[0, 'projected_points'] = points
            control = frame.copy(deep=True)
            actual = roster_value.calculate_marginal_roster_value(
                frame, rules, your_ids=mine, taken_ids=taken, replacement_levels=anchors
            )
            pd.testing.assert_frame_equal(
                actual, _reference(frame, rules, mine, taken, anchors), check_exact=True
            )
            pd.testing.assert_frame_equal(frame, control, check_exact=True)


def test_reuse_is_per_position_per_call(monkeypatch):
    checks = []
    original = roster_value.roster_is_feasible

    def count(roster, available, rules):
        checks.append(list(roster)[-1])
        return original(roster, available, rules)

    monkeypatch.setattr(roster_value, 'roster_is_feasible', count)
    rules = RosterRules(2, (SlotRule('FLEX', 1, ('RB', 'WR')),), 2, 0)
    for mine in ([], [3]):
        checks.clear()
        roster_value.calculate_marginal_roster_value(
            _pool(), rules, your_ids=mine, replacement_levels={}
        )
        assert sorted(checks) == ['RB', 'WR']


def test_original_bench_rounding_with_long_roster():
    frame = pd.DataFrame(
        dict(
            espn_id=range(1, 17),
            position=['RB'] * 16,
            projected_points=[1e16] + [1.0] * 15,
        )
    )
    rules = RosterRules(2, (SlotRule('RB', 1, ('RB',)),), 15, 0)
    result = roster_value.calculate_marginal_roster_value(
        frame, rules, your_ids=range(1, 16), replacement_levels={'RB': 0.0}
    )
    base_bench = frame.projected_points.iloc[:15].sum() - 1e16
    assert result.loc[16, 'bench_insurance_value'] == -0.05 * base_bench


@pytest.mark.parametrize('fault', ['missing', 'all_null', 'duplicate', 'conflict'])
def test_prior_valid_call_cannot_mask_invalid_pool_or_state(fault):
    rules = RosterRules(2, (SlotRule('FLEX', 1, ('RB', 'WR')),), 2, 0)
    frame = _pool()
    kwargs = dict(your_ids=[3], replacement_levels={})
    roster_value.calculate_marginal_roster_value(frame, rules, **kwargs)
    if fault == 'missing':
        del frame['projected_points']
    elif fault == 'all_null':
        frame['projected_points'] = float('nan')
    elif fault == 'duplicate':
        frame.loc[0, 'espn_id'] = 2
    else:
        kwargs['taken_ids'] = [3]
    with pytest.raises(ValueError):
        roster_value.calculate_marginal_roster_value(frame, rules, **kwargs)
