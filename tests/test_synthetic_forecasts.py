from collections import Counter
from dataclasses import replace
from datetime import timedelta
from statistics import NormalDist

import pytest

from ffbayes.evaluation.synthetic_forecasts import (
    _evaluate,
    _fixture,
    evaluate_synthetic,
)


@pytest.fixture(scope='module')
def report():
    return evaluate_synthetic()


def test_turns_and_risk_sets(report):
    assert report['status'] == 'synthetic_unverified'
    assert report == evaluate_synthetic()
    assert len(report['timing']) == 164
    assert Counter(r['status'] for r in report['turns']) == {
        'active': 20,
        'back_to_back': 8,
        'last_turn': 14,
    }
    turns = [t for t in report['turns'] if t['draft'] == 'toy-2001']
    assert [t['target'] for t in turns] == [6, 5, 4, 9, 8, 7, None, None, None]
    assert [t['current'] for t in turns if t['status'] == 'back_to_back'] == [3, 6]
    rows = [r for r in report['timing'] if r['draft'] == 'toy-2001']
    assert Counter(r['current'] for r in rows) == {1: 9, 2: 8, 4: 6, 5: 5}
    at_two = {r['player']: r for r in rows if r['current'] == 2}
    assert set(at_two) == {3, 4, 5, 6, -7, -8, -9, -10}
    assert {i for i, r in at_two.items() if r['observed']} == {5, 6, -7, -8, -9, -10}
    assert at_two[5]['baseline'] == 1
    assert at_two[5]['live'] == 0.5
    assert at_two[5]['live_brier'] == 0.25
    assert at_two[3]['live'] == pytest.approx(1 - NormalDist(2.68, 6).cdf(5))
    assert at_two[3]['live'] < 0.35 < at_two[4]['live']
    assert [at_two[i]['side'] for i in (3, 4)] == ['below', 'at_or_above']
    assert at_two[4]['live_brier'] == pytest.approx(at_two[4]['live'] ** 2)
    assert at_two[-10]['observed'] == 1


def test_grouped_calibration_and_losses(report):
    def cell(key, **fields):
        (match,) = [
            r
            for r in report[key]
            if r['format'].startswith('3-team')
            and r['intervening'] == 2
            and fields.items() <= r.items()
        ]
        return match

    # Picks 2 and 5 leave eight and five alternatives. Two disappear each time.
    horizon = cell('horizons')
    assert horizon['rows'] == 26 and horizon['drafts'] == 2
    assert horizon['observed'] == pytest.approx(9 / 13)
    assert horizon['baseline_brier_by_draft'] == {'toy-2001': 0, 'toy-2002': 2 / 13}
    assert horizon['baseline_brier'] == pytest.approx(1 / 13)
    # Independent risk sets ordered by ADP. Only picks 4 and 5 trade places.
    losses = []
    for outcomes in ('00111111', '01011111'):
        for target, market, observed in (
            (5, [2.68, 2.70, 5, 6, 7, 8, 9, 10], outcomes),
            (8, [6, 7, 8, 9, 10], '00111'),
        ):
            losses.extend(
                (NormalDist(target, 6).cdf(adp) - int(y)) ** 2
                for adp, y in zip(market, observed, strict=True)
            )
    assert horizon['live_brier'] == pytest.approx(sum(losses) / 26)
    assert cell('baseline_calibration', baseline=1)['observed'] == pytest.approx(
        17 / 18
    )
    assert cell('baseline_calibration', baseline=0)['observed'] == pytest.approx(1 / 8)
    assert cell('live_calibration', side='below')['rows'] == 2
    assert cell('live_calibration', side='at_or_above')['observed'] == pytest.approx(
        18 / 24
    )
    assert {(r['format'][0], r['intervening']) for r in report['horizons']} == {
        ('3', 2),
        ('3', 4),
        ('4', 2),
        ('4', 4),
        ('4', 6),
    }


def test_season_points(report):
    assert len(report['errors']) == 46
    errors = {r['player']: r for r in report['errors'] if r['draft'] == 'toy-2001'}
    assert errors[1]['signed'] == 99
    assert errors[2]['absolute'] is errors[2]['signed'] is None
    assert errors[-8]['signed'] == -1 and errors[-8]['absolute'] == 1
    assert errors[-9]['adp_round'] == 3 and errors[-10]['adp_round'] == 4
    (rb,) = [
        r
        for r in report['points']
        if r['format'].startswith('3-team') and r['position'] == 'RB'
    ]
    assert (rb['rows'], rb['scored'], rb['missing']) == (6, 4, 2)
    assert rb['signed'] == rb['absolute'] == (99 + 1 + 99 + 2) / 4


DRAFTS = tuple(map(_fixture, range(2001, 2005)))
A, B, C, D = DRAFTS


def test_labels_never_change_timing_or_impute_missing(report):
    missing = tuple(replace(o, status='unverified', points=None) for o in A.outcomes)
    result = _evaluate(
        (
            replace(A, outcomes=missing),
            replace(B, outcomes=tuple(replace(o, draft=B.draft) for o in missing)),
            C,
            D,
        )
    )
    assert result['timing'] == report['timing']
    assert all(
        r['scored'] == 0 and r['signed'] is r['absolute'] is None
        for r in result['points']
        if r['format'].startswith('3-team')
    )


@pytest.mark.parametrize(
    'drafts',
    [
        (A, B, C),
        (A, A, C, D),
        (A, B, C, D, D),
        (
            A,
            replace(
                B,
                picks=tuple(
                    replace(p, draft=B.draft, at=p.at.replace(year=B.season))
                    for p in A.picks
                ),
            ),
            C,
            D,
        ),
    ],
)
def test_requires_distinct_complete_drafts(drafts):
    with pytest.raises(ValueError, match='coverage|repeated'):
        _evaluate(drafts)


@pytest.mark.parametrize(
    'change,reason',
    [
        (dict(status='verified'), 'identity'),
        (dict(teams=4), 'identity'),
        (dict(known_at=A.cutoff - timedelta(days=8)), 'snapshot'),
        (dict(known_at=A.picks[-1].at), 'snapshot'),
        (dict(cutoff=A.picks[0].at), 'sequence'),
        (dict(known_at=A.known_at.replace(tzinfo=None)), 'UTC'),
        (dict(season_complete_at=None), 'UTC'),
        (dict(season_complete_at=A.cutoff), 'season'),
        (dict(outcome_scoring='other'), 'scoring'),
        (dict(picks=A.picks[:-1]), 'count'),
        (dict(picks=tuple(replace(p, draft=B.draft) for p in A.picks)), 'identity'),
        (dict(outcomes=B.outcomes), 'identity'),
        (dict(forecasts=B.forecasts), 'identity'),
        (dict(outcomes=A.outcomes[:-1]), 'coverage'),
        (dict(forecasts=A.forecasts[:-1]), 'coverage'),
        (dict(forecasts=tuple(replace(p, adp=1) for p in A.forecasts)), 'market'),
    ],
)
def test_reject_invalid_fixture(change, reason):
    with pytest.raises(ValueError, match=reason):
        _evaluate((replace(A, **change), B, C, D))


@pytest.mark.parametrize(
    'section,index,change,reason',
    [
        ('picks', 0, dict(team=2), 'sequence'),
        ('picks', 0, dict(overall=True), 'sequence'),
        ('picks', 1, dict(at=A.picks[0].at), 'sequence'),
        ('picks', 1, dict(player=1), 'identity'),
        ('picks', 1, dict(player=999), 'sequence'),
        ('picks', 1, dict(player=-10), 'roster'),
        ('forecasts', 0, dict(player=False), 'identity'),
        ('forecasts', 0, dict(player=2), 'identity'),
        ('forecasts', 0, dict(adp=float('nan')), 'forecast'),
        ('forecasts', 0, dict(projected=float('inf')), 'forecast'),
        ('outcomes', 1, dict(player=1), 'identity'),
        ('outcomes', 1, dict(points=0), 'outcome'),
        ('outcomes', 0, dict(points=1), 'outcome'),
        ('outcomes', 2, dict(points=None), 'outcome'),
    ],
)
def test_reject_conflicting_row(section, index, change, reason):
    rows = list(getattr(A, section))
    rows[index] = replace(rows[index], **change)
    with pytest.raises(ValueError, match=reason):
        _evaluate((replace(A, **{section: tuple(rows)}), B, C, D))


def test_later_picks_change_labels_only_until_they_occur(report):
    def predictions(draft):
        return {
            r['player']: (r['live'], r['baseline'], r['observed'])
            for r in report['timing']
            if r['draft'] == draft and r['current'] == 2
        }

    first, second = predictions(A.draft), predictions(B.draft)
    assert {i: v[:2] for i, v in first.items()} == {i: v[:2] for i, v in second.items()}
    assert {i for i in first if first[i] != second[i]} == {4, 5}
    with pytest.raises(TypeError):
        replace(A.forecasts[0], actual_points=100)
