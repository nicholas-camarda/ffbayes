from __future__ import annotations

import pandas as pd
import pytest

from ffbayes.draft_2026.sources import (
    CoverageRequirements,
    SemanticInputError,
    fetch_espn_player_payload,
    parse_espn_player_payload,
    reconcile_current_players,
    validate_source_coverage,
)


class _Response:
    status_code = 200
    content = b'{"players": []}'

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, object]:
        return {'players': []}


class _Session:
    def get(self, *args: object, **kwargs: object) -> _Response:
        return _Response()


def test_espn_manifest_records_cache_off_provenance() -> None:
    _, manifest = fetch_espn_player_payload(2026, session=_Session())

    assert manifest['cache_mode'] == 'off'
    assert manifest['http_status'] == 200
    assert manifest['season'] == 2026


def _entry(
    player_id: int,
    name: str,
    position_id: int,
    *,
    active: bool = True,
    pro_team_id: int = 1,
    season: int = 2026,
    adp: float | None = 25.0,
    projected_points: float = 200.0,
) -> dict:
    ownership: dict[str, int | float] = {'date': 1_787_400_000_000}
    if adp is not None:
        ownership['averageDraftPosition'] = adp
    return {
        'player': {
            'id': player_id,
            'fullName': name,
            'active': active,
            'proTeamId': pro_team_id,
            'defaultPositionId': position_id,
            'ownership': ownership,
            'draftRanksByRankType': {'PPR': {'rank': 25}},
            'stats': [
                {
                    'seasonId': season,
                    'statSourceId': 1,
                    'statSplitTypeId': 0,
                    'scoringPeriodId': 0,
                    'appliedTotal': projected_points,
                    'stats': {'3': 4000.0, '4': 30.0},
                }
            ],
        }
    }


def test_parse_espn_payload_rejects_noncurrent_and_historical_entries() -> None:
    payload = {
        'players': [
            _entry(1, 'Current Runner', 2),
            _entry(2, 'Retired Legend', 1, active=False),
            _entry(3, 'Historical Only', 1, pro_team_id=0),
            _entry(4, 'Wrong Season', 3, season=2025),
        ]
    }

    parsed = parse_espn_player_payload(payload, season=2026)

    assert parsed['name'].tolist() == ['Current Runner']
    assert parsed['position'].tolist() == ['RB']
    assert parsed.loc[0, 'projection_season'] == 2026


def test_current_roster_reconciliation_excludes_retired_without_blacklist() -> None:
    espn = parse_espn_player_payload(
        {
            'players': [
                _entry(101, 'Active Quarterback', 1),
                _entry(102, 'Retired Quarterback', 1),
                _entry(103, 'Rookie Quarterback', 1, pro_team_id=13),
                _entry(200, 'Bills D/ST', 16),
            ]
        },
        season=2026,
    )
    roster = pd.DataFrame(
        {
            'espn_id': [101, 102, None],
            'full_name': [
                'Active Quarterback',
                'Retired Quarterback',
                'Rookie Quarterback',
            ],
            'position': ['QB', 'QB', 'QB'],
            'team': ['BUF', None, 'LV'],
            'status': ['ACT', 'RET', 'RES'],
            'season': [2026, 2026, 2026],
        }
    )

    current = reconcile_current_players(espn, roster, season=2026)

    assert set(current['name']) == {
        'Active Quarterback',
        'Rookie Quarterback',
        'Bills D/ST',
    }
    assert not current['name'].str.contains('Retired').any()


def test_reconciliation_rejects_name_match_with_conflicting_position_or_team() -> None:
    espn = parse_espn_player_payload(
        {
            'players': [
                _entry(301, 'Cross Position', 2, pro_team_id=1),
                _entry(302, 'Cross Team', 1, pro_team_id=1),
                _entry(303, 'Stable ID Match', 3, pro_team_id=2),
                _entry(304, 'Bills D/ST', 16, pro_team_id=2),
            ]
        },
        season=2026,
    )
    roster = pd.DataFrame(
        {
            'espn_id': [None, None, 303],
            'full_name': ['Cross Position', 'Cross Team', 'Stable ID Match'],
            'position': ['WR', 'QB', 'WR'],
            'team': ['ATL', 'BUF', 'BUF'],
            'status': ['ACT', 'ACT', 'ACT'],
            'season': [2026, 2026, 2026],
        }
    )

    current = reconcile_current_players(espn, roster, season=2026)

    assert set(current['name']) == {'Stable ID Match', 'Bills D/ST'}


def test_reconciliation_accepts_nflverse_arizona_alias_for_espn_team_id_22() -> None:
    espn = parse_espn_player_payload(
        {'players': [_entry(401, 'Carson Beck', 1, pro_team_id=22)]}, season=2026
    )
    roster = pd.DataFrame(
        {
            'espn_id': [None],
            'full_name': ['Carson Beck'],
            'position': ['QB'],
            'team': ['AZ'],
            'status': ['RES'],
            'season': [2026],
        }
    )

    current = reconcile_current_players(espn, roster, season=2026)

    assert current['name'].tolist() == ['Carson Beck']


def test_projection_coverage_fails_closed_for_truncated_pool() -> None:
    frame = pd.DataFrame(
        {
            'espn_id': list(range(1, 41)),
            'name': [f'Player {i}' for i in range(40)],
            'position': ['QB'] * 10 + ['RB'] * 10 + ['WR'] * 10 + ['TE'] * 10,
            'projected_points': [200.0] * 40,
            'adp': list(range(1, 41)),
            'adp_updated_at': [pd.Timestamp('2026-08-22', tz='UTC')] * 40,
            'projection_season': [2026] * 40,
            'eligibility_status': ['current'] * 40,
        }
    )

    production = CoverageRequirements.production()
    requirements = CoverageRequirements(
        minimum_players={position: 0 for position in production.minimum_players},
        minimum_projections=production.minimum_projections,
        market_top_n=production.market_top_n,
        minimum_market_fraction=production.minimum_market_fraction,
        max_market_age_days=production.max_market_age_days,
    )
    with pytest.raises(SemanticInputError, match='Projection coverage'):
        validate_source_coverage(frame, 2026, requirements)


def test_adp_coverage_fails_closed_without_neutral_substitution() -> None:
    requirements = CoverageRequirements(
        minimum_players={'QB': 1, 'RB': 1, 'WR': 1, 'TE': 1, 'K': 1, 'DST': 1},
        minimum_projections={'QB': 1, 'RB': 1, 'WR': 1, 'TE': 1, 'K': 1, 'DST': 1},
        market_top_n=6,
        minimum_market_fraction=0.9,
        max_market_age_days=7,
    )
    frame = pd.DataFrame(
        {
            'espn_id': list(range(1, 7)),
            'name': list('ABCDEF'),
            'position': ['QB', 'RB', 'WR', 'TE', 'K', 'DST'],
            'projected_points': [200, 190, 180, 170, 160, 150],
            'adp': [1.0, None, None, None, None, None],
            'adp_updated_at': [pd.Timestamp('2026-08-22', tz='UTC')] * 6,
            'projection_season': [2026] * 6,
            'eligibility_status': ['current'] * 6,
        }
    )

    with pytest.raises(SemanticInputError, match='ADP coverage'):
        validate_source_coverage(
            frame, 2026, requirements, as_of=pd.Timestamp('2026-08-22', tz='UTC')
        )


def test_coverage_rejects_missing_stable_player_identity() -> None:
    requirements = CoverageRequirements(
        minimum_players={'QB': 1, 'RB': 1, 'WR': 1, 'TE': 1, 'K': 1, 'DST': 1},
        minimum_projections={'QB': 1, 'RB': 1, 'WR': 1, 'TE': 1, 'K': 1, 'DST': 1},
        market_top_n=6,
        minimum_market_fraction=1.0,
        max_market_age_days=7,
    )
    frame = pd.DataFrame(
        {
            'name': list('ABCDEF'),
            'position': ['QB', 'RB', 'WR', 'TE', 'K', 'DST'],
            'projected_points': [200, 190, 180, 170, 160, 150],
            'adp': [1.0] * 6,
            'adp_updated_at': [pd.Timestamp('2026-08-22', tz='UTC')] * 6,
            'projection_season': [2026] * 6,
            'eligibility_status': ['current'] * 6,
        }
    )

    with pytest.raises(SemanticInputError, match='espn_id'):
        validate_source_coverage(
            frame, 2026, requirements, as_of=pd.Timestamp('2026-08-22', tz='UTC')
        )


def _market_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            'espn_id': [1, 2, -16003],
            'name': ['A', 'B', 'C'],
            'position': ['QB', 'WR', 'DST'],
            'projected_points': [100.0, 80.0, 0.0],
            'projection_season': [2026] * 3,
            'eligibility_status': ['current'] * 3,
            'market_rank_ppr': [1, 2, 3],
            'adp': [10.0, 10.0, 30.0],
            'adp_updated_at': ['2026-08-22T12:00:00Z'] * 3,
        }
    )


def _validate_market(frame: pd.DataFrame) -> dict:
    return validate_source_coverage(
        frame,
        2026,
        CoverageRequirements(
            {'QB': 1, 'WR': 1, 'DST': 1}, {'QB': 1, 'WR': 1, 'DST': 1}, 1, 1, 7
        ),
        as_of=pd.Timestamp('2026-08-22T12:00:00Z'),
    )


@pytest.mark.parametrize(
    ('column', 'bad', 'error'),
    [
        ('adp', float('inf'), 'ADP'),
        ('adp', float('nan'), 'ADP'),
        ('adp', 0, 'ADP'),
        ('adp', -1, 'ADP'),
        ('adp', True, 'ADP'),
        ('adp_updated_at', '2026-08-22T12:00:01Z', 'future'),
        ('adp_updated_at', '2026-08-15T11:59:59Z', 'stale'),
        ('adp_updated_at', 'bad', 'timestamps'),
        ('espn_id', 0, 'espn_id'),
        ('espn_id', -2.5, 'espn_id'),
        ('espn_id', float('inf'), 'espn_id'),
        ('espn_id', True, 'espn_id'),
        ('espn_id', '1', 'espn_id'),
        ('projected_points', float('inf'), 'Projection'),
        ('projected_points', True, 'Projection'),
    ],
)
def test_coverage_checks_eligible_rows_beyond_top_market_slice(
    column, bad, error
) -> None:
    frame = _market_frame()
    frame[column] = frame[column].astype(object)
    frame.at[2, column] = bad
    with pytest.raises(SemanticInputError, match=error):
        _validate_market(frame)


def test_source_rejects_flat_adp_but_accepts_partial_ties_and_signed_defenses() -> None:
    frame = _market_frame()
    assert _validate_market(frame)['status'] == 'passed'
    frame['adp'] = 10.0
    with pytest.raises(SemanticInputError, match='flat'):
        _validate_market(frame)


@pytest.mark.parametrize('bad_id', [True, 3.5, 0])
def test_payload_validates_identity_before_coercion(bad_id) -> None:
    with pytest.raises(SemanticInputError, match='espn_id'):
        parse_espn_player_payload(
            {'players': [_entry(bad_id, 'Bad Identity', 1)]}, 2026
        )


@pytest.mark.parametrize('kind', ['season', 'empty season'])
def test_payload_rejects_ambiguous_or_malformed_projections(kind) -> None:
    player = _entry(1, 'Player One', 1)
    other = _entry(2, 'Player Two', 1)
    stats = player['player']['stats']
    season = stats[0]
    if kind == 'season':
        stats.append(dict(season))
    else:
        season['stats'] = {}
    with pytest.raises(SemanticInputError, match='[Pp]rojection'):
        parse_espn_player_payload({'players': [player, other]}, 2026)


def test_payload_keeps_week_labels_bound_to_sorted_sparse_projection_records() -> None:
    entry = _entry(-16001, 'Defense', 16)
    stats = entry['player']['stats']
    stats[0]['stats'] = {'80': 0}
    stats[0]['appliedTotal'] = 0
    for period, value in [(3, 4), (1, 0)]:
        stats.append(
            {
                **stats[0],
                'statSplitTypeId': 1,
                'scoringPeriodId': period,
                'stats': {'80': value},
            }
        )
    parsed = parse_espn_player_payload({'players': [entry]}, 2026).iloc[0]
    assert parsed['espn_id'] == -16001
    assert parsed['projection_stats'] == {'80': 0}
    assert parsed['weekly_projection_periods'] == [1, 3]
    assert parsed['weekly_projection_stats'] == [{'80': 0}, {'80': 4}]


def test_flat_adp_is_rejected_at_production_position_depth() -> None:
    production = CoverageRequirements.production()
    rows = []
    for position, count in production.minimum_players.items():
        for _ in range(count):
            player_id = len(rows) + 1
            rows.append(
                {
                    'espn_id': -player_id if position == 'DST' else player_id,
                    'name': f'Player {player_id}',
                    'position': position,
                    'projection_season': 2026,
                    'projected_points_standard': 0,
                    'eligibility_status': 'current',
                    'adp': 100,
                    'adp_updated_at': '2026-08-22T12:00:00Z',
                }
            )
    frame = pd.DataFrame(rows)
    as_of = pd.Timestamp('2026-08-22T12:00:00Z')
    with pytest.raises(SemanticInputError, match='flat'):
        validate_source_coverage(frame, 2026, production, as_of=as_of)
    frame.at[0, 'adp'] = 99
    report = validate_source_coverage(frame, 2026, production, as_of=as_of)
    assert report['position_counts'] == dict(production.minimum_players)
    assert report['projection_counts'] == dict(production.minimum_projections)
    assert report['market_top_n'] == 200
    assert report['market_coverage'] == 1


@pytest.mark.parametrize(
    ('extra_period', 'extra_stats', 'bonus_error'),
    [
        (2, {}, None),
        (1, {'3': 401}, 'duplicate'),
        (1.5, {'3': 402}, 'invalid'),
        (2, {'3': 403}, 'coverage'),
        (2, [], 'stats'),
        (1, {}, 'duplicate'),
    ],
)
def test_weekly_validation_runs_only_for_reconciled_bonus_scoring(
    extra_period, extra_stats, bonus_error
):
    from test_draft_2026_engine import _profile

    from ffbayes.draft_2026.engine import score_projections

    current = _entry(1, 'Current Quarterback', 1)
    discarded = _entry(2, 'Discarded Quarterback', 1)
    for entry, periods in (
        (current, [(1, {'3': 400}), (extra_period, extra_stats)]),
        (discarded, [(2, {})]),
    ):
        records = entry['player']['stats']
        for period, stats in periods:
            records.append(
                {
                    **records[0],
                    'statSplitTypeId': 1,
                    'scoringPeriodId': period,
                    'stats': stats,
                }
            )
    parsed = parse_espn_player_payload({'players': [current, discarded]}, 2026)
    roster = pd.DataFrame(
        {
            'espn_id': [1],
            'full_name': ['Current Quarterback'],
            'season': [2026],
            'status': ['ACT'],
        }
    )
    eligible = reconcile_current_players(parsed, roster, 2026)
    assert eligible['espn_id'].tolist() == [1]
    assert score_projections(eligible, _profile())['projected_points'].tolist() == [280]
    profile = _profile(
        bonuses=[{'stat_id': '3', 'threshold': 300, 'points': 3, 'scope': 'weekly'}],
        expected_weekly_periods={'1': [1]},
    )
    if bonus_error is None:
        assert score_projections(eligible, profile)['projected_points'].tolist() == [
            283
        ]
        missing = _profile(
            bonuses=profile.bonuses, expected_weekly_periods={'1': [1, 2]}
        )
        with pytest.raises(SemanticInputError, match='coverage'):
            score_projections(eligible, missing)
    else:
        with pytest.raises(SemanticInputError, match=bonus_error):
            score_projections(eligible, profile)


@pytest.mark.parametrize(('values', 'expected'), [
    ([10, 10, 30], 'Most frequent ADP 10 · 2/3 eligible (66.7%)'),
    ([30, 20, 10], '3 ADP values tied · 1/3 eligible each (33.3%)'),
    ([10, 10, float('inf')], 'Most frequent ADP 10 · 2/3 eligible (66.7%)'),
    ([None, 0, -1], 'No valid ADP'),
    (None, 'ADP coverage is missing'),
])
def test_combined_market_failures(values, expected):
    frame = _market_frame()
    if values is None:
        del frame['adp']
    else:
        frame['adp'] = values
    frame['adp_updated_at'] = ['bad', '2026-08-01', '2026-09-01']
    with pytest.raises(SemanticInputError) as error:
        validate_source_coverage(
            frame, 2026, CoverageRequirements.production(), as_of=pd.Timestamp('2026-08-22')
        )
    for detail in ('Current-player coverage', 'Projection coverage', expected,
                   'stale', 'future', 'missing or invalid'):
        assert detail in str(error.value)


def test_missing_market_dates_with_flat_values():
    frame = _market_frame().drop(columns='adp_updated_at')
    frame['adp'] = 5
    with pytest.raises(SemanticInputError) as error:
        _validate_market(frame)
    assert 'flat' in str(error.value) and 'timestamps' in str(error.value)


def test_age_limit_uses_roster_fetch_after_player_fetch():
    frame = _market_frame()
    fetched = pd.Timestamp(frame['adp_updated_at'][0])
    requirements = CoverageRequirements({}, {}, 1, 1, 7)
    boundary = fetched + pd.Timedelta(days=7)
    assert validate_source_coverage(
        frame, 2026, requirements, as_of=boundary, player_fetched_at=fetched
    ) == _validate_market(frame)
    with pytest.raises(SemanticInputError, match='stale'):
        validate_source_coverage(
            frame, 2026, requirements, as_of=boundary + pd.Timedelta(seconds=1),
            player_fetched_at=fetched,
        )
