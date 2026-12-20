"""Synthetic regression checks for reproducible paired drafts."""

import hashlib
import itertools
import json
import random
from pathlib import Path

import pandas as pd
import pytest

from ffbayes.draft_2026.league import LeagueProfile
from ffbayes.evaluation import baselines, rolling

EXAMPLE = Path(__file__).resolve().parents[1] / 'examples/evaluation_synthetic.json'
NAMES = (
    'adp',
    'provider_projection',
    'current_ffbayes',
    'legacy_ffbayes',
    'ffbayes_live',
    'roster_aware_vor',
)


def example():
    data = json.loads(EXAMPLE.read_bytes())
    return pd.DataFrame(data['players']), LeagueProfile.from_mapping(data['profile'])


def permutations(frame):
    yield frame.iloc[::-1].reset_index(drop=True)
    for seed in (13, 71):
        yield frame.iloc[random.Random(seed).sample(range(len(frame)), len(frame))]


@pytest.mark.parametrize('policy,opponent', list(itertools.product(NAMES, repeat=2)))
def test_bundled_histories(policy, opponent):
    frame, profile = example()

    def draft(rows):
        return baselines.simulate_snake_draft(
            rows, profile, policy=policy, opponent_policy=opponent
        )

    original = draft(frame)
    if opponent == 'adp':
        dynamic = policy in ('ffbayes_live', 'roster_aware_vor')
        ids = [1, 2, 3, 11, 21, 12, 22, 4] if dynamic else [1, 2, 3, 4, 11, 12, 21, 22]
        assert [pick.player_id for pick in original.picks] == ids
        assert original.metrics['focal_projected_points'] == (1000 if dynamic else 990)
        assert original.metrics['focal_starter_points'] == (730 if dynamic else 720)
    for rows in permutations(frame):
        other = draft(rows)
        for team, role in enumerate(('focal', 'opponent')):
            assert [p for p in original.picks if p.team_index == team] == [
                p for p in other.picks if p.team_index == team
            ], role
        assert other == original


@pytest.mark.parametrize('policy', NAMES)
def test_signed_ties(policy):
    frame, profile = example()
    data = profile.to_dict()
    data.update(
        roster_slots=dict(QB=0, RB=0, WR=0, TE=0, FLEX=0, DST=1, K=0), bench_slots=0
    )
    profile = LeagueProfile.from_mapping(data)
    defenses = frame.position.eq('DST')
    frame.loc[defenses, 'espn_id'] *= -1
    frame.loc[frame.espn_id <= -58, ['adp', 'projected_points']] = [1, 200]
    frame['projection_stats'] = [{'x': x} for x in frame.projected_points]
    for rows in (frame, *permutations(frame)):
        sim = baselines.simulate_snake_draft(
            rows, profile, policy=policy, opponent_policy=policy
        )
        assert sim.rosters == ((0, (-60,)), (1, (-59,)))


def test_shared_supply():
    policy = 'adp'
    data = json.loads(EXAMPLE.read_bytes())['profile']
    data.update(
        roster_slots=dict(QB=0, RB=0, WR=0, TE=0, DST=1, FLEX=1, SUPERFLEX=1),
        slot_eligibility=dict(
            DST=['DST'], FLEX=['RB', 'WR'], SUPERFLEX=['QB', 'RB', 'WR']
        ),
        bench_slots=0,
    )
    profile = LeagueProfile.from_mapping(data)
    # Two flex-eligible players for two teams. Taking both would strand one team.
    positions = {4: 'QB', 3: 'WR', 2: 'RB', 1: 'QB', -9: 'DST', -11: 'DST'}
    frame = pd.DataFrame(
        [
            dict(
                espn_id=i,
                position=pos,
                adp=2 if i == 4 else 1,
                projected_points=0,
                projection_stats={'x': 0},
            )
            for i, pos in positions.items()
        ]
    )
    for rows in (frame, *permutations(frame)):
        sim = baselines.simulate_snake_draft(
            rows, profile, policy=policy, opponent_policy=policy
        )
        assert [p.player_id for p in sim.picks] == [-11, -9, 1, 2, 4, 3]
        assert sim.rosters == ((0, (-11, 2, 4)), (1, (-9, 1, 3)))


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(',', ':')).encode()
    ).hexdigest()


def test_file_order_and_comparison_identity(tmp_path):
    data = json.loads(EXAMPLE.read_bytes())
    source = tmp_path / 'in.json'

    def run(index, raw):
        source.write_bytes(raw)
        target = tmp_path / f'{index}.json'
        assert (
            baselines.main(
                [
                    '--input',
                    str(source),
                    '--output',
                    str(target),
                    '--synthetic',
                    '--policy',
                    'legacy_ffbayes',
                    '--opponent-policy',
                    'roster_aware_vor',
                ]
            )
            == 0
        )
        report = json.loads(target.read_bytes())
        assert (
            report['manifest']['input_file_sha256'] == hashlib.sha256(raw).hexdigest()
        )
        return report

    original = run(0, EXAMPLE.read_bytes())
    compact = run(1, json.dumps(data).encode())
    data['players'].reverse()
    reversed_report = run(2, json.dumps(data).encode())
    m = original['manifest']
    assert m['input_sha256'] == compact['manifest']['input_sha256']
    assert m['input_sha256'] != reversed_report['manifest']['input_sha256']
    assert m['players_sha256'] == digest(data['players'][::-1])
    assert m['profile_sha256'] == digest(
        LeagueProfile.from_mapping(data['profile']).to_dict()
    )
    for report in (compact, reversed_report):
        assert report['simulations'] == original['simulations']
        assert report['manifest']['comparison_sha256'] == m['comparison_sha256']
    data['league_profile'] = dict(data['profile'], bench_slots=2)
    source.write_text(json.dumps(data))
    target = tmp_path / 'conflict.json'
    with pytest.raises(baselines.EvaluationInputError, match='conflicting'):
        baselines.main(['--input', str(source), '--output', str(target), '--synthetic'])
    assert not target.exists()


def test_comparison_binds_scenario_and_code(monkeypatch):
    frame, profile = example()

    def manifest(rows=frame, league=profile, policies=('current_ffbayes',), **kwargs):
        return baselines.evaluate_baselines(
            rows, league, synthetic=True, policies=policies, **kwargs
        ).manifest

    original = manifest()
    assert 'input_file_sha256' not in original
    changed = frame.copy()
    changed.loc[0, 'adp'] = 1.1
    new_profile = LeagueProfile.from_mapping(dict(profile.to_dict(), bench_slots=0))
    for other in (
        manifest(changed),
        manifest(league=new_profile),
        manifest(seed=1),
        manifest(focal_team=1),
        manifest(policies=('legacy_ffbayes',)),
        manifest(opponent_policy='legacy_ffbayes'),
    ):
        assert other['comparison_sha256'] != original['comparison_sha256']
    with pytest.raises(baselines.EvaluationInputError, match='focal policy'):
        manifest(policies=())
    with pytest.raises(baselines.EvaluationInputError, match='missing'):
        manifest(frame.drop(columns='adp'))

    read = Path.read_bytes
    frozen = Path(baselines.static_v1.__file__).resolve()
    monkeypatch.setattr(
        Path, 'read_bytes', lambda path: read(path) + (b'\n' if path == frozen else b'')
    )
    stale = manifest()
    assert stale['code_sha256'] != original['code_sha256']
    assert stale['comparison_sha256'] != original['comparison_sha256']


def test_frozen_aliases_do_not_rank_with_live_board(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail('frozen rank called the live draft board')

    monkeypatch.setattr(baselines, 'build_draft_board', unexpected)
    frame, profile = example()
    sim = baselines.simulate_snake_draft(
        frame, profile, policy='legacy_ffbayes', opponent_policy='current_ffbayes'
    )
    assert [p.player_id for p in sim.picks] == [1, 2, 3, 4, 11, 12, 21, 22]


def scoring_case(override):
    data = json.loads(EXAMPLE.read_bytes())
    profile = data['profile']
    profile.update(roster_slots=dict(QB=1, RB=0, WR=0, TE=0, FLEX=0), bench_slots=0)
    keys = dict(a=1, b=1, c=1)
    reverse = dict(reversed(keys.items()))
    if override:
        profile['scoring_overrides'] = {'QB': keys}
        other = dict(profile, scoring_overrides={'QB': reverse})
    else:
        profile['scoring_items'] = keys
        other = dict(profile, scoring_items=reverse)
    rows = data['players'][:3]
    for row, stats in zip(rows, [(0.6, 0, 0), (0.1, 0.2, 0.3), (0.4, 0, 0)]):
        row.update(
            projection_stats=dict(zip(keys, stats)),
            projected_points=0.4 if row['espn_id'] == 3 else 0.6,
            adp=2 if row['espn_id'] == 3 else 1,
        )
    return profile, other, rows


@pytest.mark.parametrize('override', [False, True])
def test_effective_scoring_order_changes_comparison(override):
    first, second, rows = scoring_case(override)

    def run(data):
        return baselines.evaluate_baselines(
            pd.DataFrame(rows),
            LeagueProfile.from_mapping(data),
            policies=['provider_projection'],
            synthetic=True,
        )

    forward, backward = run(first), run(second)
    # Python 3.10 sums left to right. Newer runtimes can use compensated sums.
    expected = 2 if sum([0.1, 0.2, 0.3]) > 0.6 else 1
    assert forward.simulations[0].picks[0].player_id == expected
    assert backward.simulations[0].picks[0].player_id == 1
    assert (
        forward.manifest['comparison_sha256'] != backward.manifest['comparison_sha256']
    )
    assert run(dict(reversed(first.items()))) == forward
    if override:
        # Replacing an existing key never moves it behind appended keys.
        early = run(dict(first, scoring_overrides={'QB': dict(x=2, a=1, b=1, c=1)}))
        late = run(dict(first, scoring_overrides={'QB': dict(a=1, b=1, c=1, x=2)}))
        assert early == late
        assert early.manifest['scoring_key_order']['QB'] == ['x', 'a', 'b', 'c']
        assert early.manifest['scoring_key_order']['WR'] == ['x']


@pytest.mark.parametrize('case', ['base', 'override', 'overlap'])
def test_conflicting_profile_order(case, tmp_path):
    first, second, rows = scoring_case(case == 'override')
    if case == 'overlap':
        slots = dict(FLEX=['RB', 'WR'], SUPERFLEX=['QB', 'RB', 'WR'])
        first.update(
            roster_slots=dict(QB=0, RB=0, WR=0, TE=0, FLEX=1, SUPERFLEX=1),
            slot_eligibility=slots,
        )
        second = dict(first, slot_eligibility=dict(reversed(slots.items())))
        rows = json.loads(EXAMPLE.read_bytes())['players']
        first['scoring_items'] = second['scoring_items'] = {'x': 1}
    source = tmp_path / 'input.json'
    target = tmp_path / 'out.json'
    data = dict(profile=first, league_profile=second, players=rows)
    args = [
        '--input',
        str(source),
        '--output',
        str(target),
        '--synthetic',
        '--policy',
        'adp',
    ]
    source.write_text(json.dumps(data))
    with pytest.raises(baselines.EvaluationInputError, match='conflicting'):
        baselines.main(args)
    assert not target.exists()
    data['league_profile'] = dict(reversed(first.items()))
    source.write_text(json.dumps(data))
    assert baselines.main(args) == 0


INSTANT = '2026-08-22T12:00:00Z'
OFFSET = '2026-08-22T08:00:00-04:00'


def declared_input():
    data = json.loads(EXAMPLE.read_bytes())
    data['cutoff'] = INSTANT
    data['source_manifests'] = [dict(
        source='fixture', schema_version='v1', season=data['profile']['season'],
        row_count=999, sha256='a' * 64, published_at=INSTANT, fetched_at=OFFSET,
        as_of='2026-08-21T00:00:00Z',
    )]
    for row in data['players']:
        row.update(projection_season=data['profile']['season'], projection_as_of=OFFSET,
                   adp_as_of=INSTANT, adp_updated_at=OFFSET)
    return data


def run_declared(data):
    frame, profile, sources, cutoff = baselines._load_json_input(json.dumps(data).encode())
    return baselines.evaluate_baselines(
        frame, profile, policies=['adp'], source_manifests=sources, cutoff=cutoff
    )


@pytest.mark.parametrize(('field', 'bad'), [
    ('source', ' '), ('source', None), ('schema_version', 1), ('schema_version', ''),
    ('season', 2026.5), ('row_count', True), ('row_count', 1.5), ('row_count', '5'),
    ('published_at', '2026-08-22'), ('fetched_at', '2026-08-22T11:59:59Z'),
    ('as_of', '2026-08-21T10:00:00'), ('as_of', '2026-08-21X10:00:00Z'),
])
def test_bad_declaration(field, bad):
    data = declared_input()
    data['source_manifests'][0][field] = bad
    with pytest.raises(ValueError, match=field):
        run_declared(data)


def test_equivalent_instants_and_larger_source_pool():
    data = declared_input()
    data['as_of'] = data['evaluation_cutoff'] = OFFSET
    assert run_declared(data).manifest['temporal_status'] == 'declared_timestamps_validated'


@pytest.mark.parametrize('bad', ['duplicate', 'future', 'naive', 'alias', 'as_of', 'row time'])
def test_conflicting_declarations(bad):
    data = declared_input()
    if bad == 'duplicate':
        data['source_manifests'].append(dict(data['source_manifests'][0], source=' Fixture '))
    elif bad == 'future':
        data['players'][0]['adp_updated_at'] = '2026-08-22T12:00:01Z'
    elif bad == 'naive':
        data['cutoff'] = '2026-08-22T12:00:00'
    elif bad == 'as_of':
        data['as_of'] = '2026-08-22T11:00:00Z'
    elif bad == 'alias':
        data['evaluation_cutoff'] = '2026-08-22T11:00:00Z'
    else:
        for row in data['players']:
            row.update(published_at=INSTANT, fetched_at='2026-08-22T10:00:00Z')
    with pytest.raises(ValueError):
        run_declared(data)


def test_duplicate_json_key_before_last_value_wins():
    raw = json.dumps(declared_input()).replace('"row_count":', '"row_count": false, "row_count":')
    with pytest.raises(ValueError, match='row_count'):
        baselines._load_json_input(raw.encode())


def test_custom_times_cannot_hide_future_market_update():
    row = declared_input()['players'][0]
    row['adp_updated_at'] = '2026-08-22T12:00:00.000001Z'
    with pytest.raises(rolling.TemporalLeakageError, match='adp_updated_at'):
        rolling.validate_as_of_inputs([row], INSTANT, timestamp_fields=('other',))


def test_duplicate_player_time_column():
    data = declared_input()
    frame, profile, sources, cutoff = baselines._load_json_input(json.dumps(data).encode())
    frame.insert(0, 'adp_as_of', '2026-08-23T00:00:00Z', allow_duplicates=True)
    with pytest.raises(baselines.EvaluationInputError, match='duplicate'):
        baselines.evaluate_baselines(
            frame, profile, policies=['adp'], source_manifests=sources, cutoff=cutoff
        )


@pytest.mark.parametrize('field', ['available_at', 'projection_as_of', 'adp_as_of', 'adp_updated_at'])
@pytest.mark.parametrize('bad', [None, '', 'invalid', '2026-08-22T12:00:00', '2026-08-22T08:00:00.000001-04:00'])
def test_optional_source_times_reject_invalid_declarations(field, bad):
    data = declared_input()
    data['source_manifests'][0][field] = bad
    with pytest.raises(rolling.TemporalLeakageError, match=field):
        run_declared(data)


def test_optional_source_times_preserve_valid_metadata_and_picks():
    data = declared_input()
    control = run_declared(data)
    data['source_manifests'][0].update(
        published_at='2026-08-22T11:30:00Z', available_at=OFFSET,
        projection_as_of=INSTANT, adp_as_of=OFFSET, adp_updated_at=INSTANT,
        provider_note='retained verbatim',
    )
    result = run_declared(data)
    assert result.manifest['temporal_status'] == 'declared_timestamps_validated'
    assert result.manifest['source_manifests'] == data['source_manifests']
    assert result.simulations == control.simulations
