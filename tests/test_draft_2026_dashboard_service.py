from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pandas as pd
import pytest
from test_draft_2026_pipeline import fixture_coverage, fixture_manifest

from ffbayes.draft_2026 import dashboard_app
from ffbayes.draft_2026.dashboard_app import (
    CHECKPOINT_SCHEMA_VERSION,
    DashboardBlockedError,
    DashboardPersistenceError,
    DashboardRequestError,
    DashboardService,
)
from ffbayes.draft_2026.league import LeagueProfile, LeagueProfileError
from ffbayes.draft_2026.pipeline import FreshInputs, validate_output_provenance


def _profile(profile_id: str, flex: int) -> LeagueProfile:
    return LeagueProfile.from_mapping(
        {
            'profile_id': profile_id,
            'league_name': profile_id,
            'season': 2026,
            'team_count': 10,
            'draft_format': 'snake',
            'draft_slot': None,
            'scoring_label': 'Half PPR',
            'scoring_items': {
                '3': 0.04,
                '4': 4.0,
                '24': 0.1,
                '25': 6.0,
                '42': 0.1,
                '43': 6.0,
                '53': 0.5,
                '80': 1.0,
                '85': 1.0,
            },
            'scoring_overrides': {},
            'bonuses': [],
            'roster_slots': {
                'QB': 1,
                'RB': 2,
                'WR': 2,
                'TE': 1,
                'FLEX': flex,
                'DST': 1,
                'K': 1,
            },
            'bench_slots': 6 if flex == 2 else 7,
            'ir_slots': 1,
            'flex_eligible': ['RB', 'WR', 'TE'],
            'waiver_type': 'unknown',
            'waiver_constraints': [],
            'settings_source': 'fixture',
            'settings_verified_at': '2026-08-23T00:00:00Z',
        }
    )


def _players(counts=None) -> pd.DataFrame:
    counts = counts or {'QB': 30, 'RB': 80, 'WR': 100, 'TE': 40, 'DST': 20, 'K': 20}
    stat_ids = {
        'QB': {'3': 4000, '4': 30},
        'RB': {'24': 1000, '25': 10, '53': 40},
        'WR': {'42': 1000, '43': 8, '53': 80},
        'TE': {'42': 700, '43': 6, '53': 70},
        'DST': {'80': 10},
        'K': {'85': 10},
    }
    rows = []
    espn_id = 1000
    for position, count in counts.items():
        for index in range(count):
            factor = 1.0 - index / (count * 1.5)
            rows.append(
                {
                    # Match ESPN's signed team-defense identity convention.
                    'espn_id': -(16001 + index) if position == 'DST' else espn_id,
                    'name': f'{position} {index + 1}',
                    'position': position,
                    'projection_stats': {
                        key: value * factor for key, value in stat_ids[position].items()
                    },
                    'adp': float(index + 1 + (0 if position in {'RB', 'WR'} else 40)),
                    'adp_updated_at': pd.Timestamp('2026-08-23', tz='UTC'),
                    'projection_season': 2026,
                    'eligibility_status': 'current',
                }
            )
            espn_id += 1
    return pd.DataFrame(rows)


@pytest.fixture()
def service(tmp_path):
    players = _players()
    inputs = FreshInputs(
        payload={'players': []},
        source_manifest=fixture_manifest(rows=len(players)),
        roster=pd.DataFrame(),
        roster_manifest=fixture_manifest(roster=True, rows=len(players)),
        players=players,
        coverage=fixture_coverage(players),
    )
    return DashboardService(
        inputs,
        [_profile('bill', 2), _profile('family', 1)],
        project_root=tmp_path,
        run_root=tmp_path / 'run',
        code_revision='fixture-revision',
    )


def test_service_lists_two_named_leagues_and_ready_status(service) -> None:
    assert service.status_payload()['status'] == 'ready'
    leagues = service.leagues_payload()['leagues']
    assert [league['profile_id'] for league in leagues] == ['bill', 'family']
    assert leagues[0]['roster_slots']['FLEX'] == 2
    assert leagues[1]['roster_slots']['FLEX'] == 1


def test_live_actions_advance_once_queue_is_inert_and_undo_recomputes(service) -> None:
    initial = service.handle_board({'profile_id': 'bill', 'draft_slot': 2})
    assert initial['current_pick'] == 1
    first_id = int(initial['decision_table'][0]['espn_id'])
    second_id = int(initial['decision_table'][1]['espn_id'])

    taken = service.handle_action(
        {
            'profile_id': 'bill',
            'action': {'type': 'record', 'player_id': first_id, 'disposition': 'taken'},
        }
    )
    assert taken['current_pick'] == 2
    assert first_id in taken['runtime_state']['taken_ids']
    corrected = service.handle_action(
        {
            'profile_id': 'bill',
            'action': {'type': 'record', 'player_id': first_id, 'disposition': 'mine'},
        }
    )
    assert corrected['current_pick'] == 2
    assert first_id in corrected['runtime_state']['your_ids']
    queued = service.handle_action(
        {'profile_id': 'bill', 'action': {'type': 'queue', 'player_id': second_id}}
    )
    assert queued['current_pick'] == 2
    assert second_id in queued['runtime_state']['queue_ids']
    undone = service.handle_action({'profile_id': 'bill', 'action': {'type': 'undo'}})
    assert undone['current_pick'] == 1
    assert first_id not in undone['runtime_state']['your_ids']
    assert second_id in undone['runtime_state']['queue_ids']


def test_concurrent_records_are_serialized_without_losing_a_pick(service) -> None:
    initial = service.handle_board({'profile_id': 'bill', 'draft_slot': 2})
    ids = [int(row['espn_id']) for row in initial['decision_table'][:2]]
    requests = [
        {
            'profile_id': 'bill',
            'action': {
                'type': 'record',
                'player_id': player_id,
                'disposition': 'taken',
            },
        }
        for player_id in ids
    ]
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(service.handle_action, requests))

    final = service.handle_board({'profile_id': 'bill'})
    assert final['current_pick'] == 3
    assert set(final['runtime_state']['taken_ids']) == set(ids)
    assert [action['pick'] for action in final['runtime_state']['actions']] == [1, 2]


def test_service_recalculates_board_and_isolates_league_state(service) -> None:
    bill = service.handle_board(
        {'profile_id': 'bill', 'draft_slot': 2, 'current_pick': 2}
    )
    bill = service.handle_action(
        {
            'profile_id': 'bill',
            'action': {'type': 'record', 'player_id': 1000, 'disposition': 'taken'},
        }
    )
    bill = service.handle_action(
        {'profile_id': 'bill', 'action': {'type': 'queue', 'player_id': 1001}}
    )
    family = service.handle_board(
        {'profile_id': 'family', 'draft_slot': 9, 'current_pick': 9}
    )
    family = service.handle_action(
        {
            'profile_id': 'family',
            'action': {'type': 'record', 'player_id': 1000, 'disposition': 'mine'},
        }
    )

    assert bill['league_profile']['profile_id'] == 'bill'
    assert bill['next_pick'] != family['next_pick']
    bill_row = next(row for row in bill['decision_table'] if row['espn_id'] == 1000)
    family_row = next(row for row in family['decision_table'] if row['espn_id'] == 1000)
    assert bill_row['recommendation'] == 'taken'
    assert family_row['recommendation'] == 'mine'


def test_service_rejects_invalid_slots_and_unknown_players(service) -> None:
    with pytest.raises(DashboardRequestError, match='draft_slot'):
        service.handle_board({'profile_id': 'bill', 'draft_slot': 0, 'current_pick': 1})
    with pytest.raises(DashboardRequestError, match='unknown player'):
        service.handle_action(
            {
                'profile_id': 'bill',
                'action': {
                    'type': 'record',
                    'player_id': 999999,
                    'disposition': 'taken',
                },
            }
        )
    with pytest.raises(DashboardRequestError, match='Client-owned'):
        service.handle_board({'profile_id': 'bill', 'taken_ids': [1000]})


def test_service_snapshot_is_provenance_bound_and_atomic(service, tmp_path) -> None:
    service.handle_action(
        {'profile_id': 'bill', 'action': {'type': 'queue', 'player_id': 1000}}
    )
    snapshot = service.write_snapshot(
        {'profile_id': 'bill', 'draft_slot': 1, 'current_pick': 1}
    )

    assert snapshot.parent == tmp_path / 'run' / 'snapshots'
    payload = json.loads(snapshot.read_text(encoding='utf-8'))
    validate_output_provenance(payload)
    assert payload['runtime_state']['queue_ids'] == [1000]
    assert not list(snapshot.parent.glob('*.tmp'))


def test_checkpoint_persists_slot_clock_actions_and_queue_across_restart(
    service,
) -> None:
    initial = service.handle_board(
        {'profile_id': 'bill', 'draft_slot': 4, 'current_pick': 7}
    )
    first_id = int(initial['decision_table'][0]['espn_id'])
    second_id = int(initial['decision_table'][1]['espn_id'])
    service.handle_action(
        {
            'profile_id': 'bill',
            'action': {'type': 'record', 'player_id': first_id, 'disposition': 'mine'},
        }
    )
    service.handle_action(
        {'profile_id': 'bill', 'action': {'type': 'queue', 'player_id': second_id}}
    )

    checkpoint = service._checkpoint_path(service.profiles['bill'])
    saved = json.loads(checkpoint.read_text(encoding='utf-8'))
    assert saved['schema_version'] == CHECKPOINT_SCHEMA_VERSION
    assert saved['runtime_state']['draft_slot'] == 4
    assert saved['runtime_state']['current_pick'] == 8
    assert saved['runtime_state']['queue_ids'] == [second_id]
    assert checkpoint.parent != service.run_root

    restarted = DashboardService(
        service.fresh_inputs,
        list(service.profiles.values()),
        project_root=service.project_root,
        run_root=service.run_root / 'restarted',
        code_revision=service.code_revision,
    )
    restored = restarted.handle_board({'profile_id': 'bill'})
    assert restored['runtime_state']['draft_slot'] == 4
    assert restored['current_pick'] == 8
    assert restored['runtime_state']['your_ids'] == [first_id]
    assert restored['runtime_state']['queue_ids'] == [second_id]
    assert restarted.status_payload()['persistence']['bill']['status'] == 'recovered'


def test_checkpoint_rejects_corrupt_and_unresolved_state(service) -> None:
    service.handle_board({'profile_id': 'bill', 'draft_slot': 2})
    checkpoint = service._checkpoint_path(service.profiles['bill'])
    checkpoint.write_text('{not-json', encoding='utf-8')
    restarted = DashboardService(
        service.fresh_inputs,
        list(service.profiles.values()),
        project_root=service.project_root,
        run_root=service.run_root / 'restarted',
        code_revision=service.code_revision,
    )
    assert restarted.status_payload()['persistence']['bill']['status'] == 'blocked'
    with pytest.raises(DashboardBlockedError, match='unreadable'):
        restarted.handle_board({'profile_id': 'bill'})
    reset = restarted.handle_action(
        {'profile_id': 'bill', 'action': {'type': 'reset', 'confirm': True}}
    )
    assert reset['current_pick'] == 1
    assert restarted.handle_board({'profile_id': 'bill'})['current_pick'] == 1


def test_checkpoint_rejects_profile_mismatch_and_unresolved_player(service) -> None:
    initial = service.handle_board({'profile_id': 'bill', 'draft_slot': 2})
    first_id = int(initial['decision_table'][0]['espn_id'])
    service.handle_action(
        {
            'profile_id': 'bill',
            'action': {'type': 'record', 'player_id': first_id, 'disposition': 'taken'},
        }
    )
    checkpoint = service._checkpoint_path(service.profiles['bill'])
    value = json.loads(checkpoint.read_text(encoding='utf-8'))
    value['runtime_state']['actions'][0]['player_id'] = 999999
    checkpoint.write_text(json.dumps(value), encoding='utf-8')
    restarted = DashboardService(
        service.fresh_inputs,
        list(service.profiles.values()),
        project_root=service.project_root,
        run_root=service.run_root / 'unresolved',
        code_revision=service.code_revision,
    )
    with pytest.raises(DashboardBlockedError, match='unresolved selection'):
        restarted.handle_board({'profile_id': 'bill'})


def test_checkpoint_rejects_changed_profile_settings(service) -> None:
    initial = service.handle_board({'profile_id': 'bill', 'draft_slot': 2})
    first_id = int(initial['decision_table'][0]['espn_id'])
    service.handle_action(
        {
            'profile_id': 'bill',
            'action': {'type': 'record', 'player_id': first_id, 'disposition': 'taken'},
        }
    )
    changed = replace(service.profiles['bill'], bench_slots=5)
    restarted = DashboardService(
        service.fresh_inputs,
        [changed, service.profiles['family']],
        project_root=service.project_root,
        run_root=service.run_root / 'changed-profile',
        code_revision=service.code_revision,
    )
    with pytest.raises(DashboardBlockedError, match='different league settings'):
        restarted.handle_board({'profile_id': 'bill'})
    with pytest.raises(DashboardBlockedError, match='different league settings'):
        restarted.handle_action({'profile_id': 'bill', 'action': {'type': 'reset', 'confirm': True}})


def test_checkpoint_detects_another_live_session_before_overwrite(service) -> None:
    initial = service.handle_board({'profile_id': 'bill', 'draft_slot': 2})
    first_id = int(initial['decision_table'][0]['espn_id'])
    second = DashboardService(
        service.fresh_inputs,
        list(service.profiles.values()),
        project_root=service.project_root,
        run_root=service.run_root / 'second',
        code_revision=service.code_revision,
    )
    service.handle_action(
        {
            'profile_id': 'bill',
            'action': {'type': 'record', 'player_id': first_id, 'disposition': 'taken'},
        }
    )
    with pytest.raises(DashboardPersistenceError, match='another dashboard session'):
        second.handle_action(
            {
                'profile_id': 'bill',
                'action': {
                    'type': 'record',
                    'player_id': first_id,
                    'disposition': 'taken',
                },
            }
        )
    with pytest.raises(DashboardPersistenceError, match='another dashboard session'):
        second.handle_board({'profile_id': 'bill'})


@pytest.mark.parametrize('change', ['created', 'replaced', 'missing', 'interrupted'])
def test_stale_board_and_export_require_verified_recovery(service, change):
    request = {'profile_id': 'bill'}
    if change != 'created':
        service.handle_board({**request, 'draft_slot': 2})
    other = _restart(service)
    before = other.handle_board(request)
    player = before['analytics']['recommendation']['primary']['espn_id']
    saved = service.handle_action({**request, 'action': _record(player)})
    path = service._checkpoint_path(service.profiles['bill'])
    original = path.read_bytes()
    if change == 'missing':
        path.unlink()
    elif change == 'interrupted':
        path.write_bytes(b'{')
    for operation in (other.write_snapshot, other.handle_board):
        with pytest.raises(DashboardPersistenceError, match='another dashboard session'):
            operation(request)
    assert not (other.run_root / 'snapshots').exists()
    if change in ('missing', 'interrupted'):
        with pytest.raises(DashboardPersistenceError):
            other.handle_board({**request, 'reopen': True})
        assert other._persistence_payload('bill') == before['persistence']
        assert not path.exists() if change == 'missing' else path.read_bytes() == b'{'
        path.write_bytes(original)
    reopened = other.handle_board({**request, 'reopen': True})
    assert reopened['runtime_state'] == saved['runtime_state']
    assert reopened['analytics']['recommendation'] == saved['analytics']['recommendation']
    assert reopened['analytics']['recommendation']['primary']['espn_id'] != player
    assert path.read_bytes() == original
    assert other.handle_board(request)['current_pick'] == 2


def test_failed_checkpoint_save_does_not_commit_state(service, monkeypatch) -> None:
    initial = service.handle_board({'profile_id': 'bill'})
    first_id = int(initial['decision_table'][0]['espn_id'])

    def fail_save(*_args, **_kwargs):
        raise DashboardPersistenceError('simulated checkpoint failure')

    monkeypatch.setattr(service, '_write_checkpoint', fail_save)
    with pytest.raises(DashboardPersistenceError, match='simulated'):
        service.handle_action(
            {
                'profile_id': 'bill',
                'action': {
                    'type': 'record',
                    'player_id': first_id,
                    'disposition': 'taken',
                },
            }
        )
    unchanged = service.handle_board({'profile_id': 'bill'})
    assert unchanged['current_pick'] == 1
    assert unchanged['runtime_state']['actions'] == []


def test_start_new_draft_requires_confirmation_and_archives_checkpoint(service) -> None:
    initial = service.handle_board({'profile_id': 'bill', 'draft_slot': 3})
    first_id = int(initial['decision_table'][0]['espn_id'])
    service.handle_action(
        {
            'profile_id': 'bill',
            'action': {'type': 'record', 'player_id': first_id, 'disposition': 'mine'},
        }
    )
    with pytest.raises(DashboardRequestError, match='confirm=true'):
        service.handle_action({'profile_id': 'bill', 'action': {'type': 'reset'}})
    reset = service.handle_action(
        {'profile_id': 'bill', 'action': {'type': 'reset', 'confirm': True}}
    )
    assert reset['current_pick'] == 1
    assert reset['runtime_state']['actions'] == []
    assert reset['runtime_state']['draft_slot'] == 3
    filename = service._checkpoint_path(service.profiles['bill']).name
    assert list((service.checkpoint_root / 'archive').glob(f'*-{filename}'))


def test_blocked_status_preserves_external_source_failure_details(tmp_path) -> None:
    blocked = DashboardService(
        None,
        [_profile('bill', 2)],
        project_root=tmp_path,
        run_root=tmp_path / 'run',
        code_revision='fixture-revision',
        blocked_error='HTTP 503 from ESPN',
        blocked_details={
            'source': 'ESPN public current-season fantasy player feed',
            'failure_mode': 'HTTPError: 503',
            'transience': 'possibly transient',
            'pipeline_dependencies': ['ADP'],
            'alternate_source': 'none used; silent fallback is prohibited',
        },
    )

    status = blocked.status_payload()
    assert status['status'] == 'blocked'
    assert status['source'].startswith('ESPN public')
    assert status['failure_mode'] == 'HTTPError: 503'
    assert status['fallback'] is False


@pytest.mark.parametrize('blocked', [False, True])
def test_first_run_distinguishes_populated_board_from_failed_fetch(
    service, tmp_path, monkeypatch, blocked
) -> None:
    def fetch(season):
        assert season == 2026
        if blocked:
            raise ConnectionError('offline example')
        return service.fresh_inputs

    def serve(board, **options):
        assert not options['open_browser']
        status = board.status_payload()
        request = {'profile_id': 'demo'}
        if blocked:
            assert status['status'] == 'blocked'
            assert 'offline example' in status['error']
            with pytest.raises(DashboardBlockedError):
                board.handle_board(request)
        else:
            assert status['status'] == 'ready'
            payload = board.handle_board(request)
            assert payload['current_pick'] == 1
            assert payload['decision_table']
            validate_output_provenance(payload)
            with pytest.raises(DashboardPersistenceError, match='--save-input-snapshot'):
                board.handle_board({**request, 'draft_slot': 1})
        return 0

    monkeypatch.setattr(dashboard_app, 'PROJECT_ROOT', tmp_path)
    monkeypatch.setattr(dashboard_app, '_load_profiles', lambda _: ([_profile('demo', 2)], None))
    monkeypatch.setattr(dashboard_app, '_git_revision', lambda *args, **kwargs: 'fixture')
    monkeypatch.setattr(dashboard_app, 'load_fresh_inputs', fetch)
    monkeypatch.setattr(dashboard_app, 'serve_dashboard', serve)
    assert dashboard_app.main(['--year', '2026', '--no-browser']) == 0


def test_main_classifies_incompatible_profile_scoring_as_local_configuration(
    monkeypatch, tmp_path
) -> None:
    players = _players()
    players.loc[players['position'].eq('DST'), 'projection_stats'] = [
        {'89': 10.0}
    ] * int(players['position'].eq('DST').sum())
    inputs = FreshInputs(
        payload={'players': []},
        source_manifest=fixture_manifest(rows=len(players)),
        roster=pd.DataFrame(),
        roster_manifest=fixture_manifest(roster=True, rows=len(players)),
        players=players,
        coverage=fixture_coverage(players),
    )
    captured: dict[str, object] = {}

    monkeypatch.setattr(dashboard_app, 'PROJECT_ROOT', tmp_path)
    monkeypatch.setattr(dashboard_app, 'default_profile_paths', lambda *_: ())
    monkeypatch.setattr(
        dashboard_app, '_load_profiles', lambda _: ([_profile('bill', 2)], None)
    )
    monkeypatch.setattr(dashboard_app, '_git_revision', lambda *args, **kwargs: 'fixture')
    monkeypatch.setattr(dashboard_app, 'load_fresh_inputs', lambda _: inputs)
    monkeypatch.setattr(
        dashboard_app,
        'serve_dashboard',
        lambda service, **_: (
            captured.setdefault('status', service.status_payload()) and 0
        ),
    )

    assert dashboard_app.main(['--year', '2026', '--no-browser']) == 0
    status = captured['status']
    assert isinstance(status, dict)
    assert status['status'] == 'blocked'
    assert status['fallback'] is False
    assert 'Projection scoring has no usable signal for DST' in status['error']
    assert status['source'] == 'local league profile scoring configuration'
    assert status['external_dependency'] is False


def test_main_blocks_profile_for_a_different_requested_season_before_fetch(
    monkeypatch, tmp_path
) -> None:
    captured: dict[str, object] = {}
    mismatched = replace(_profile('bill', 2), season=2025)

    monkeypatch.setattr(dashboard_app, 'PROJECT_ROOT', tmp_path)
    monkeypatch.setattr(dashboard_app, 'default_profile_paths', lambda *_: ())
    monkeypatch.setattr(dashboard_app, '_load_profiles', lambda _: ([mismatched], None))

    def fail_fetch(_: int) -> FreshInputs:
        raise AssertionError('source fetch must not run for a mismatched profile')

    monkeypatch.setattr(dashboard_app, 'load_fresh_inputs', fail_fetch)
    monkeypatch.setattr(
        dashboard_app,
        'serve_dashboard',
        lambda service, **_: (
            captured.setdefault('status', service.status_payload()) and 0
        ),
    )

    assert dashboard_app.main(['--year', '2026', '--no-browser']) == 0
    status = captured['status']
    assert isinstance(status, dict)
    assert status['status'] == 'blocked'
    assert 'season' in status['error'].lower()
    assert '2025' in status['error']


@pytest.mark.parametrize('field', ['bench_slots', 'ir_slots'])
@pytest.mark.parametrize('value', [-1, 1.5])
def test_profile_rejects_invalid_bench_and_ir_slot_values(field, value) -> None:
    with pytest.raises(LeagueProfileError, match=field):
        LeagueProfile.from_mapping({**_profile('invalid', 2).to_dict(), field: value})


def test_dashboard_service_rejects_duplicate_profile_ids(tmp_path) -> None:
    profile = _profile('duplicate', 2)
    with pytest.raises(LeagueProfileError, match='duplicate profile_id'):
        DashboardService(
            None,
            [profile, profile],
            project_root=tmp_path,
            run_root=tmp_path / 'run',
            code_revision='fixture-revision',
        )


def test_main_serves_blocked_status_when_profile_loading_reports_duplicates(
    monkeypatch, tmp_path
) -> None:
    captured: dict[str, object] = {}
    profile = _profile('duplicate', 2)

    monkeypatch.setattr(dashboard_app, 'PROJECT_ROOT', tmp_path)
    monkeypatch.setattr(dashboard_app, 'default_profile_paths', lambda *_: ())
    monkeypatch.setattr(
        dashboard_app,
        '_load_profiles',
        lambda _: ([profile, profile], 'duplicate profile_id values are not allowed'),
    )
    monkeypatch.setattr(
        dashboard_app,
        'serve_dashboard',
        lambda service, **_: (
            captured.setdefault('status', service.status_payload()) and 0
        ),
    )

    assert dashboard_app.main(['--year', '2026', '--no-browser']) == 0
    status = captured['status']
    assert isinstance(status, dict)
    assert status['status'] == 'blocked'
    assert 'duplicate profile_id' in status['error']


def test_signed_defense_id_survives_actions_restart_and_snapshot(service):
    defense_id = int(
        service.fresh_inputs.players.loc[
            service.fresh_inputs.players.position.eq('DST'), 'espn_id'
        ].iloc[0]
    )
    assert defense_id < 0
    profile_id = 'bill'
    for action in [
        {'type': 'queue', 'player_id': defense_id},
        {'type': 'record', 'player_id': defense_id, 'disposition': 'taken'},
        {'type': 'record', 'player_id': defense_id, 'disposition': 'mine'},
    ]:
        payload = service.handle_action({'profile_id': profile_id, 'action': action})
    assert payload['runtime_state']['your_ids'] == [defense_id]
    assert payload['runtime_state']['queue_ids'] == [defense_id]
    restarted = DashboardService(
        service.fresh_inputs,
        list(service.profiles.values()),
        project_root=service.project_root,
        run_root=service.run_root / 'signed-id-restart',
        checkpoint_root=service.checkpoint_root,
        code_revision=service.code_revision,
    )
    restored = restarted.handle_board({'profile_id': profile_id})
    assert restored['runtime_state']['your_ids'] == [defense_id]
    assert restored['runtime_state']['queue_ids'] == [defense_id]
    snapshot = restarted.write_snapshot({'profile_id': profile_id})
    assert json.loads(snapshot.read_text())['runtime_state']['your_ids'] == [defense_id]
    undone = restarted.handle_action(
        {'profile_id': profile_id, 'action': {'type': 'undo'}}
    )
    assert undone['runtime_state']['your_ids'] == []


def _restart(service):
    return DashboardService(
        service.fresh_inputs, list(service.profiles.values()),
        project_root=service.project_root, run_root=service.run_root / 'resumed',
        code_revision=service.code_revision,
    )


def _record(player_id, disposition='taken'):
    return {'type': 'record', 'player_id': int(player_id), 'disposition': disposition}


def test_rewind_never_replaces_or_duplicates_confirmed_picks(service):
    request = {'profile_id': 'bill'}
    first, second = service.fresh_inputs.players['espn_id'].head(2)
    service.handle_action({**request, 'action': _record(first)})
    service.handle_board({**request, 'current_pick': 9})
    service.handle_action({**request, 'action': _record(second, 'mine')})
    service.handle_action({**request, 'action': {'type': 'queue', 'player_id': int(first)}})
    before = service.handle_board(request)['runtime_state']
    for pick in (9, 6, 1):
        with pytest.raises(DashboardRequestError, match='Undo last pick'):
            service.handle_board({**request, 'current_pick': pick})
        with pytest.raises(DashboardRequestError, match='Undo last pick'):
            service.handle_action({**request, 'action': {'type': 'sync', 'current_pick': pick}})
    assert service.handle_board(request)['runtime_state'] == before
    resumed = _restart(service)
    assert resumed.handle_board(request)['runtime_state'] == before
    undone = resumed.handle_action({**request, 'action': {'type': 'undo'}})
    assert undone['current_pick'] == 9
    assert undone['runtime_state']['queue_ids'] == [int(first)]
    resumed.handle_board({**request, 'current_pick': 5})
    corrected = resumed.handle_action({**request, 'action': _record(first, 'mine')})
    assert corrected['current_pick'] == 5
    assert corrected['runtime_state']['actions'] == [
        {'pick': 1, 'player_id': int(first), 'disposition': 'mine'}
    ]


@pytest.mark.parametrize('fault', ['duplicate_pick', 'out_of_order', 'future_pick', 'duplicate_player'])
def test_conflicting_history_blocks_restore_and_export_without_overwriting(service, fault):
    request = {'profile_id': 'bill'}
    for player_id in service.fresh_inputs.players['espn_id'].head(2):
        board = service.handle_action({**request, 'action': _record(player_id)})
    checkpoint = service._checkpoint_path(service.profiles['bill'])
    saved = json.loads(checkpoint.read_text())
    history = saved['runtime_state']['actions']
    if fault == 'duplicate_pick':
        history[1]['pick'] = 1
    elif fault == 'out_of_order':
        history.reverse()
    elif fault == 'future_pick':
        history[1]['pick'] = 3
    else:
        history[1]['player_id'] = history[0]['player_id']
    raw = json.dumps(saved)
    checkpoint.write_text(raw)
    resumed = _restart(service)
    with pytest.raises(DashboardBlockedError, match='history'):
        resumed.write_snapshot(request)
    assert checkpoint.read_text() == raw
    assert resumed.handle_board({'profile_id': 'family'})['current_pick'] == 1
    board['runtime_state']['actions'] = history
    board['provenance']['state_sha256'] = dashboard_app._sha256_json(board['runtime_state'])
    with pytest.raises(dashboard_app.OutputProvenanceError):
        validate_output_provenance(board)


def test_stale_tab_cannot_undo_resync_reset_or_change_the_newest_pick(service):
    request = {'profile_id': 'bill'}
    players = service.fresh_inputs.players['espn_id'].head(2).tolist()
    old = service.handle_board(request)
    stale = {**request, 'revision': old['persistence']['revision']}
    fresh = service.handle_action({**request, 'action': _record(players[0])})
    for action in [
        {'type': 'undo'}, {'type': 'reset', 'confirm': True},
        {'type': 'queue', 'player_id': int(players[1])},
        _record(players[0], 'mine'), _record(players[1]),
    ]:
        with pytest.raises(DashboardRequestError, match='Reload'):
            service.handle_action({**stale, 'action': action})
    with pytest.raises(DashboardRequestError, match='Reload'):
        service.handle_board({**stale, 'current_pick': 8})
    assert _restart(service).handle_board(request)['runtime_state'] == fresh['runtime_state']
    latest = {**request, 'revision': fresh['persistence']['revision']}
    changed = service.handle_action({**latest, 'action': _record(players[1])})
    assert changed['current_pick'] == 3
    with pytest.raises(DashboardRequestError, match='Reload'):
        service.write_snapshot(latest)
    with pytest.raises(DashboardRequestError, match='Reload'):
        service.handle_action({**latest, 'action': _record(players[1])})
    assert service.handle_board(request)['runtime_state'] == changed['runtime_state']


def test_last_turn_missing_slot_and_completed_draft_are_distinct(service):
    request = {'profile_id': 'bill'}
    profile = service.profiles['bill']
    final = profile.total_draft_picks()
    # Choose the slot that drafts first in the final round.
    slot = 1 if profile.active_roster_size() % 2 else profile.team_count
    my_last = final - profile.team_count + 1
    first, second = service.fresh_inputs.players['espn_id'].head(2)
    late = service.handle_board({**request, 'current_pick': my_last})
    assert late['decision_table'][0]['recommendation'] == 'slot_required'
    turn = service.handle_board({**request, 'draft_slot': slot})
    assert turn['next_pick'] is None
    assert turn['decision_table'][0]['recommendation'] == 'last_turn'
    waiting = service.handle_board({**request, 'current_pick': final})
    assert waiting['decision_table'][0]['recommendation'] == 'no_later_pick'
    assert waiting['analytics']['recommendation']['primary'] is None
    active = service.write_snapshot(request)
    assert f'Current pick {final} | Slot {slot}' in (active.with_suffix('') / 'summary.txt').read_text()
    complete = service.handle_action({**request, 'action': _record(first)})
    export = service.write_snapshot(request)
    summary = (export.with_suffix('') / 'summary.txt').read_text()
    assert f'Draft complete | Slot {slot}' in summary
    assert 'Current pick' not in summary
    assert json.loads(export.read_text())['current_pick'] == final + 1
    assert complete['current_pick'] == final + 1
    assert complete['analytics']['recommendation']['primary'] is None
    assert complete['decision_table'][0]['recommendation'] in ('draft_complete', 'taken')
    with pytest.raises(DashboardRequestError, match='complete'):
        service.handle_action({**request, 'action': _record(second)})
    resumed = _restart(service)
    assert resumed.handle_action({**request, 'action': _record(first)})['current_pick'] == final + 1
    fixed = resumed.handle_action({**request, 'action': _record(first, 'mine')})
    assert fixed['current_pick'] == final + 1
    assert fixed['runtime_state']['your_ids'] == [int(first)]
    assert resumed.handle_action({**request, 'action': {'type': 'undo'}})['current_pick'] == final



def test_blocked_session_cannot_reset_a_repaired_checkpoint(service):
    request = {'profile_id': 'bill'}
    player = service.fresh_inputs.players['espn_id'].iloc[0]
    service.handle_action({**request, 'action': _record(player)})
    checkpoint = service._checkpoint_path(service.profiles['bill'])
    saved = checkpoint.read_bytes()
    checkpoint.write_bytes(b'{incomplete')
    blocked = _restart(service)
    assert blocked.status_payload()['persistence']['bill']['status'] == 'blocked'
    checkpoint.write_bytes(saved)
    with pytest.raises(DashboardPersistenceError, match='changed in another'):
        blocked.handle_action({**request, 'action': {'type': 'reset', 'confirm': True}})
    assert checkpoint.read_bytes() == saved


def test_confirmed_reset_can_archive_unreadable_history(service):
    request = {'profile_id': 'bill'}
    service.handle_board({**request, 'current_pick': 8})
    path = service._checkpoint_path(service.profiles['bill'])
    broken = b'{interrupted'
    path.write_bytes(broken)
    blocked = _restart(service)
    payload = blocked.handle_action({**request, 'action': {'type': 'reset', 'confirm': True}})
    assert payload['current_pick'] == 1
    (archive,) = (service.checkpoint_root / 'archive').glob(f'*-{path.name}')
    assert archive.read_bytes() == broken
    assert _restart(service).handle_board(request)['current_pick'] == 1


def test_interrupted_reset_never_leaves_a_gap_in_the_active_save(service, monkeypatch):
    request = {'profile_id': 'bill'}
    service.handle_board({**request, 'current_pick': 7})
    path = service._checkpoint_path(service.profiles['bill'])
    saved = path.read_bytes()
    replace_file = dashboard_app.os.replace

    def interrupt_before_commit(src, dst):
        if dst == path:
            assert path.read_bytes() == saved
            raise OSError('interrupted replacement')
        replace_file(src, dst)

    monkeypatch.setattr(dashboard_app.os, 'replace', interrupt_before_commit)
    with pytest.raises(DashboardPersistenceError, match='interrupted replacement'):
        service.handle_action({**request, 'action': {'type': 'reset', 'confirm': True}})
    assert path.read_bytes() == saved
    assert service.handle_board(request)['current_pick'] == 7
    assert _restart(service).handle_board(request)['current_pick'] == 7


def test_starter_display_fills_fixed_positions_before_flex_and_reopens_on_undo(service):
    request = {'profile_id': 'bill'}
    original = service.handle_board(request)
    running_backs = [row for row in original['decision_table'] if row['position'] == 'RB']
    for player, fixed, flex in zip(running_backs[:3], [1, 0, 0], [2, 2, 1]):
        result = service.handle_action({**request, 'action': _record(player['espn_id'], 'mine')})
        assert result['open_starters'].get('RB', 0) == fixed
        assert result['open_starters']['FLEX'] == flex
        assert result['open_starters']['WR'] == 2
    result = service.handle_action({**request, 'action': {'type': 'undo'}})
    assert result['open_starters']['FLEX'] == 2
    assert 'RB' not in result['open_starters']


def test_board_exposes_team_codes_and_signed_defenses_for_search(service):
    players = service.fresh_inputs.players
    players['pro_team_id'] = 14
    players.loc[players['position'].eq('DST'), 'pro_team_id'] = 17
    rows = _restart(service).handle_board({'profile_id': 'bill'})['decision_table']
    assert len(rows) == len(players)
    assert all(row['team'] == 'NE' for row in rows if row['espn_id'] < 0)
    assert all(row['team'] == 'LAR' and row['team_aliases'] == ['LA'] for row in rows if row['espn_id'] > 0)


def test_resume_rejects_changed_player_data_even_with_unchanged_manifests(service):
    request = {'profile_id': 'bill'}
    original = service.handle_action({**request, 'action': _record(1000)})
    players = service.fresh_inputs.players.copy()
    players.loc[players['name'].eq('WR 1'), 'adp'] = 999.0
    restarted = DashboardService(
        replace(service.fresh_inputs, players=players),
        tuple(service.profiles.values()),
        project_root=service.project_root,
        run_root=service.run_root,
        code_revision=service.code_revision,
    )
    assert original['runtime_state']['taken_ids'] == [1000]
    with pytest.raises(DashboardBlockedError, match='source snapshot'):
        restarted.handle_board(request)


@pytest.mark.parametrize('fault', ['missing_manifests', 'changed_digest', 'coverage'])
def test_output_validator_rejects_unbound_source_evidence(service, fault):
    payload = service.handle_board({'profile_id': 'bill'})
    if fault == 'missing_manifests':
        del payload['provenance']['source_manifests']
    elif fault == 'changed_digest':
        payload['provenance']['source_manifests'][0]['sha256'] = '0' * 64
    else:
        payload['coverage_report']['rows'] += 1
    with pytest.raises(dashboard_app.OutputProvenanceError):
        validate_output_provenance(payload)


def test_output_validator_checks_coverage_against_board_even_when_rehashed(service):
    payload = service.handle_board({'profile_id': 'bill'})
    provenance = payload['provenance']
    payload['coverage_report']['projection_counts']['QB'] -= 1
    provenance['inputs_sha256'] = dashboard_app._input_evidence(
        provenance['source_manifests'], payload['coverage_report'], provenance['players_sha256']
    )
    with pytest.raises(dashboard_app.OutputProvenanceError, match='Coverage counts'):
        validate_output_provenance(payload)


@pytest.mark.parametrize('operation', ['clock', 'pick', 'reset', 'snapshot'])
def test_pre_restart_revision_cannot_write_to_new_service(service, operation):
    request = {'profile_id': 'bill'}
    # Reset exercises an existing checkpoint with byte-identical history across
    # restarts. The other operations exercise an untouched draft.
    if operation == 'reset':
        service.handle_action({**request, 'action': _record(1000)})
    old = service.handle_board(request)['persistence']['revision']
    restarted = _restart(service)
    current = restarted.handle_board(request)
    write = {
        'clock': lambda req: restarted.handle_board({**req, 'current_pick': 3}),
        'pick': lambda req: restarted.handle_action({**req, 'action': _record(1001)}),
        'reset': lambda req: restarted.handle_action(
            {**req, 'action': {'type': 'reset', 'confirm': True}}
        ),
        'snapshot': restarted.write_snapshot,
    }[operation]
    with pytest.raises(DashboardRequestError, match='Reload'):
        write({**request, 'revision': old})
    assert restarted.handle_board(request)['runtime_state'] == current['runtime_state']
    write({**request, 'revision': current['persistence']['revision']})


def test_foreign_legacy_checkpoint_cannot_be_archived_by_alias(service):
    first, second = _profile('east coast', 2), _profile('east-coast', 1)
    first_session = DashboardService(
        service.fresh_inputs, [first], project_root=service.project_root,
        run_root=service.run_root, code_revision=service.code_revision,
    )
    first_session.handle_action({'profile_id': first.profile_id, 'action': _record(1000)})
    legacy = service.checkpoint_root / '2026-east-coast.json'
    first_path = first_session._checkpoint_path(first)
    if first_path != legacy:
        first_path.rename(legacy)
    saved = legacy.read_bytes()
    second_session = DashboardService(
        service.fresh_inputs, [second], project_root=service.project_root,
        run_root=service.run_root, code_revision=service.code_revision,
    )
    revision = second_session.leagues_payload()['leagues'][0]['persistence']['revision']
    with pytest.raises(DashboardBlockedError, match='does not match league|belongs'):
        second_session.handle_action({
            'profile_id': second.profile_id, 'revision': revision,
            'action': {'type': 'reset', 'confirm': True},
        })
    assert legacy.read_bytes() == saved
    assert not (service.checkpoint_root / 'archive').exists()


@pytest.mark.parametrize('ids', [('east coast', 'east-coast'), ('East', 'east')])
def test_distinct_profiles_use_distinct_checkpoints_and_revisions(service, ids):
    first, second = [_profile(profile_id, 2) for profile_id in ids]
    both = DashboardService(
        service.fresh_inputs, [first, second], project_root=service.project_root,
        run_root=service.run_root, code_revision=service.code_revision,
    )
    left = {'profile_id': first.profile_id}
    right = {'profile_id': second.profile_id}
    wrong = both.handle_board(left)['persistence']['revision']
    right_revision = both.handle_board(right)['persistence']['revision']
    with pytest.raises(DashboardRequestError, match='Reload'):
        both.handle_action({**right, 'revision': wrong, 'action': _record(1001)})
    both.handle_action({**left, 'revision': wrong, 'action': _record(1000)})
    both.handle_action({**right, 'revision': right_revision, 'action': _record(1001)})
    paths = [both._checkpoint_path(profile) for profile in (first, second)]
    assert paths[0].name.casefold() != paths[1].name.casefold()
    restarted = _restart(both)
    assert restarted.handle_board(left)['runtime_state']['taken_ids'] == [1000]
    assert restarted.handle_board(right)['runtime_state']['taken_ids'] == [1001]


def test_legacy_checkpoint_resumes_and_conflicting_locations_block(service):
    request = {'profile_id': 'bill'}
    service.handle_action({**request, 'action': _record(1000)})
    canonical = service._checkpoint_path(service.profiles['bill'])
    legacy = service.checkpoint_root / '2026-BILL.json'
    canonical.rename(legacy)
    resumed = _restart(service)
    assert resumed.handle_board(request)['runtime_state']['taken_ids'] == [1000]
    resumed.handle_action({**request, 'action': _record(1001)})
    assert not canonical.exists()
    saved = legacy.read_bytes()
    canonical.write_bytes(saved)
    blocked = _restart(service)
    with pytest.raises(DashboardBlockedError, match='Multiple checkpoints'):
        blocked.handle_action({**request, 'action': {'type': 'reset', 'confirm': True}})
    assert legacy.read_bytes() == canonical.read_bytes() == saved


def test_unreadable_legacy_checkpoint_requires_manual_recovery(service):
    legacy = service.checkpoint_root / '2026-BILL.json'
    legacy.parent.mkdir(parents=True, exist_ok=True)
    legacy.write_bytes(b'{incomplete')
    restarted = _restart(service)
    request = {'profile_id': 'bill'}
    with pytest.raises(DashboardBlockedError, match='unreadable.*Move it aside'):
        restarted.handle_action({**request, 'action': {'type': 'reset', 'confirm': True}})
    assert legacy.read_bytes() == b'{incomplete'
    assert not restarted._checkpoint_path(restarted.profiles['bill']).with_suffix('.lock').exists()


def test_new_save_cannot_hide_a_legacy_file_added_after_startup(service):
    legacy = service.checkpoint_root / '2026-bill.json'
    legacy.parent.mkdir(parents=True, exist_ok=True)
    legacy.write_bytes(b'{interrupted')
    with pytest.raises(DashboardPersistenceError, match='location changed'):
        service.handle_action({'profile_id': 'bill', 'action': _record(1000)})
    assert list(service.checkpoint_root.glob('*.json')) == [legacy]
    assert legacy.read_bytes() == b'{interrupted'


def test_foreign_checkpoint_at_canonical_path_cannot_reset(service):
    service.handle_action({'profile_id': 'family', 'action': _record(1000)})
    path = service._checkpoint_path(service.profiles['bill'])
    saved = service._checkpoint_path(service.profiles['family']).read_bytes()
    path.write_bytes(saved)
    restarted = _restart(service)
    assert not restarted.status_payload()['persistence']['bill']['can_reset']
    with pytest.raises(DashboardBlockedError, match='does not match league'):
        restarted.handle_action({'profile_id': 'bill', 'action': {'type': 'reset', 'confirm': True}})
    assert path.read_bytes() == saved
    assert not (path.parent / 'archive').exists()


def test_racing_first_saves_commit_only_one_history(service):
    request = {'profile_id': 'bill'}
    other = _restart(service)

    revisions = {session: session.handle_board(request)['persistence']['revision']
                 for session in (service, other)}

    def save(session, player):
        revision = revisions[session]
        try:
            session.handle_action({**request, 'revision': revision, 'action': _record(player)})
        except DashboardPersistenceError as exc:
            assert 'another dashboard session' in str(exc)
            return None
        return player

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(save, [service, other], [1000, 1001]))
    assert results.count(None) == 1
    winner = [player for player in results if player is not None]
    assert _restart(service).handle_board(request)['runtime_state']['taken_ids'] == winner


def test_export_rechecks_saved_revision_before_publication(service, monkeypatch):
    request = {'profile_id': 'bill'}
    other = _restart(service)
    dump = json.dump

    def change_during_export(*args, **kwargs):
        dump(*args, **kwargs)
        other.handle_action({**request, 'action': _record(1000)})

    monkeypatch.setattr(json, 'dump', change_during_export)
    with pytest.raises(DashboardPersistenceError, match='another dashboard session'):
        service.write_snapshot(request)
    assert not list((service.run_root / 'snapshots').iterdir())
    assert other.handle_board(request)['current_pick'] == 2


def test_reopen_cannot_mutate_or_export_a_draft(service):
    request = {'profile_id': 'bill'}
    service.handle_board({**request, 'draft_slot': 2})
    path = service._checkpoint_path(service.profiles['bill'])
    saved = path.read_bytes()
    for operation, extra in (
        (service.handle_board, {'current_pick': 7}),
        (service.handle_action, {'action': _record(1000)}),
        (service.write_snapshot, {}),
    ):
        with pytest.raises(DashboardRequestError, match='read-only board'):
            operation({**request, 'reopen': True, **extra})
    assert path.read_bytes() == saved
    assert not (service.run_root / 'snapshots').exists()


def test_incomplete_export_does_not_publish_board(service, monkeypatch):
    def interrupt(path, text):
        raise OSError('interrupted supporting file')

    monkeypatch.setattr(dashboard_app, 'publish', interrupt)
    with pytest.raises(OSError, match='interrupted supporting file'):
        service.write_snapshot({'profile_id': 'bill'})
    snapshots = service.run_root / 'snapshots'
    assert not list(snapshots.glob('*.json'))
    assert not list(snapshots.glob('*.tmp'))


def test_concurrent_writes_with_same_revision_commit_only_one_pick(service):
    initial = service.handle_board({'profile_id': 'bill', 'draft_slot': 2})
    revision = initial['persistence']['revision']
    ids = [row['espn_id'] for row in initial['decision_table'][:2]]

    def record(player_id):
        try:
            return service.handle_action({
                'profile_id': 'bill', 'revision': revision, 'action': _record(player_id),
            })
        except dashboard_app.DashboardConflictError:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(record, ids))
    winner, = [result for result in results if result is not None]
    restored = service.handle_board({'profile_id': 'bill', 'reopen': True})
    assert restored['current_pick'] == 2
    assert restored['runtime_state'] == winner['runtime_state']
    assert restored['decision_table'] == winner['decision_table']
