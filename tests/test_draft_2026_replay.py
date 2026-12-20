"""Exercise the dashboard CLI with source files and a blocked network."""

from __future__ import annotations

import hashlib
import json
import socket
from pathlib import Path

import pytest
from test_draft_2026_dashboard_service import _players, _profile, _record
from test_draft_2026_pipeline import fixture_manifest

from ffbayes import cli
from ffbayes.draft_2026 import dashboard_app, pipeline
from ffbayes.draft_2026.sources import ESPN_POSITION_IDS, CoverageRequirements


def _synthetic_sources():
    players = _players(dict(CoverageRequirements.production().minimum_players))
    positions = {value: key for key, value in ESPN_POSITION_IDS.items()}
    payload = {
        'players': [
            {
                'active': True, 'defaultPositionId': positions[row.position], 'proTeamId': 17,
                'id': row.espn_id, 'fullName': row.name,
                'ownership': {
                    'averageDraftPosition': row.adp,
                    'date': int(row.adp_updated_at.timestamp() * 1000),
                },
                'stats': [{
                    'seasonId': 2026, 'statSourceId': 1, 'statSplitTypeId': 0,
                    'scoringPeriodId': 0, 'appliedTotal': 1, 'stats': row.projection_stats,
                }],
            }
            for row in players.itertuples()
        ],
    }
    roster = players[['espn_id', 'name', 'position']].rename(columns={'name': 'full_name'})
    roster = roster.assign(season=2026, team='NE', status='ACT')
    manifest = _espn_manifest(payload)
    return payload, manifest, roster


def _espn_manifest(payload):
    return {
        **fixture_manifest(rows=len(payload['players'])),
        'sha256': hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest(),
    }


def test_cli_offline_replay_and_interrupted_save(tmp_path, monkeypatch):
    def deny_network(*args, **kwargs):
        pytest.fail('Unexpected network access')

    monkeypatch.setattr(socket.socket, 'connect', deny_network)
    monkeypatch.setattr(socket.socket, 'connect_ex', deny_network)
    monkeypatch.setattr(socket, 'getaddrinfo', deny_network)
    raw, manifest, roster = _synthetic_sources()
    monkeypatch.setattr(pipeline, 'fetch_espn_player_payload', lambda year: (raw, manifest))
    monkeypatch.setattr(pipeline, '_load_fresh_roster', lambda year: roster)
    monkeypatch.setattr(
        pipeline, '_roster_manifest',
        lambda frame, year: {
            **fixture_manifest(roster=True, rows=len(frame)),
            'sha256': hashlib.sha256(pipeline._roster_csv(frame).encode()).hexdigest(),
        },
    )
    monkeypatch.setattr(dashboard_app, 'PROJECT_ROOT', tmp_path)
    monkeypatch.setattr(dashboard_app, '_git_revision', lambda *args, **kwargs: 'fixture-revision')
    profile = tmp_path / 'league.local.json'
    profile.write_text(json.dumps(_profile('league', 2).to_dict()))
    package = tmp_path / 'permitted-inputs.json'
    services = []
    monkeypatch.setattr(
        dashboard_app, 'serve_dashboard', lambda service, **kwargs: services.append(service) or 0
    )

    def launch(*args):
        assert cli.main(['dashboard', '--year', '2026', '--profile', str(profile), '--no-browser', *args]) == 0
        return services[-1]

    request = {'profile_id': 'league'}
    existing_files = set(tmp_path.rglob('*'))
    preview = launch()
    initial = preview.handle_board(request)
    assert initial['decision_table']
    for attempt in (
        lambda: preview.handle_board({**request, 'draft_slot': 1}),
        lambda: preview.handle_action({**request, 'action': _record(1000)}),
        lambda: preview.handle_action({**request, 'action': {'type': 'queue', 'player_id': 1000}}),
        lambda: preview.handle_action({**request, 'action': {'type': 'undo'}}),
        lambda: preview.handle_action({**request, 'action': {'type': 'sync', 'current_pick': 10}}),
        lambda: preview.handle_action({**request, 'action': {'type': 'reset', 'confirm': True}}),
        lambda: preview.write_snapshot(request),
    ):
        with pytest.raises(dashboard_app.DashboardPersistenceError, match='--save-input-snapshot'):
            attempt()
    assert set(tmp_path.rglob('*')) == existing_files
    assert preview.handle_board(request)['runtime_state'] == initial['runtime_state']

    live = launch('--save-input-snapshot', str(package))
    assert package.stat().st_mode & 0o777 == 0o600
    live.handle_board({**request, 'draft_slot': 1})
    live.handle_action({**request, 'action': _record(1000)})
    committed = live.handle_action({**request, 'action': _record(1048, 'mine')})
    checkpoint = live._checkpoint_path(live.profiles['league'])
    saved = checkpoint.read_bytes()
    package_bytes = package.read_bytes()
    assert b'permitted-inputs' not in saved
    assert b'espn_payload' not in saved
    assert b'league.local.json' not in package_bytes

    monkeypatch.setattr(dashboard_app, 'load_fresh_inputs', deny_network)
    assert 'saved draft exists' in launch().status_payload()['error']
    missing = launch('--input-snapshot', str(tmp_path / 'missing.json'))
    assert missing.status_payload()['status'] == 'blocked'
    assert missing.status_payload()['source'] == 'local input snapshot'

    def offline():
        return launch('--input-snapshot', str(package))

    def check_replay(service):
        replay = service.handle_board(request)
        assert replay['persistence']['status'] == 'recovered'
        assert replay['input_mode'] == 'offline'
        assert replay['decision_table'] == committed['decision_table']
        assert replay['analytics']['recommendation'] == committed['analytics']['recommendation']
        assert replay['runtime_state'] == committed['runtime_state']
        assert replay['provenance']['inputs_sha256'] == committed['provenance']['inputs_sha256']

    check_replay(offline())
    # Existing explicit v2 saves can predate the optional byte hash.
    legacy = json.loads(saved)
    del legacy['snapshot_sha256']
    checkpoint.write_text(json.dumps(legacy))
    check_replay(offline())
    checkpoint.write_bytes(saved)
    with monkeypatch.context() as other_revision:
        other_revision.setattr(dashboard_app, '_git_revision', lambda *args, **kwargs: 'different')
        with pytest.raises(dashboard_app.DashboardBlockedError, match='original code revision'):
            offline().handle_board(request)

    for fault, error in {
        'espn_payload': 'ESPN source content digest',
        'roster_csv': 'Roster source content digest',
        'source_identity': 'Source manifest identity',
        'missing_manifest': 'Two source manifests',
        'roster_count': 'Roster source row count',
        'coverage': 'coverage disagrees',
        'stale_at_capture': 'ADP market data is stale',
        'changed_valid_manifest': 'original source snapshot',
    }.items():
        value = json.loads(package_bytes)
        if fault == 'espn_payload':
            value['espn_payload']['players'][0]['ownership']['averageDraftPosition'] = 900
        elif fault == 'roster_csv':
            value['roster_csv'] += '\n'
        elif fault == 'source_identity':
            value['source_manifests'][0]['url'] = 'https://example.invalid/altered'
        elif fault == 'missing_manifest':
            value['source_manifests'].pop()
        elif fault == 'roster_count':
            value['source_manifests'][1]['rows'] += 1
        elif fault == 'coverage':
            value['coverage_report']['projection_counts']['QB'] -= 1
        elif fault == 'stale_at_capture':
            value['source_manifests'][1]['fetched_at'] = '2026-09-23T00:00:00Z'
        else:
            value['source_manifests'][1]['fetched_at'] = '2026-08-23T00:01:00Z'
        package.write_text(json.dumps(value))
        with pytest.raises(dashboard_app.DashboardBlockedError, match=error):
            offline().handle_board(request)
        assert checkpoint.read_bytes() == saved

    package.write_bytes(package_bytes)
    altered = json.loads(saved)
    altered['recommendation_sha256'] = '0' * 64
    checkpoint.write_text(json.dumps(altered))
    with pytest.raises(dashboard_app.DashboardBlockedError, match='saved recommendation'):
        offline().handle_board(request)
    checkpoint.write_bytes(saved)

    resumed = offline()
    replace_file = dashboard_app.os.replace

    def interrupt(src, dst):
        if Path(dst) == checkpoint:
            raise OSError('simulated interruption before atomic replacement')
        return replace_file(src, dst)

    with monkeypatch.context() as interruption:
        interruption.setattr(dashboard_app.os, 'replace', interrupt)
        with pytest.raises(dashboard_app.DashboardPersistenceError, match='interruption'):
            resumed.handle_action({**request, 'action': _record(1049)})
    assert resumed.handle_board(request)['runtime_state'] == committed['runtime_state']
    assert checkpoint.read_bytes() == saved
    assert not list(checkpoint.parent.glob('*.tmp'))
    recovered = offline()
    check_replay(recovered)
    retry = recovered.handle_action({**request, 'action': _record(1049)})
    assert retry['runtime_state']['taken_ids'] == [1000, 1049]
    assert offline().handle_board(request)['decision_table'] == retry['decision_table']

    snapshot = recovered.write_snapshot(request)
    assert snapshot.stat().st_mode & 0o777 == 0o600
    assert str(tmp_path) not in snapshot.read_text()
    assert 'espn_payload' not in snapshot.read_text()

    latest = checkpoint.read_bytes()
    new_package = tmp_path / 'new-inputs.json'
    raw['players'][0]['ownership']['averageDraftPosition'] = 900
    monkeypatch.setattr(pipeline, 'fetch_espn_player_payload', lambda year: (raw, _espn_manifest(raw)))
    monkeypatch.setattr(dashboard_app, 'load_fresh_inputs', pipeline.load_fresh_inputs)
    new_draft = launch('--fresh', '--save-input-snapshot', str(new_package))
    with pytest.raises(dashboard_app.DashboardBlockedError, match='original source snapshot'):
        new_draft.handle_board(request)
    assert checkpoint.read_bytes() == latest
    reset_request = {**request, 'action': {'type': 'reset', 'confirm': True}}
    with pytest.raises(dashboard_app.DashboardRequestError, match='Reload'):
        new_draft.handle_action({**reset_request, 'revision': retry['persistence']['revision']})
    assert checkpoint.read_bytes() == latest
    revision = new_draft.leagues_payload()['leagues'][0]['persistence']['revision']
    reset = new_draft.handle_action({**reset_request, 'revision': revision})
    assert reset['runtime_state']['actions'] == []
    assert [path.read_bytes() for path in (checkpoint.parent / 'archive').glob('*.json')] == [latest]
    second_bytes = new_package.read_bytes()
    assert 'already exists' in launch('--fresh', '--save-input-snapshot', str(new_package)).status_payload()['error']
    assert new_package.read_bytes() == second_bytes
    assert package.read_bytes() == package_bytes


def install_synthetic_sources(year, patch):
    """Use the original capture time for both synthetic season contracts."""
    raw, _, roster = _synthetic_sources()
    for row in raw['players']:
        row['stats'][0]['seasonId'] = year
    roster['season'] = year
    source = {**_espn_manifest(raw), 'season': year, 'url': pipeline.ESPN_PLAYER_URL.format(season=year)}
    roster_manifest = {
        **fixture_manifest(roster=True, rows=len(roster)),
        'season': year, 'url': pipeline._roster_url(year),
        'sha256': hashlib.sha256(pipeline._roster_csv(roster).encode()).hexdigest(),
    }
    patch.setattr(pipeline, 'fetch_espn_player_payload', lambda _: (raw, source))
    patch.setattr(pipeline, '_load_fresh_roster', lambda _: roster)
    patch.setattr(pipeline, '_roster_manifest', lambda *_: roster_manifest)


def test_record_rollover_and_fail_closed_resume(tmp_path, monkeypatch, capsys):
    services = []
    monkeypatch.setattr(socket.socket, 'connect', lambda *_: pytest.fail('network'))
    monkeypatch.setattr(dashboard_app, '_git_revision', lambda *a, **kw: 'same-revision')
    monkeypatch.setattr(dashboard_app, 'serve_dashboard', lambda service, **kw: services.append(service) or 0)
    profile = tmp_path / 'profile.json'
    runtime = tmp_path / 'runtime'
    request = {'profile_id': 'league'}

    def launch(year, mode):
        return cli.main(['dashboard', '--project-root', str(tmp_path), '--profile', str(profile),
                         '--year', str(year), mode, '--no-browser'])

    def fetch(year):
        with pytest.MonkeyPatch.context() as patch:
            install_synthetic_sources(year, patch)
            return pipeline.load_fresh_inputs(year)

    inputs = {}
    for year in (2026, 2027):
        profile.write_text(json.dumps({**_profile('league', 2).to_dict(), 'season': year}))
        monkeypatch.setattr(dashboard_app, 'load_fresh_inputs', fetch)
        assert launch(year, '--record') == 0
        live = services[-1]
        assert live.status_payload()['season'] == year
        assert f'{year} Draft War Room' in dashboard_app._dashboard_html(year)
        before = live.handle_action({**request, 'action': _record(1000)})
        package, = (runtime / 'draft_inputs' / str(year)).glob('*.json')
        inputs[year] = package.read_bytes()
        assert package.stat().st_mode & 0o777 == 0o600
        assert package.parent.stat().st_mode & 0o777 == 0o700
        monkeypatch.setattr(dashboard_app, 'load_fresh_inputs', lambda *_: pytest.fail('unexpected fetch'))
        assert launch(year, '--record') == 2
        assert launch(year, '--resume') == 0
        restored = services[-1]
        replay = restored.handle_board(request)
        assert replay['input_mode'] == 'offline'
        for field in ('decision_table', 'runtime_state', 'next_pick'):
            assert replay[field] == before[field]
        snapshot = restored.write_snapshot(request)
        evidence = snapshot.with_suffix('')
        assert runtime / 'exports' / f'dashboard_{year}' in snapshot.parents
        assert 'QB 1 (1000)' in (evidence / 'summary.txt').read_text()
        assert json.loads((evidence / 'manifest.json').read_text()) == json.loads(snapshot.read_text())['provenance']
        assert json.loads((evidence / 'diagnostics.json').read_text()) == replay['coverage_report']
        assert json.loads((evidence / 'replay.json').read_text())['state'] == replay['runtime_state']
        assert all(path.stat().st_mode & 0o777 == 0o600 for path in evidence.iterdir())

    checkpoint = live._checkpoint_path(live.profiles['league'])
    saved = checkpoint.read_bytes()
    package.write_bytes(inputs[2027] + b'\n')
    with pytest.raises(dashboard_app.DashboardConflictError, match='original input snapshot'):
        restored.handle_action({**request, 'action': _record(1001)})
    assert launch(2027, '--resume') == 2
    assert checkpoint.read_bytes() == saved
    package.write_bytes(inputs[2026])
    assert launch(2027, '--resume') == 2
    package.unlink()
    (package.parent / 'latest.json').write_bytes(inputs[2027])
    assert launch(2027, '--resume') == 2
    assert str(package) in capsys.readouterr().out
    package.write_bytes(inputs[2027])
    package.chmod(0o600)
    alias = checkpoint.parent / '2027-league.json'
    alias.write_bytes(saved)
    assert launch(2027, '--resume') == 2
    assert 'Multiple checkpoints' in capsys.readouterr().out
    alias.unlink()
    checkpoint.unlink()
    assert launch(2027, '--resume') == 2
    assert not checkpoint.exists()
    assert len(services) == 4
    assert next((runtime / 'draft_inputs/2026').glob('*.json')).read_bytes() == inputs[2026]


def test_missing_config_and_linked_storage_stop_before_fetch(tmp_path, monkeypatch):
    monkeypatch.setattr(dashboard_app, 'load_fresh_inputs', lambda *_: pytest.fail('unexpected fetch'))
    monkeypatch.setattr(dashboard_app, '_git_revision', lambda *a, **kw: 'fixture')
    args = ['dashboard', '--project-root', str(tmp_path), '--year', '2026', '--record']
    assert cli.main(args) == 2
    assert not (tmp_path / 'runtime').exists()
    profile = tmp_path / 'profile.json'
    profile.write_text(json.dumps(_profile('league', 2).to_dict()))
    other = tmp_path / 'elsewhere'
    other.mkdir()
    (tmp_path / 'runtime').symlink_to(other, target_is_directory=True)
    assert cli.main([*args, '--profile', str(profile)]) == 2
    assert not list(other.iterdir())


def test_code_identity_and_storage_root_are_independent(tmp_path, monkeypatch):
    import shutil
    import subprocess

    root = pipeline.PROJECT_ROOT
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip()
    common = subprocess.check_output(
        ['git', 'rev-parse', '--path-format=absolute', '--git-common-dir'], cwd=root, text=True
    ).strip()
    monkeypatch.setenv('GIT_DIR', str(tmp_path / 'unrelated'))
    assert pipeline.project_directory(None, root) == Path(common).parent
    assert pipeline.project_directory(tmp_path, root) == tmp_path.resolve()
    assert pipeline._git_revision(tmp_path, require_clean=True) == head
    copy = tmp_path / 'src/ffbayes'
    shutil.copytree(pipeline.PACKAGE, copy)
    monkeypatch.setattr(pipeline, 'PACKAGE', copy)
    source = copy / 'draft_2026/engine.py'
    source.write_bytes(source.read_bytes() + b'\n# synthetic local edit\n')
    with pytest.raises(pipeline.OutputProvenanceError, match='restore'):
        pipeline._git_revision(tmp_path, require_clean=True)
    assert pipeline._git_revision(tmp_path).startswith('sha256:')


@pytest.fixture
def automatic_draft(tmp_path, monkeypatch):
    install_synthetic_sources(2026, monkeypatch)
    monkeypatch.setattr(dashboard_app, '_git_revision', lambda *a, **kw: 'same-revision')
    services = []
    monkeypatch.setattr(dashboard_app, 'serve_dashboard', lambda service, **kw: services.append(service) or 0)

    def launch(mode, *ids):
        args = ['dashboard', '--year', '2026', '--project-root', str(tmp_path), mode]
        for key in ids:
            profile = tmp_path / f'{key}.json'
            profile.write_text(json.dumps(_profile(key, 2).to_dict()))
            args.extend(['--profile', str(profile)])
        return cli.main(args)

    return launch, services


@pytest.mark.parametrize('change', ['removed', 'recomputed'])
def test_automatic_recovery_requires_bound_bytes(automatic_draft, tmp_path, change, monkeypatch):
    launch, services = automatic_draft
    assert launch('--record', 'one') == 0
    monkeypatch.setattr(dashboard_app, 'load_fresh_inputs', lambda *_: pytest.fail('unexpected fetch'))
    package, = (tmp_path / 'runtime/draft_inputs/2026').glob('*.json')
    checkpoint, = (tmp_path / 'runtime/draft_state').glob('*.json')
    original = package.read_bytes()
    saved = checkpoint.read_bytes()
    package.write_bytes(original + b'\n')
    edited = json.loads(saved)
    if change == 'removed':
        del edited['snapshot_sha256']
    else:
        edited['snapshot_sha256'] = hashlib.sha256(package.read_bytes()).hexdigest()
    checkpoint.write_text(json.dumps(edited))
    assert launch('--resume', 'one') == 2
    assert len(services) == 1
    package.write_bytes(original)
    checkpoint.write_bytes(saved)
    assert launch('--resume', 'one') == 0


def test_interrupted_profile_set_cannot_adopt_overlapping_recording(automatic_draft, tmp_path, monkeypatch):
    launch, services = automatic_draft
    write = dashboard_app.DashboardService._write_checkpoint

    def interrupted(self, profile, *args, **kwargs):
        if profile.profile_id == 'two':
            raise OSError('interrupted setup')
        write(self, profile, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(dashboard_app.DashboardService, '_write_checkpoint', interrupted)
        assert launch('--record', 'one', 'two') == 2
    assert not services
    checkpoint, = (tmp_path / 'runtime/draft_state').glob('*.json')
    saved = checkpoint.read_bytes()
    assert launch('--resume', 'one', 'two') == 2
    assert launch('--record', 'two', 'one') == 2
    assert launch('--record', 'two') == 0
    services[-1].handle_action({'profile_id': 'two', 'action': _record(1000)})
    assert launch('--resume', 'one', 'two') == 2
    assert checkpoint.read_bytes() == saved
    assert launch('--resume', 'two') == 0
    assert services[-1].handle_board({'profile_id': 'two'})['current_pick'] == 2


def test_recorded_set_order_and_repeated_launch(automatic_draft, tmp_path, monkeypatch):
    launch, services = automatic_draft
    assert launch('--record', 'one', 'two') == 0
    services[-1].handle_action({'profile_id': 'one', 'action': _record(1000)})
    monkeypatch.setattr(dashboard_app, 'load_fresh_inputs', lambda *_: pytest.fail('unexpected fetch'))
    files = {file: file.read_bytes() for file in (tmp_path / 'runtime').rglob('*.json')}
    assert launch('--record', 'two', 'one') == 2
    assert launch('--resume', 'two', 'one') == 0
    assert services[-1].handle_board({'profile_id': 'one'})['current_pick'] == 2
    assert services[-1].handle_board({'profile_id': 'two'})['current_pick'] == 1
    assert {file: file.read_bytes() for file in (tmp_path / 'runtime').rglob('*.json')} == files


def test_consecutive_advice_survives_offline_resume_and_export(automatic_draft, monkeypatch):
    launch, services = automatic_draft
    assert launch('--record', 'one') == 0
    live = services[-1]
    request = {'profile_id': 'one'}
    live.handle_board({**request, 'draft_slot': 1})
    live.handle_action({**request, 'action': _record(1000, 'mine')})
    live.handle_board({**request, 'current_pick': 19})
    turn = live.handle_action({**request, 'action': _record(1048)})
    assert (turn['current_pick'], turn['next_pick'], turn['timing_status']) == (20, 21, 'back_to_back')
    rows = turn['decision_table']
    assert {row['recommendation'] for row in rows} == {'mine', 'taken', 'back_to_back'}
    choices = [row for row in rows if row['is_available'] and row['is_draftable']]
    advice = turn['analytics']['recommendation']
    assert advice['primary']['name'] == choices[0]['name']
    assert advice['fallbacks'] and not advice['can_wait']
    for row in [advice['primary'], *advice['fallbacks'], *turn['analytics']['timing_frontier']]:
        assert row['lane'] == row['recommendation'] == 'back_to_back'
        assert row['availability_next_pick'] is None
    for amended in ({'next_pick': None}, {'next_pick': 22}, {'timing_status': 'active'}):
        with pytest.raises(pipeline.OutputProvenanceError, match='Draft timing'):
            pipeline.validate_output_provenance({**turn, **amended})
    visible = pipeline.render_dashboard_html(turn).split('<script')[0]
    assert visible.count('Back-to-back picks') == 1 + sum(
        row['is_available'] and row['is_draftable'] for row in rows[:100]
    )
    assert all(word not in visible for word in ('Unavailable', 'draft_now', 'can_wait', 'back_to_back'))

    monkeypatch.setattr(dashboard_app, 'load_fresh_inputs', lambda *_: pytest.fail('unexpected fetch'))
    assert launch('--resume', 'one') == 0
    resumed = services[-1]
    snapshot = resumed.write_snapshot(request)
    export = json.loads(snapshot.read_text())
    assert export['decision_table'] == rows
    assert export['analytics']['recommendation'] == advice
    assert export['provenance']['board_sha256'] == turn['provenance']['board_sha256']
    replay = json.loads((snapshot.with_suffix('') / 'replay.json').read_text())
    assert replay['state'] == turn['runtime_state']
    checkpoint = resumed._checkpoint_path(resumed.profiles['one'])
    saved = checkpoint.read_bytes()
    assert replay['recommendation_sha256'] == json.loads(saved)['recommendation_sha256']

    def interrupt(*args, **kwargs):
        raise OSError('interrupted turn')

    with monkeypatch.context() as patch:
        patch.setattr(dashboard_app.os, 'replace', interrupt)
        with pytest.raises(dashboard_app.DashboardPersistenceError, match='interrupted turn'):
            resumed.handle_action({**request, 'action': _record(1049, 'mine')})
    assert checkpoint.read_bytes() == saved
    assert resumed.handle_board(request)['timing_status'] == 'back_to_back'
    stale = {**request, 'revision': turn['persistence']['revision']}
    after = resumed.handle_action({**request, 'action': _record(1049, 'mine')})
    assert after['timing_status'] == 'active'
    with pytest.raises(dashboard_app.DashboardRequestError, match='Reload'):
        resumed.write_snapshot(stale)


def test_flat_shallow_record_and_preview_leave_no_state(automatic_draft, tmp_path, monkeypatch, capsys):
    launch, services = automatic_draft
    raw, _, roster = _synthetic_sources()
    raw['players'] = raw['players'][:3]
    for row in raw['players']:
        row['ownership']['averageDraftPosition'] = 9
    monkeypatch.setattr(pipeline, 'fetch_espn_player_payload', lambda year: (raw, _espn_manifest(raw)))
    monkeypatch.setattr(pipeline, '_load_fresh_roster', lambda year: roster)
    assert launch('--record', 'one') == 2
    message = capsys.readouterr().out
    assert launch('--fresh', 'one') == 0
    for detail in (message, services[-1].status_payload()['error']):
        assert 'inadequate' in detail and 'flat' in detail and '3/3 eligible (100.0%)' in detail
    assert not (tmp_path / 'runtime').exists()


@pytest.mark.parametrize(('clock', 'failure'), [
    ('2026-08-11T00:00:00Z', 'future'),
    ('2026-08-29T00:00:00Z', 'roster'),
    ('2026-08-22T20:00:00-04:00', None),
])
@pytest.mark.parametrize('offline', [False, True])
def test_sequential_capture_clocks(tmp_path, monkeypatch, clock, failure, offline):
    install_synthetic_sources(2026, monkeypatch)
    inputs = pipeline.load_fresh_inputs(2026)
    path = tmp_path / 'capture.json'
    pipeline.save_input_snapshot(path, inputs, 2026)
    package = json.loads(path.read_bytes())
    source = package['source_manifests'][0]
    source['fetched_at'] = clock
    monkeypatch.setattr(pipeline, 'fetch_espn_player_payload', lambda _: (inputs.payload, source))

    def load():
        return pipeline._read_input_snapshot(package, 2026) if offline else pipeline.load_fresh_inputs(2026)

    if failure:
        with pytest.raises(pipeline.SemanticInputError, match=failure):
            load()
    else:
        assert load().coverage == inputs.coverage


def test_downstream_depth_retains_concentration(automatic_draft, tmp_path, monkeypatch, capsys):
    launch, services = automatic_draft
    assert launch('--fresh', 'one') == 0
    assert services[-1].status_payload()['status'] == 'ready'
    raw, _, _ = _synthetic_sources()
    for row in raw['players']:
        row['ownership']['averageDraftPosition'] = 170
    raw['players'][-1]['ownership']['averageDraftPosition'] = 17
    monkeypatch.setattr(pipeline, 'fetch_espn_player_payload', lambda year: (raw, _espn_manifest(raw)))
    assert launch('--fresh', 'one') == 0
    status = services[-1].status_payload()
    assert status['status'] == 'blocked'
    capsys.readouterr()
    assert launch('--record', 'one') == 2
    record = capsys.readouterr().out
    assert pipeline.main(['--profile', str(tmp_path / 'one.json'), '--project-root', str(tmp_path)]) == 4
    for message in (status['error'], record, json.loads(capsys.readouterr().out)['failure_mode']):
        assert 'Invalid replacement demand for QB' in message
        assert 'Most frequent ADP 170 · 413/414 eligible (99.8%)' in message
    assert 'depth' in status['source']
    assert not (tmp_path / 'runtime').exists()
