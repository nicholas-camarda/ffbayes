"""The practice command must never discover or modify an operator's draft."""

import json
import socket
from pathlib import Path

import pytest

from ffbayes import cli
from ffbayes.draft_2026 import dashboard_app as app
from ffbayes.draft_2026.pipeline import (
    OutputProvenanceError,
    validate_output_provenance,
)


@pytest.mark.parametrize('options', [
    [], ['--demo', '--record'], ['--demo', '--resume'], ['--demo', '--fresh'],
    ['--demo', '--profile', 'missing'], ['--demo', '--project-root', '.'],
    ['--demo', '--output-root', '.'], ['--demo', '--save-input-snapshot', 'file'],
    ['--demo', '--input-snapshot', 'missing'], ['--demo', '--year', '2027'],
])
def test_reject_missing_year_or_mixed_modes(options, monkeypatch):
    monkeypatch.setattr(app, 'project_directory', lambda *args: pytest.fail('read project'))
    monkeypatch.setattr(app, 'serve_dashboard', lambda *args, **kw: pytest.fail('served invalid command'))
    assert cli.main(['dashboard', *options]) == 2


def test_demo_is_disposable_and_isolated(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    marker = tmp_path / 'config/leagues/ignored.local.json'
    marker.parent.mkdir(parents=True)
    marker.write_text('invalid')
    before = set(tmp_path.rglob('*'))

    def forbidden(*args, **kwargs):
        pytest.fail('Demo contacted a provider or opened project files')

    for name in ('project_directory', 'default_profile_paths', '_load_profiles',
                 'load_fresh_inputs', 'load_input_snapshot', 'save_input_snapshot'):
        monkeypatch.setattr(app, name, forbidden)
    monkeypatch.setattr(socket, 'getaddrinfo', forbidden)
    monkeypatch.setattr(socket.socket, 'connect', forbidden)
    roots: list[Path] = []

    def practice(service, **options):
        assert options == {'port': 1234, 'open_browser': False}
        assert list(service.profiles) == ['demo']
        roots.append(service.project_root)
        request = {'profile_id': 'demo'}
        board = service.handle_board(request)
        assert board['input_mode'] == 'demo' and board['current_pick'] == 1
        assert board['runtime_state']['actions'] == []
        assert len(board['decision_table']) == 414
        assert len({row['name'] for row in board['decision_table']}) == 414
        for position in ('RB', 'WR', 'TE', 'QB', 'K', 'DST'):
            rows = [r for r in board['decision_table'] if r['position'] == position]
            assert len({r['projected_points'] for r in rows}) == len(rows) > 10
        validate_output_provenance(board, demo=True)
        with pytest.raises(OutputProvenanceError, match='identity'):
            validate_output_provenance(board)
        take = dict(request, revision=board['persistence']['revision'],
                    action={'type': 'record', 'player_id': 900000, 'disposition': 'taken'})
        updated = service.handle_action(take)
        assert updated['analytics']['recommendation']['primary']['name'] == 'Bo Birch'
        with pytest.raises(app.DashboardConflictError):
            service.handle_action(take)
        export = service.write_snapshot(request)
        assert export.is_relative_to(roots[-1])
        assert json.loads(export.read_text())['runtime_state']['taken_ids'] == [900000]
        assert 'Synthetic demo' in export.with_suffix('').joinpath('summary.txt').read_text()
        if len(roots) == 1:
            raise KeyboardInterrupt
        return 0

    monkeypatch.setattr(app, 'serve_dashboard', practice)
    args = ['dashboard', '--demo', '--no-browser', '--port', '1234']
    with pytest.raises(KeyboardInterrupt):
        cli.main(args)
    assert not roots[0].exists()
    assert cli.main(args) == 0
    assert roots[0] != roots[1] and not roots[1].exists()
    assert set(tmp_path.rglob('*')) == before and marker.read_text() == 'invalid'
