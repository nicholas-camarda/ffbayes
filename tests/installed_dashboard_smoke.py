"""Run against a pip --target installation, with no source checkout on sys.path."""

import json
import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

# Replace only external adapters. Prohibit even DNS during offline replay.
NETWORK_GUARD = """
import os, socket
from pathlib import Path

def forbidden(*args, **kwargs):
    Path('unexpected-network').touch()
    raise AssertionError('network access')

socket.socket.connect = socket.socket.connect_ex = socket.getaddrinfo = forbidden
"""

FIXTURE = NETWORK_GUARD + """
try:
    import pytest
    from test_draft_2026_replay import install_synthetic_sources, _profile, pipeline
    import json
    year = int(os.environ['YEAR'])
    assert pipeline.PACKAGE == Path(os.environ['TARGET']) / 'ffbayes'
    Path('league.json').write_text(json.dumps({**_profile('league', 2).to_dict(), 'season': year}))
    if os.environ['MODE'] == '--record':
        install_synthetic_sources(year, pytest.MonkeyPatch())
    else:
        pipeline.fetch_espn_player_payload = pipeline._load_fresh_roster = forbidden
except BaseException as exc:
    raise SystemExit(str(exc))
"""


def dashboard_client(proc, profile_id):
    for line in proc.stdout:
        if line.startswith('http://127.0.0.1:'):
            url = line.strip()
            break
    else:
        raise AssertionError('launch failed')

    with urlopen(url, timeout=20) as response:
        page = response.read().decode('utf-8')
        demo = profile_id == 'demo'
        assert response.headers['X-FFBayes-Mode'] == ('demo' if demo else 'regular')
        assert f'const demo={str(demo).lower()};' in page
        assert page.count('<style>') == 4 and '<script>' in page
        assert '<script src' not in page and '<link' not in page
        assert '__SEASON__' not in page and '__DEMO' not in page
        assert 'id="sync-clock"' in page and 'id="snapshot"' in page

    def post(endpoint, **fields):
        data = json.dumps(dict(profile_id=profile_id, **fields)).encode()
        with urlopen(Request(url + endpoint, data=data), timeout=20) as response:
            return json.load(response)

    return post


def run_demo(target, root, stop):
    # No tests, profile or checkout on the demo's import path.
    (root / 'sitecustomize.py').write_text(NETWORK_GUARD)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (root, target))),
               TMPDIR=str(root), PYTHONDONTWRITEBYTECODE='1')
    command = [str(target / 'bin/ffbayes'), 'dashboard', '--demo', '--no-browser']
    with subprocess.Popen(command, cwd=root, env=env, stdout=subprocess.PIPE, text=True) as proc:
        try:
            post = dashboard_client(proc, 'demo')
            board = post('api/board')
            assert board['input_mode'] == 'demo'
            assert board['provenance']['code_revision'].startswith('sha256:')
            saved = post('api/action', revision=board['persistence']['revision'],
                         action=dict(type='record', player_id=900000, disposition='taken'))
            assert saved['current_pick'] == 2
            export = Path(post('api/snapshot', revision=saved['persistence']['revision'])['path'])
            assert export.is_relative_to(root) and export.is_file()
        finally:
            proc.send_signal(stop)
            assert proc.wait(timeout=10) == 0
    assert not list(root.glob('ffbayes-demo-*')) and not export.exists()
    assert not (root / 'runtime').exists() and not (root / 'unexpected-network').exists()
    print('Installed demo opened, recorded, exported and cleaned up offline', flush=True)


def run(target, root):
    for stop in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        run_demo(target, root, stop)
    (root / 'sitecustomize.py').write_text(FIXTURE)
    tests = Path(__file__).resolve().parent
    env = dict(os.environ, TARGET=str(target), PYTHONPATH=os.pathsep.join(map(str, (root, target, tests))),
               PYTHONDONTWRITEBYTECODE='1')
    for year in ('2026', '2027'):
        command = [str(target / 'bin/ffbayes'), 'dashboard', '--year', year, '--no-browser']
        env.update(YEAR=year, MODE='preview')
        for args, expected in [([], '--project-root'), (['--project-root', '.'], f'example_{year}.json')]:
            result = subprocess.run(command + args, cwd=root, env=env, capture_output=True, text=True, timeout=20)
            assert result.returncode == 2 and expected in result.stderr, result
            assert not (root / 'unexpected-network').exists()
        command.extend(['--project-root', '.', '--profile', 'league.json'])
        for mode in ('--record', '--resume'):
            env['MODE'] = mode
            with subprocess.Popen(command + [mode], cwd=root, env=env, stdout=subprocess.PIPE, text=True) as proc:
                try:
                    post = dashboard_client(proc, 'league')
                    board = post('api/board')
                    assert board['season'] == int(year)
                    assert board['provenance']['code_revision'].startswith('sha256:')
                    if mode == '--record':
                        saved = post('api/action', revision=board['persistence']['revision'],
                                     action=dict(type='record', player_id=1000, disposition='taken'))
                    else:
                        assert board['input_mode'] == 'offline'
                        assert board['runtime_state']['taken_ids'] == [1000]
                        assert board['decision_table'] == saved['decision_table']
                        assert board['analytics']['recommendation'] == saved['analytics']['recommendation']
                        result = post('api/snapshot', revision=board['persistence']['revision'])
                        export = Path(result['path'])
                        assert export.is_relative_to(root / 'runtime/exports' / f'dashboard_{year}')
                        assert export.with_suffix('').joinpath('summary.txt').is_file()
                    assert not (root / 'unexpected-network').exists()
                    print(year, mode, board['current_pick'], board['provenance']['board_sha256'], flush=True)
                finally:
                    proc.send_signal(signal.SIGINT)
                    proc.wait(timeout=10)
    assert not list(target.rglob('runtime'))


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as directory:
        run(Path(sys.argv[1]).resolve(), Path(directory).resolve())
