"""Manual synthetic loopback benchmark. Run with PYTHONPATH=src python tests/benchmark_draft_actions.py."""

import hashlib
import json
import statistics
import tempfile
import threading
import time
from pathlib import Path
from urllib.request import Request, urlopen

import pandas as pd
from test_draft_2026_dashboard_service import (
    DashboardService,
    FreshInputs,
    _players,
    _profile,
    fixture_coverage,
    fixture_manifest,
)

from ffbayes.draft_2026.dashboard_app import create_http_server
from ffbayes.draft_2026.draft_state import DraftState


def benchmark(scale, start, root):
    counts = dict(QB=30, RB=80, WR=100, TE=40, DST=20, K=20)
    players = _players({p: n * scale for p, n in counts.items()})
    inputs = FreshInputs(
        payload={'players': []},
        source_manifest=fixture_manifest(rows=len(players)),
        roster=pd.DataFrame(),
        roster_manifest=fixture_manifest(roster=True, rows=len(players)),
        players=players,
        coverage=fixture_coverage(players),
    )
    service = DashboardService(
        inputs,
        [_profile('single', 1), _profile('double', 2)],
        project_root=root,
        run_root=root / 'run',
        code_revision='fixture',
    )
    by_position = {
        p: iter(group.espn_id.tolist()) for p, group in players.groupby('position')
    }
    order = 'RB WR RB WR TE QB WR RB DST K RB WR TE QB RB WR'.split()
    actions = []
    for round_number, position in enumerate(order):
        for slot in range(10):
            actions.append(
                dict(
                    type='record',
                    player_id=next(by_position[position]),
                    disposition='mine'
                    if slot == (5 if round_number % 2 else 4)
                    else 'taken',
                )
            )
    with create_http_server(service) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            for profile in service.profiles:
                state = DraftState(draft_slot=5)
                for action in actions[: start - 1]:
                    state = state.record(action['player_id'], action['disposition'])
                service._state[profile] = state
                revision = service._persistence_payload(profile)['revision']
                samples = []
                digest = hashlib.sha256()
                for pick, action in enumerate(actions[start - 1 : start + 9], start):
                    before = time.perf_counter()
                    data = json.dumps(
                        dict(profile_id=profile, revision=revision, action=action)
                    ).encode()
                    with urlopen(
                        Request(
                            f'http://127.0.0.1:{server.server_port}/api/action',
                            data,
                            {'Content-Type': 'application/json'},
                        ),
                        timeout=60,
                    ) as response:
                        result = json.load(response)
                    samples.append((time.perf_counter() - before) * 1000)
                    assert result['current_pick'] == pick + 1
                    revision = result['persistence']['revision']
                    digest.update(
                        json.dumps(result['decision_table'], sort_keys=True).encode()
                    )
                print(
                    len(players),
                    start,
                    profile,
                    len(samples),
                    statistics.median(samples),
                    statistics.quantiles(samples, n=100, method='inclusive')[94],
                    digest.hexdigest(),
                    samples,
                    flush=True,
                )
        finally:
            server.shutdown()
            thread.join()


if __name__ == '__main__':
    for scale in (1, 2):
        for start in (1, 84, 145):
            with tempfile.TemporaryDirectory() as directory:
                benchmark(scale, start, Path(directory))
