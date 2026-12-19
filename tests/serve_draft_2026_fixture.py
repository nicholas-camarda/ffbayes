from __future__ import annotations

import tempfile
from dataclasses import replace
from pathlib import Path

import pandas as pd
from test_draft_2026_dashboard_service import _players, _profile

from ffbayes.draft_2026.dashboard_app import DashboardService, create_http_server
from ffbayes.draft_2026.pipeline import FreshInputs

players = _players()
players['pro_team_id'] = [14 if i % 2 else 17 for i in range(len(players))]
players.loc[players['name'].eq('WR 100'), 'name'] = "Renée O’Neil"
players.loc[players['name'].eq('RB 80'), 'name'] = "Alex Taylor"
players.loc[players['name'].eq('TE 40'), 'name'] = "Alex Taylor"
inputs = FreshInputs(
    payload={'players': []},
    source_manifest={'season': 2026, 'sha256': 'espn-fixture', 'fetched_at': '2026-08-23T00:00:00Z'},
    roster=pd.DataFrame(),
    roster_manifest={'season': 2026, 'sha256': 'roster-fixture', 'fetched_at': '2026-08-23T00:00:00Z'},
    players=players,
    coverage={'status': 'passed', 'rows': len(players)},
)
checkpoints = Path(tempfile.mkdtemp(prefix='ffbayes-browser-checkpoint-'))
(checkpoints / '2026-recovery.json').write_text('{bad', encoding='utf-8')
service = DashboardService(
    inputs,
    [
        replace(_profile('bill', 2), league_name='Practice league'),
        replace(_profile('family', 1), league_name='Second league'),
        replace(_profile('recovery', 1), league_name='Draft recovery'),
    ],
    project_root=Path.cwd(),
    run_root=Path.cwd() / 'runtime' / 'runs' / 'browser-fixture',
    code_revision='browser-fixture',
    checkpoint_root=checkpoints,
)
server = create_http_server(service, 0)
print(f'PORT={server.server_address[1]}', flush=True)
try:
    server.serve_forever()
finally:
    server.server_close()
