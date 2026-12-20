from __future__ import annotations

import os
import tempfile
from dataclasses import replace
from pathlib import Path

import pandas as pd
from test_draft_2026_dashboard_service import _players, _profile
from test_draft_2026_pipeline import fixture_coverage, fixture_manifest

from ffbayes.draft_2026.dashboard_app import (
    DashboardService,
    _checkpoint_filename,
    create_http_server,
)
from ffbayes.draft_2026.pipeline import FreshInputs

players = _players()
if os.environ.get('FFBAYES_FIXTURE_ONE_OUTLIER') == '1':
    players['adp'] = 10.5
    players.loc[0, 'adp'] = 11.0
players['pro_team_id'] = [14 if i % 2 else 17 for i in range(len(players))]
players.loc[players['name'].eq('WR 100'), 'name'] = "Renée O’Neil"
players.loc[players['name'].eq('RB 80'), 'name'] = "Alex Taylor"
players.loc[players['name'].eq('TE 40'), 'name'] = "Alex Taylor"
inputs = FreshInputs(
    payload={'players': []},
    source_manifest=fixture_manifest(rows=len(players)),
    roster=pd.DataFrame(),
    roster_manifest=fixture_manifest(roster=True, rows=len(players)),
    players=players,
    coverage=fixture_coverage(players),
)
shared = os.environ.get('FFBAYES_FIXTURE_SHARED')
checkpoints = Path(shared) if shared else Path(tempfile.mkdtemp(prefix='ffbayes-browser-checkpoint-'))
preview = os.environ.get('FFBAYES_FIXTURE_PREVIEW') == '1'
if not preview and not shared:
    (checkpoints / _checkpoint_filename(_profile('recovery', 1))).write_text('{bad', encoding='utf-8')
reuse_port = os.environ.get('FFBAYES_REUSE_PORT')
service = DashboardService(
    inputs,
    [replace(_profile('demo', 2), league_name='Regular draft')] if reuse_port else [
        replace(_profile('bill', 2), league_name='Twin <draft>' if shared else 'Practice league'),
        replace(_profile('family', 1), league_name='Twin <draft>' if shared else 'Second league'),
        replace(_profile('recovery', 1), league_name='family · Twin <draft>' if shared else 'Draft recovery'),
    ],
    project_root=Path.cwd(),
    run_root=Path.cwd() / 'runtime' / 'runs' / 'browser-fixture',
    code_revision='browser-fixture',
    can_save_draft=not preview,
    checkpoint_root=checkpoints,
)
server = create_http_server(service, int(reuse_port or 0))
print(f'PORT={server.server_address[1]}', flush=True)
try:
    server.serve_forever()
finally:
    server.server_close()
