import json
from pathlib import Path


def test_browser_checks_share_one_canonical_fixture_entry_point():
    root = Path(__file__).resolve().parents[1]
    scripts = json.loads((root / 'package.json').read_text())['scripts']
    assert scripts['test'] == scripts['smoke'] == 'node tests/dashboard_smoke.mjs'
    smoke = (root / 'tests/dashboard_smoke.mjs').read_text()
    for case in ('browser', 'hostile'):
        assert smoke.count(f'test_draft_2026_dashboard_{case}.mjs') == 1
    assert 'site' not in smoke
