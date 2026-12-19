"""Assemble the self-contained live page from packaged browser sources."""

import json
from importlib.resources import files
from typing import Mapping

INCLUDES = ('base.css', 'analysis.css', 'market.css', 'dashboard.css', 'dashboard.js')
ASSETS = ('dashboard.html', *INCLUDES)


def load_assets() -> dict[str, bytes]:
    root = files('ffbayes.draft_2026').joinpath('browser')
    assets = {}
    for name in ASSETS:
        data = root.joinpath(name).read_bytes()
        if not data.strip():
            raise ValueError(f'Empty dashboard asset: {name}')
        assets[name] = data
    return assets


def render_dashboard(
    season: int = 2026, *, demo: bool = False, assets: Mapping[str, bytes] | None = None
) -> str:
    if assets is None:
        assets = load_assets()
    page = assets['dashboard.html'].decode('utf-8')
    for name in INCLUDES:
        marker = '{{' + name + '}}'
        if page.count(marker) != 1:
            raise ValueError(f'Expected one dashboard include for {name}')
        page = page.replace(marker, assets[name].decode('utf-8'))
    return page.replace('__SEASON__', str(season)).replace('__DEMO__', json.dumps(demo)).replace(
        '__DEMO_NOTICE__',
        '<p class="notice">Synthetic demo · Ctrl+C in the terminal clears picks and exports.</p>'
        if demo else '',
    )
