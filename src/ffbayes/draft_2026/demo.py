"""Deterministic practice league and fictional inputs for the local dashboard."""

from __future__ import annotations

import pandas as pd

from .engine import score_projections
from .league import LeagueProfile
from .pipeline import FreshInputs, _sha256_json
from .sources import ESPN_TEAM_ABBRS, CoverageRequirements, validate_source_coverage

_FIRST = 'Ari Bo Cal Dax Eli Finn Gus Hugo Ian Jax Kai Leon Milo Nico Otto Pax Quinn Remy Sol Theo Wes Zane'.split()
_LAST = 'Vale Birch Cove Flint Gale Haven Lake Moss North Pine Reed Shore Stone Thorne West Ash Brook Dune Hart Lark Wynn Frost'.split()
# Starting ADP, spacing and season stat lines at the top of each position.
_LINES = {
    'RB': (1, 2.8, {'24': 1500, '25': 15, '42': 450, '53': 56}),
    'WR': (2, 2.6, {'42': 1600, '43': 12, '53': 112}),
    'QB': (24, 6, {'3': 4600, '4': 36, '24': 500, '25': 6}),
    'TE': (18, 7, {'42': 1100, '43': 9, '53': 90}),
    'K': (129, 3, {'85': 140}),
    'DST': (125, 3, {'80': 150}),
}


def demo_inputs() -> tuple[FreshInputs, LeagueProfile]:
    date = pd.Timestamp('2026-08-23', tz='UTC')
    profile = LeagueProfile.from_mapping(
        {
            'profile_id': 'demo',
            'league_name': 'Synthetic demo',
            'season': 2026,
            'team_count': 10,
            'draft_format': 'snake',
            'draft_slot': 2,
            'scoring_label': 'Half PPR',
            'scoring_items': {
                '3': 0.04,
                '4': 4,
                '24': 0.1,
                '25': 6,
                '42': 0.1,
                '43': 6,
                '53': 0.5,
                '80': 1,
                '85': 1,
            },
            'scoring_overrides': {},
            'bonuses': [],
            'roster_slots': {
                'QB': 1,
                'RB': 2,
                'WR': 2,
                'TE': 1,
                'FLEX': 2,
                'DST': 1,
                'K': 1,
            },
            'bench_slots': 6,
            'ir_slots': 1,
            'flex_eligible': ['RB', 'WR', 'TE'],
            'waiver_type': 'FAAB',
            'waiver_constraints': [],
            'settings_source': 'synthetic',
            'settings_verified_at': date.isoformat(),
        }
    )
    requirements = CoverageRequirements.production()
    teams = list(ESPN_TEAM_ABBRS)
    rows: list[dict[str, object]] = []
    for position, (start, spacing, line) in _LINES.items():
        for rank in range(requirements.minimum_players[position]):
            index = len(rows)
            team = teams[index % len(teams)]
            name = f'{_FIRST[index % len(_FIRST)]} {_LAST[(index + index // len(_FIRST)) % len(_LAST)]}'
            if position == 'DST':
                name = f'{min(ESPN_TEAM_ABBRS[team])} Defense'
            factor = 1 / (1 + rank / (16 if position == 'QB' else 38))
            stats = {key: value * factor for key, value in line.items()}
            rows.append(
                {
                    'espn_id': -16000 - team if position == 'DST' else 900000 + index,
                    'name': name,
                    'position': position,
                    'pro_team_id': team,
                    'projection_stats': stats,
                    'projection_season': 2026,
                    'adp': start + rank * spacing,
                    'adp_updated_at': date,
                    'eligibility_status': 'current',
                }
            )
    players = pd.DataFrame(rows)
    coverage = validate_source_coverage(
        score_projections(players, profile), 2026, requirements, as_of=date
    )
    roster = players[['espn_id', 'name', 'position', 'pro_team_id']]
    common = {'season': 2026, 'fetched_at': date.isoformat()}
    return FreshInputs(
        payload={'players': rows},
        players=players,
        roster=roster,
        coverage=coverage,
        source_manifest={
            **common,
            'source': 'synthetic_players',
            'url': 'demo:players',
            'reported_players': len(rows),
            'sha256': _sha256_json(rows),
        },
        roster_manifest={
            **common,
            'source': 'synthetic_roster',
            'url': 'demo:roster',
            'rows': len(roster),
            'sha256': _sha256_json(roster.to_dict('records')),
        },
    ), profile
