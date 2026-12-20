"""Isolated current-season draft pipeline and output provenance contract."""

from __future__ import annotations

import argparse
import hashlib
import html
import io
import json
import math
import os
import re
import subprocess
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence, TypeGuard
from uuid import uuid4

import nflreadpy as nfl
import pandas as pd
import requests
from nflreadpy.config import CacheMode, get_config, update_config

from ffbayes.draft_2026.browser_assets import ASSETS
from ffbayes.draft_2026.draft_state import DraftAction, DraftState
from ffbayes.draft_2026.engine import build_draft_board, timing_status
from ffbayes.draft_2026.league import LeagueProfile, LeagueProfileError
from ffbayes.draft_2026.sources import (
    ESPN_PLAYER_URL,
    CoverageRequirements,
    SemanticInputError,
    espn_team_abbreviations,
    fetch_espn_player_payload,
    parse_espn_player_payload,
    reconcile_current_players,
    validate_source_coverage,
)
from ffbayes.storage import private_directory, publish

SCHEMA_VERSION = 'draft_2026_v1'
PACKAGE = Path(__file__).resolve().parents[1]
PROJECT_ROOT = PACKAGE.parents[1]
SUPPORTED_SEASONS = (2026, 2027)


def _git_environment() -> dict[str, str]:
    return {key: value for key, value in os.environ.items() if not key.startswith('GIT_')}


def project_directory(explicit: Path | None, checkout: Path) -> Path:
    if explicit is not None:
        root = explicit.expanduser().resolve(strict=True)
        if not root.is_dir():
            raise ValueError(f'Expected a project directory: {root}')
        return root
    if PACKAGE.parent.name != 'src' or not (PROJECT_ROOT / 'pyproject.toml').is_file():
        raise ValueError('Installed command requires --project-root pointing to an existing data directory')
    if (checkout / '.git').is_file():
        common = subprocess.check_output(
            ['git', 'rev-parse', '--path-format=absolute', '--git-common-dir'],
            cwd=checkout, text=True, env=_git_environment(),
        )
        return Path(common.strip()).parent
    return checkout


PROFILE_ROOT = PROJECT_ROOT / 'config' / 'leagues'
EXAMPLE_PROFILE = PROFILE_ROOT / 'example_2026.json'


def default_profile_paths(root: Path | None = None, year: int = 2026) -> tuple[Path, ...]:
    """Return local profiles when present, otherwise the portable example."""
    directory = root / 'config' / 'leagues' if root else PROFILE_ROOT
    local_profiles = tuple(sorted(directory.glob('*.local.json')))
    example = directory / f'example_{year}.json' if root else EXAMPLE_PROFILE
    return local_profiles or (example,)


class OutputProvenanceError(ValueError):
    """Raised when a board output cannot be tied to its validated inputs."""


@dataclass(frozen=True)
class FreshInputs:
    """One validated source snapshot shared by every league board in a run."""

    payload: dict[str, Any]
    source_manifest: dict[str, Any]
    roster: pd.DataFrame
    roster_manifest: dict[str, Any]
    players: pd.DataFrame
    coverage: dict[str, Any]
    snapshot_sha256: str | None = None


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value, sort_keys=True, separators=(',', ':'), allow_nan=False, default=_json_value
    )


def _sha256_json(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode('utf-8')).hexdigest()


def _json_value(value: Any) -> Any:
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if hasattr(value, 'item'):
        return value.item()
    if pd.isna(value):
        return None
    raise TypeError(f'Unsupported JSON value: {type(value).__name__}')


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    def clean(value: Any) -> Any:
        if isinstance(value, float) and not math.isfinite(value):
            return None
        if isinstance(value, dict):
            return {key: clean(item) for key, item in value.items()}
        if isinstance(value, list):
            return [clean(item) for item in value]
        return value

    return clean(frame.to_dict(orient='records'))


def player_input_digest(players: pd.DataFrame) -> str:
    """Fingerprint the ordered player data passed to the scoring engine."""
    # Missing market rank fields and infinite values have distinct encodings.
    canonical = json.dumps(
        players.to_dict(orient='split'), sort_keys=True,
        separators=(',', ':'), default=_json_value,
    )
    return hashlib.sha256(canonical.encode('utf-8')).hexdigest()


def _input_evidence(
    manifests: Sequence[Mapping[str, Any]], coverage: Mapping[str, Any], players_sha256: str
) -> str:
    return _sha256_json({
        'source_manifests': list(manifests),
        'coverage_report': dict(coverage),
        'players_sha256': players_sha256,
    })


def _valid_digest(value: object) -> TypeGuard[str]:
    return isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None


def _source_timestamp(value: object) -> pd.Timestamp:
    if isinstance(value, str):
        try:
            stamp = pd.Timestamp(value)
            if not pd.isna(stamp) and stamp.tzinfo is not None:
                return stamp
        except ValueError:
            pass
    raise OutputProvenanceError('Source evidence requires a timezone-aware timestamp')


def _validate_manifests(
    manifests: object, season: int, generated_at: pd.Timestamp, *, demo: bool = False
) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    if not isinstance(manifests, list) or len(manifests) != 2:
        raise OutputProvenanceError('Two source manifests are required for the season')
    for manifest, source, url, count_key in zip(
        manifests,
        ('synthetic_players', 'synthetic_roster') if demo else ('espn_fantasy_players', 'nflverse_rosters_via_nflreadpy'),
        ('demo:players', 'demo:roster') if demo else (ESPN_PLAYER_URL.format(season=season), _roster_url(season)),
        ('reported_players', 'rows'),
    ):
        if not isinstance(manifest, Mapping) or manifest.get('source') != source or manifest.get('url') != url:
            raise OutputProvenanceError('Source manifest identity is inconsistent')
        if manifest.get('season') != season:
            raise OutputProvenanceError('Source manifest season does not match output season')
        if not _valid_digest(manifest.get('sha256')):
            raise OutputProvenanceError('Source manifest digest is invalid')
        count = manifest.get(count_key)
        if type(count) is not int or count < 1:
            raise OutputProvenanceError('Source manifest row count is invalid')
        if _source_timestamp(manifest.get('fetched_at')) > generated_at:
            raise OutputProvenanceError('Source timestamp is later than output timestamp')
    return manifests[0], manifests[1]


def _required_number(value: Any, field: str) -> float:
    """Require a finite canonical metric; never invent a neutral value."""
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise OutputProvenanceError(f'Analytics field {field} is missing or invalid') from exc
    if not math.isfinite(number):
        raise OutputProvenanceError(f'Analytics field {field} is missing or invalid')
    return number


def _build_analytics(
    decision_table: list[dict[str, Any]],
    runtime_state: Mapping[str, Any],
    replacement: Mapping[str, Any],
    source_manifests: Sequence[Mapping[str, Any]],
    generated_at: str,
    timing: str,
) -> dict[str, Any]:
    """Build the rich visual contract from canonical board values only."""
    if any('is_available' not in row for row in decision_table):
        raise OutputProvenanceError('Decision table is missing is_available')
    available = [
        row
        for row in decision_table
        if timing not in ('no_later_pick', 'draft_complete')
        and row['is_available'] and row.get('is_draftable', True)
    ]
    available.sort(key=lambda row: int(row.get('board_rank', 10**9)))
    primary = available[0] if available else None

    def evidence(row: Mapping[str, Any]) -> dict[str, Any]:
        projected = _required_number(row.get('projected_points'), 'projected_points')
        replacement_level = _required_number(
            row.get('replacement_level'), 'replacement_level'
        )
        vor = _required_number(row.get('vor'), 'vor')
        adp = _required_number(row.get('adp'), 'adp')
        probability = row.get('availability_next_pick')
        primary_projection = (
            _required_number(primary.get('projected_points'), 'projected_points')
            if primary is not None
            else projected
        )
        return {
            'espn_id': int(row['espn_id']),
            'name': str(row.get('name', '')),
            'position': str(row.get('position', '')),
            'board_rank': int(row.get('board_rank', 0)),
            'projected_points': projected,
            'replacement_level': replacement_level,
            'vor': vor,
            'adp': adp,
            'availability_next_pick': (
                None if probability is None else _required_number(probability, 'availability_next_pick')
            ),
            'expected_regret': max(0.0, primary_projection - projected),
            'projection_gap': max(0.0, primary_projection - projected),
            'evidence_semantics': 'projection_gap_and_scarcity_proxy_not_probabilities',
            'position_run_risk': min(
                1.0,
                max(0.0, _required_number(row.get('scarcity'), 'scarcity') / 25.0),
            ),
            'recommendation': row.get('recommendation'),
            'is_draftable': bool(row.get('is_draftable', True)),
            'marginal_usable_points': row.get('marginal_usable_points'),
            'roster_value_version': row.get('roster_value_version'),
            'lane': {
                'draft_now': 'pick_now',
                'can_wait': 'wait',
                'back_to_back': 'back_to_back',
            }.get(row['recommendation'], 'unavailable'),
            'rationale': (
                ('Highest legal marginal roster utility; market rank breaks ties.'
                 if runtime_state.get('your_ids') else 'Highest available contextual board value.')
                if primary is row
                else 'Available alternative ranked by the league-specific board.'
            ),
        }

    recommendation = {
        'primary': evidence(primary) if primary is not None else None,
        'fallbacks': [evidence(row) for row in available[1:5]],
        'can_wait': [
            evidence(row)
            for row in available
            if row.get('recommendation') == 'can_wait'
        ][:5],
    }

    comparative = []
    for row in decision_table[:100]:
        comparative.append(
            {
                'espn_id': int(row['espn_id']),
                'name': str(row.get('name', '')),
                'position': str(row.get('position', '')),
                'model_rank': _required_number(row.get('model_rank'), 'model_rank'),
                'market_rank': _required_number(row.get('market_rank'), 'market_rank'),
                'rank_gap': _required_number(row.get('market_rank'), 'market_rank')
                - _required_number(row.get('model_rank'), 'model_rank'),
                'contextual_score': _required_number(
                    row.get('decision_score'), 'decision_score'
                ),
                'baseline_score': _required_number(row.get('vor'), 'vor'),
                'explanation': (
                    'Model values this player earlier than market.'
                    if _required_number(row.get('model_rank'), 'model_rank')
                    < _required_number(row.get('market_rank'), 'market_rank')
                    else 'Market values this player earlier than model.'
                ),
            }
        )

    cliffs: list[dict[str, Any]] = []
    for position in sorted({str(row.get('position', '')) for row in decision_table}):
        rows = [row for row in available if row.get('position') == position]
        rows.sort(
            key=lambda row: _required_number(row.get('projected_points'), 'projected_points'),
            reverse=True,
        )
        gaps = [
            _required_number(rows[index].get('projected_points'), 'projected_points')
            - _required_number(rows[index + 1].get('projected_points'), 'projected_points')
            for index in range(len(rows) - 1)
        ]
        strongest = max(gaps) if gaps else 0.0
        edge = gaps.index(strongest) + 1 if gaps else None
        projected_series = [
            {
                'board_rank': int(row.get('board_rank', 0)),
                'espn_id': int(row['espn_id']),
                'name': str(row.get('name', '')),
                'projected_points': _required_number(
                    row.get('projected_points'), 'projected_points'
                ),
            }
            for row in rows
        ]
        cliffs.append(
            {
                'position': position,
                'players_available': len(rows),
                'replacement_level': _required_number(
                    (replacement.get('levels') or {}).get(position),
                    f'replacement_level[{position}]',
                ),
                'demand': (replacement.get('demand') or {}).get(position),
                'starter_demand': (replacement.get('starter_demand') or {}).get(position),
                'flex_allocation': (replacement.get('flex_allocation') or {}).get(position, 0),
                'bench_allocation': (replacement.get('bench_allocation') or {}).get(position, 0),
                'strongest_cliff': strongest,
                'cliff_after_rank': edge,
                'projected_series': projected_series,
            }
        )

    timing_frontier = [evidence(row) for row in available[:20]]
    roster_ids = {int(value) for value in runtime_state.get('your_ids', [])}
    queue_ids = {int(value) for value in runtime_state.get('queue_ids', [])}
    by_id = {int(row['espn_id']): row for row in decision_table}
    roster_rows = [
        evidence(by_id[player_id]) for player_id in sorted(roster_ids) if player_id in by_id
    ]
    return {
        'recommendation': recommendation,
        'comparative': comparative,
        'positional_cliffs': cliffs,
        'timing_frontier': timing_frontier,
        'roster': roster_rows,
        'roster_position_counts': {
            position: sum(row['position'] == position for row in roster_rows)
            for position in sorted({row['position'] for row in roster_rows})
        },
        'queue': [evidence(by_id[player_id]) for player_id in sorted(queue_ids) if player_id in by_id],
        'comparative_explanation': (
            None
            if primary is None
            else {
                'primary': primary['name'],
                'alternatives': [
                    {
                        'name': row['name'],
                        'reason': next(
                            item['explanation']
                            for item in comparative
                            if item['espn_id'] == row['espn_id']
                        ),
                    }
                    for row in available[1:5]
                ],
            }
        ),
        'freshness': {
            'generated_at': generated_at,
            'source_manifests': [dict(manifest) for manifest in source_manifests],
            'coverage_status': 'passed',
        },
    }


def build_dashboard_payload(
    board: pd.DataFrame,
    profile: LeagueProfile,
    *,
    source_manifest: Mapping[str, Any],
    roster_manifest: Mapping[str, Any],
    coverage_report: Mapping[str, Any],
    players_sha256: str,
    code_revision: str,
    demo: bool = False,
) -> dict[str, Any]:
    """Build a payload bound to exact source, profile, code, and board inputs."""
    profile_value = profile.to_dict()
    table_columns = [
        'board_rank',
        'espn_id',
        'name',
        'position',
        'team',
        'projected_points',
        'replacement_level',
        'vor',
        'scarcity',
        'adp',
        'model_rank',
        'market_rank',
        'board_priority',
        'decision_score',
        'availability_next_pick',
        'recommendation',
        'roster_status',
        'is_available',
        'is_draftable',
        'marginal_usable_points',
        'starter_slot_gain',
        'bench_insurance_value',
        'replacement_anchor',
        'roster_feasible',
        'roster_value_version',
    ]
    decision_table = _records(board[[c for c in table_columns if c in board]])
    if 'pro_team_id' in board:
        for row, team_id in zip(decision_table, board['pro_team_id']):
            teams = sorted(espn_team_abbreviations(team_id), key=lambda team: (-len(team), team))
            if teams:
                row['team'] = teams[0]
                row['team_aliases'] = teams[1:]
    if not decision_table or any(row.get('espn_id') is None for row in decision_table):
        raise OutputProvenanceError('Decision table requires stable espn_id values')
    runtime_state = dict(
        board.attrs.get(
            'runtime_state',
            {
                'draft_slot': profile.draft_slot,
                'current_pick': board.attrs.get('current_pick'),
                'taken_ids': [],
                'your_ids': [],
                'queue_ids': [],
            },
        )
    )
    for key in ('taken_ids', 'your_ids', 'queue_ids'):
        runtime_state[key] = sorted({int(value) for value in runtime_state.get(key, [])})
    generated_at = datetime.now(timezone.utc).isoformat()
    source_manifests = [dict(source_manifest), dict(roster_manifest)]
    timing = timing_status(profile, runtime_state['current_pick'], board.attrs.get('next_pick'))
    analytics = _build_analytics(
        decision_table,
        runtime_state,
        board.attrs['replacement'],
        source_manifests,
        generated_at,
        timing,
    )
    payload = {
        'schema_version': SCHEMA_VERSION,
        'season': profile.season,
        'generated_at': generated_at,
        'league_profile': profile_value,
        'current_pick': runtime_state.get('current_pick'),
        'next_pick': board.attrs.get('next_pick'),
        'timing_status': timing,
        'runtime_state': runtime_state,
        'replacement': board.attrs['replacement'],
        'coverage_report': dict(coverage_report),
        'decision_table': decision_table,
        'provenance': {
            'code_revision': code_revision,
            'profile_sha256': _sha256_json(profile_value),
            'state_sha256': _sha256_json(runtime_state),
            'board_sha256': _sha256_json(decision_table),
            'source_manifests': source_manifests,
            'players_sha256': players_sha256,
            'inputs_sha256': _input_evidence(source_manifests, coverage_report, players_sha256),
            'analytics_sha256': _sha256_json(analytics),
        },
        'analytics': analytics,
    }
    validate_output_provenance(payload, demo=demo)
    return payload


def validate_output_provenance(payload: Mapping[str, Any], *, demo: bool = False) -> None:
    """Fail closed when output and input provenance are inconsistent."""
    if payload.get('schema_version') != SCHEMA_VERSION:
        raise OutputProvenanceError('Unsupported dashboard schema version')
    season = payload.get('season')
    if type(season) is not int:
        raise OutputProvenanceError('Output season is invalid')
    profile = payload.get('league_profile') or {}
    if profile.get('season') != season:
        raise OutputProvenanceError(
            'League profile season does not match output season'
        )
    coverage = payload.get('coverage_report')
    if not isinstance(coverage, Mapping) or coverage.get('status') != 'passed':
        raise OutputProvenanceError('Coverage validation did not pass')
    provenance = payload.get('provenance') or {}
    if not provenance.get('code_revision'):
        raise OutputProvenanceError('Code revision is missing')
    manifests = _validate_manifests(
        provenance.get('source_manifests'), season, _source_timestamp(payload.get('generated_at')), demo=demo
    )
    players_sha256 = provenance.get('players_sha256')
    if not _valid_digest(players_sha256) or provenance.get('inputs_sha256') != _input_evidence(
        manifests, coverage, players_sha256
    ):
        raise OutputProvenanceError('Source evidence digest is inconsistent')
    if provenance.get('profile_sha256') != _sha256_json(profile):
        raise OutputProvenanceError('League profile digest is inconsistent')
    table = payload.get('decision_table')
    if not isinstance(table, list) or not table:
        raise OutputProvenanceError('Decision table is empty')
    if provenance.get('board_sha256') != _sha256_json(table):
        raise OutputProvenanceError('Decision table digest is inconsistent')
    analytics = payload.get('analytics')
    if not isinstance(analytics, Mapping):
        raise OutputProvenanceError('Analytics payload is missing')
    if provenance.get('analytics_sha256') != _sha256_json(analytics):
        raise OutputProvenanceError('Analytics digest is inconsistent')
    if (analytics.get('freshness') or {}).get('source_manifests') != list(manifests):
        raise OutputProvenanceError('Analytics source manifests disagree with provenance')
    runtime_state = payload.get('runtime_state')
    if not isinstance(runtime_state, Mapping):
        raise OutputProvenanceError('Runtime state is missing')
    if provenance.get('state_sha256') != _sha256_json(runtime_state):
        raise OutputProvenanceError('Runtime state digest is inconsistent')
    current_pick = runtime_state.get('current_pick')
    if (
        isinstance(current_pick, bool)
        or not isinstance(current_pick, int)
        or current_pick < 1
    ):
        raise OutputProvenanceError('Runtime state current_pick is invalid')
    if payload.get('current_pick') != current_pick:
        raise OutputProvenanceError('Top-level current_pick disagrees with runtime state')
    taken_ids = runtime_state.get('taken_ids', [])
    your_ids = runtime_state.get('your_ids', [])
    queue_ids = runtime_state.get('queue_ids', [])
    if not all(isinstance(values, list) for values in (taken_ids, your_ids, queue_ids)):
        raise OutputProvenanceError('Runtime state player lists are invalid')
    if any(
        isinstance(value, bool) or not isinstance(value, int) or value == 0
        for values in (taken_ids, your_ids, queue_ids)
        for value in values
    ):
        raise OutputProvenanceError('Runtime state player lists are invalid')
    if set(taken_ids).intersection(your_ids):
        raise OutputProvenanceError('Runtime state overlaps taken and yours')
    actions = runtime_state.get('actions', [])
    if not isinstance(actions, list):
        raise OutputProvenanceError('Runtime state action history is invalid')
    if not all(isinstance(action, Mapping) for action in actions):
        raise OutputProvenanceError('Runtime state action is invalid')
    try:
        league = LeagueProfile.from_mapping(profile)
        if current_pick > league.total_draft_picks() + 1:
            raise ValueError('Pick exceeds the configured draft')
        state = DraftState(
            draft_slot=runtime_state.get('draft_slot'),
            current_pick=current_pick,
            actions=tuple(
                DraftAction(action['pick'], action['player_id'], action['disposition'])
                for action in actions
            ),
            queue_ids=tuple(queue_ids),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise OutputProvenanceError(f'Runtime state history is invalid. {exc}') from exc
    if state.draft_slot != league.draft_slot:
        raise OutputProvenanceError('Runtime draft slot disagrees with the league profile')
    if 'timing_status' in payload and payload['timing_status'] != timing_status(
        league, current_pick, payload.get('next_pick')
    ):
        raise OutputProvenanceError('Draft timing disagrees with the recorded state')
    if sorted(state.taken_ids) != sorted(taken_ids) or sorted(state.your_ids) != sorted(your_ids):
        raise OutputProvenanceError('Runtime state actions disagree with derived IDs')
    names: dict[str, set[str]] = defaultdict(set)
    projection_counts: Counter[str] = Counter()
    for row in table:
        if not isinstance(row, Mapping):
            raise OutputProvenanceError('Decision table row is invalid')
        player_id = row.get('espn_id')
        status = row.get('roster_status', 'available')
        expected_status = (
            'taken'
            if player_id in set(taken_ids)
            else 'mine'
            if player_id in set(your_ids)
            else 'available'
        )
        if status != expected_status:
            raise OutputProvenanceError('Decision table status disagrees with runtime state')
        position, name = row.get('position'), row.get('name')
        if not isinstance(position, str) or not isinstance(name, str):
            raise OutputProvenanceError('Decision table position or player name is invalid')
        names[position].add(name)
        _required_number(row.get('projected_points'), 'projected_points')
        projection_counts[position] += 1
    if any(row.get('espn_id') is None for row in table if isinstance(row, Mapping)):
        raise OutputProvenanceError('Decision table contains a missing espn_id')
    expected_coverage = {
        'season': season,
        'rows': len(table),
        'position_counts': {position: len(players) for position, players in names.items()},
        'projection_counts': dict(projection_counts),
        'market_top_n': min(CoverageRequirements.production().market_top_n, len(table)),
        'market_coverage': 1.0,
    }
    actual_coverage = {key: coverage.get(key) for key in expected_coverage}
    if (
        _sha256_json(actual_coverage) != _sha256_json(expected_coverage)
        or manifests[0]['reported_players'] < len(table)
    ):
        raise OutputProvenanceError('Coverage counts disagree with the decision table')


def render_dashboard_html(payload: Mapping[str, Any]) -> str:
    """Render a self-contained, read-only board for the validated payload."""
    validate_output_provenance(payload)
    title = html.escape(str(payload['league_profile']['league_name']))
    timing = timing_status(
        LeagueProfile.from_mapping(payload['league_profile']), payload['current_pick'], payload['next_pick']
    )
    timing_label = {
        'back_to_back': 'Back-to-back picks',
        'slot_required': 'Draft slot required',
        'last_turn': 'Your last turn',
        'no_later_pick': 'No later pick',
        'draft_complete': 'Draft complete',
        'active': 'Unavailable',
    }[timing]
    rows = []
    for player in payload['decision_table'][:100]:
        availability = player.get('availability_next_pick')
        availability_text = (
            timing_label
            if availability is None
            else f'{float(availability):.0%}'
        )
        action = player['recommendation']
        if timing == 'back_to_back':
            availability_text = '—'
            if action == timing:
                action = timing_label
        rows.append(
            '<tr>'
            f'<td>{int(player["board_rank"])}</td>'
            f'<td>{html.escape(str(player["name"]))}</td>'
            f'<td>{html.escape(str(player["position"]))}</td>'
            f'<td>{float(player["projected_points"]):.1f}</td>'
            f'<td>{float(player["vor"]):.1f}</td>'
            f'<td>{float(player["adp"]):.1f}</td>'
            f'<td>{availability_text}</td>'
            f'<td>{html.escape(str(action))}</td>'
            '</tr>'
        )
    primary = (payload['analytics'].get('recommendation') or {}).get('primary')
    primary_text = (
        'No available player'
        if primary is None
        else (
            f"{html.escape(str(primary['name']))} ({html.escape(str(primary['position']))}) · "
            f"VOR {float(primary['vor']):.1f} · "
            f"{html.escape(str(primary.get('rationale', '')))}"
        )
    )
    if primary is not None and timing == 'back_to_back':
        primary_text += f' · {timing_label}'
    cliff_rows = ''.join(
        '<li>'
        f"{html.escape(str(cliff['position']))}: "
        f"{float(cliff['strongest_cliff']):.1f} point drop after "
        f"{html.escape(str(cliff.get('cliff_after_rank', '—')))}"
        '</li>'
        for cliff in payload['analytics'].get('positional_cliffs', [])
    )
    embedded = (
        _canonical_json(payload)
        .replace('&', '\\u0026')
        .replace('<', '\\u003c')
        .replace('>', '\\u003e')
    )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>{title} {payload['season']} Draft Board</title>
<style>body{{font-family:system-ui;margin:2rem;background:#07111f;color:#f8fafc}}table{{border-collapse:collapse;width:100%}}th,td{{padding:.55rem;border-bottom:1px solid #334155;text-align:left}}th{{position:sticky;top:0;background:#0f172a}}.meta{{color:#94a3b8}}</style></head>
<body><h1>{title} — {payload['season']} Draft Board</h1>
<p class="meta">Generated {html.escape(str(payload['generated_at']))}; next pick {payload['next_pick'] if payload['next_pick'] is not None else timing_label}; validated current inputs only.</p>
<section id="recommendation-panel"><h2>Recommendation and evidence</h2><p>{primary_text}</p></section>
<section id="positional-cliffs"><h2>Positional cliffs</h2><ul>{cliff_rows}</ul></section>
<table id="draft-board"><thead><tr><th>Rank</th><th>Player</th><th>Pos</th><th>Proj</th><th>VOR</th><th>ADP</th><th>Next-pick availability</th><th>Action</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table>
<script id="draft-2026-payload" type="application/json">{embedded}</script></body></html>"""


def _git_revision(
    project_root: Path, *, require_clean: bool = False,
    browser_assets: Mapping[str, bytes] | None = None,
) -> str:
    # The caller's data root may belong to another checkout or no repository.
    files = {path.relative_to(PACKAGE).as_posix(): path.read_bytes()
             for path in sorted(PACKAGE.rglob('*.py'))}
    # The live server renders the same bytes even if the installation changes mid-draft.
    for name in ASSETS:
        relative = f'draft_2026/browser/{name}'
        files[relative] = (PACKAGE / relative).read_bytes() if browser_assets is None else browser_assets[name]
    if PACKAGE.parent.name == 'src' and (PROJECT_ROOT / '.git').exists():
        env = _git_environment()

        def git(*args: str) -> str:
            return subprocess.check_output(['git', *args], cwd=PROJECT_ROOT, env=env, text=True).strip()

        revision = git('rev-parse', 'HEAD')
        tracked = {}
        for line in git('ls-tree', '-r', revision, '--', 'src/ffbayes').splitlines():
            metadata, name = line.split('\t', 1)
            if name.endswith('.py') or name.startswith('src/ffbayes/draft_2026/browser/'):
                tracked[name.removeprefix('src/ffbayes/')] = metadata.split()[2]
        if tracked == {name: hashlib.new('sha1' if len(revision) == 40 else 'sha256',
                        f'blob {len(data)}\0'.encode() + data).hexdigest()
                       for name, data in files.items()}:
            return revision
        if require_clean:
            raise OutputProvenanceError('Commit or restore scoring source changes before starting the dashboard')
    return 'sha256:' + _sha256_json({name: hashlib.sha256(data).hexdigest() for name, data in files.items()})


def _roster_csv(roster: pd.DataFrame) -> str:
    return roster.sort_values(
        [column for column in ['full_name', 'team', 'position'] if column in roster]
    ).to_csv(index=False)


def _roster_url(season: int) -> str:
    return (
        'https://github.com/nflverse/nflverse-data/releases/download/'
        f'rosters/roster_{season}.parquet'
    )


def _roster_manifest(roster: pd.DataFrame, season: int) -> dict[str, Any]:
    return {
        'source': 'nflverse_rosters_via_nflreadpy',
        'url': _roster_url(season),
        'season': season,
        'fetched_at': datetime.now(timezone.utc).isoformat(),
        'cache_mode': 'off',
        'rows': int(len(roster)),
        'sha256': hashlib.sha256(_roster_csv(roster).encode('utf-8')).hexdigest(),
    }


def _load_fresh_roster(season: int) -> pd.DataFrame:
    previous_cache_mode = get_config().cache_mode
    update_config(cache_mode=CacheMode.OFF)
    try:
        return nfl.load_rosters([season]).to_pandas()
    finally:
        update_config(cache_mode=previous_cache_mode)


def load_fresh_inputs(season: int) -> FreshInputs:
    """Fetch and validate the public inputs once, without a cache fallback."""
    payload, source_manifest = fetch_espn_player_payload(season)
    espn = parse_espn_player_payload(payload, season)
    roster = _load_fresh_roster(season)
    roster_manifest = _roster_manifest(roster, season)
    players = reconcile_current_players(espn, roster, season)
    coverage = validate_source_coverage(
        players, season, CoverageRequirements.production(),
        player_fetched_at=_source_timestamp(source_manifest['fetched_at']),
        as_of=_source_timestamp(roster_manifest['fetched_at']),
    )
    return FreshInputs(
        payload=payload,
        source_manifest=source_manifest,
        roster=roster,
        roster_manifest=roster_manifest,
        players=players,
        coverage=coverage,
    )


def _read_input_snapshot(value: Any, season: int) -> FreshInputs:
    if not isinstance(value, Mapping) or value.get('schema_version') != 'draft_2026_inputs_v1':
        raise OutputProvenanceError('Unsupported input snapshot schema')
    source, roster_manifest = _validate_manifests(
        value.get('source_manifests'), season, pd.Timestamp.now(tz='UTC')
    )
    payload = value.get('espn_payload')
    roster_csv = value.get('roster_csv')
    if not isinstance(payload, dict) or not isinstance(roster_csv, str):
        raise OutputProvenanceError('Input snapshot source content is missing')
    if hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest() != source['sha256']:
        raise OutputProvenanceError('ESPN source content digest is inconsistent')
    if hashlib.sha256(roster_csv.encode()).hexdigest() != roster_manifest['sha256']:
        raise OutputProvenanceError('Roster source content digest is inconsistent')
    if not isinstance(payload.get('players'), list) or len(payload['players']) != source['reported_players']:
        raise OutputProvenanceError('ESPN source row count is inconsistent')
    roster = pd.read_csv(io.StringIO(roster_csv), dtype=str, keep_default_na=False)
    if len(roster) != roster_manifest['rows']:
        raise OutputProvenanceError('Roster source row count is inconsistent')
    if not {'season', 'status', 'full_name'}.issubset(roster.columns):
        raise OutputProvenanceError('Roster source columns are incomplete')
    players = reconcile_current_players(parse_espn_player_payload(payload, season), roster, season)
    coverage = validate_source_coverage(
        players, season, CoverageRequirements.production(),
        player_fetched_at=_source_timestamp(source['fetched_at']),
        as_of=_source_timestamp(roster_manifest['fetched_at']),
    )
    if (
        player_input_digest(players) != value.get('players_sha256')
        or _sha256_json(coverage) != _sha256_json(value.get('coverage_report'))
    ):
        raise OutputProvenanceError('Reconstructed player data or coverage disagrees with input snapshot')
    return FreshInputs(payload, dict(source), roster, dict(roster_manifest), players, coverage)


def load_input_snapshot(path: Path, season: int) -> FreshInputs:
    """Verify a supplied local snapshot and reconstruct scoring inputs offline."""
    raw = path.read_bytes()
    return replace(_read_input_snapshot(json.loads(raw.decode('utf-8')), season),
                   snapshot_sha256=hashlib.sha256(raw).hexdigest())


def save_input_snapshot(path: Path, inputs: FreshInputs, season: int) -> FreshInputs:
    """Write an explicitly requested local snapshot without overwriting prior evidence."""
    value = {
        'schema_version': 'draft_2026_inputs_v1',
        'source_manifests': [inputs.source_manifest, inputs.roster_manifest],
        'espn_payload': inputs.payload,
        'roster_csv': _roster_csv(inputs.roster),
        'players_sha256': player_input_digest(inputs.players),
        'coverage_report': inputs.coverage,
    }
    _read_input_snapshot(value, season)
    text = _canonical_json(value) + '\n'
    publish(path, text)
    return replace(inputs, snapshot_sha256=hashlib.sha256(text.encode()).hexdigest())


def run_profile(
    profile: LeagueProfile,
    output_dir: Path,
    *,
    project_root: Path,
    fresh_inputs: FreshInputs | None = None,
) -> dict[str, Path]:
    """Fetch fresh inputs and build one isolated league board."""
    inputs = fresh_inputs or load_fresh_inputs(profile.season)
    if inputs.source_manifest.get('season') != profile.season:
        raise OutputProvenanceError('Fresh input season does not match league profile')
    board = build_draft_board(inputs.players, profile)
    dashboard_payload = build_dashboard_payload(
        board,
        profile,
        source_manifest=inputs.source_manifest,
        roster_manifest=inputs.roster_manifest,
        coverage_report=inputs.coverage,
        players_sha256=player_input_digest(inputs.players),
        code_revision=_git_revision(project_root),
    )

    output_dir.mkdir(parents=True, exist_ok=False)
    inputs_dir = output_dir / 'inputs'
    inputs_dir.mkdir()
    outputs_dir = output_dir / 'outputs'
    outputs_dir.mkdir()
    (inputs_dir / 'espn_players.json').write_text(
        json.dumps(inputs.payload, sort_keys=True), encoding='utf-8'
    )
    (inputs_dir / 'source_manifests.json').write_text(
        json.dumps([inputs.source_manifest, inputs.roster_manifest], indent=2),
        encoding='utf-8',
    )
    (inputs_dir / 'nfl_roster.csv').write_text(_roster_csv(inputs.roster), encoding='utf-8')
    board.to_csv(outputs_dir / 'draft_board.csv', index=False)
    (outputs_dir / 'dashboard_payload.json').write_text(
        json.dumps(dashboard_payload, indent=2, default=_json_value), encoding='utf-8'
    )
    (outputs_dir / 'draft_board.html').write_text(
        render_dashboard_html(dashboard_payload), encoding='utf-8'
    )
    return {
        'run_dir': output_dir,
        'board': outputs_dir / 'draft_board.csv',
        'payload': outputs_dir / 'dashboard_payload.json',
        'dashboard': outputs_dir / 'draft_board.html',
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description='Build fail-closed, league-specific draft boards.'
    )
    parser.add_argument('--project-root', type=Path)
    parser.add_argument('--profile', action='append', type=Path)

    parser.add_argument(
        '--output-root', type=Path
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        project_root = project_directory(args.project_root, PROJECT_ROOT)
    except (OSError, ValueError) as exc:
        print(json.dumps({'status': 'blocked', 'error': str(exc)}))
        return 2
    profile_paths = tuple(args.profile or default_profile_paths(project_root))
    profiles: list[LeagueProfile] = []
    failures: list[dict[str, Any]] = []
    for path in profile_paths:
        try:
            raw = json.loads(path.read_text(encoding='utf-8'))
            profiles.append(LeagueProfile.from_mapping(raw))
        except (OSError, json.JSONDecodeError, LeagueProfileError) as exc:
            failures.append(
                {
                    'profile': str(path),
                    'failure_mode': str(exc),
                    'failure_class': 'incomplete_local_configuration',
                    'configuration_source': 'explicit local league profile',
                    'external_dependency': False,
                    'pipeline_dependencies': [
                        'league scoring',
                        'replacement levels',
                        'scarcity',
                        'pick recommendations',
                    ],
                    'resolution': 'supply the missing settings explicitly in the profile',
                    'status': 'blocked',
                }
            )
    if failures:
        print(json.dumps({'status': 'blocked', 'profiles': failures}, indent=2))
        return 2

    seasons = {profile.season for profile in profiles}
    if len(seasons) != 1:
        print(
            json.dumps(
                {
                    'status': 'blocked',
                    'failure_mode': 'League profiles do not share one source season',
                },
                indent=2,
            )
        )
        return 2

    try:
        season = seasons.pop()
        if season not in SUPPORTED_SEASONS:
            print(json.dumps({'status': 'blocked', 'error': f'Unsupported season {season}'}))
            return 2
        fresh_inputs = load_fresh_inputs(season)
        for profile in profiles:
            build_draft_board(fresh_inputs.players, profile)
    except requests.RequestException as exc:
        status = exc.response.status_code if exc.response is not None else None
        print(
            json.dumps(
                {
                    'status': 'blocked',
                    'source': 'ESPN public current-season fantasy player feed',
                    'failure_mode': f'{type(exc).__name__}: {exc}',
                    'http_status': status,
                    'transience': (
                        'possibly transient'
                        if status is None or status >= 500
                        else 'structural until source access or URL is repaired'
                    ),
                    'pipeline_dependencies': [
                        'player universe',
                        'projections',
                        'ADP',
                        'replacement levels',
                        'recommendations',
                    ],
                    'alternate_source': 'none used; silent fallback is prohibited',
                },
                indent=2,
            )
        )
        return 3
    except (ConnectionError, OSError) as exc:
        print(
            json.dumps(
                {
                    'status': 'blocked',
                    'source': 'nflverse current-season roster release',
                    'failure_mode': f'{type(exc).__name__}: {exc}',
                    'transience': 'possibly transient network or upstream release failure',
                    'pipeline_dependencies': [
                        'current-player eligibility',
                        'inactive-player exclusion',
                        'recommendations',
                    ],
                    'alternate_source': 'none used; silent fallback is prohibited',
                },
                indent=2,
            )
        )
        return 3
    except (SemanticInputError, OutputProvenanceError) as exc:
        print(
            json.dumps(
                {
                    'status': 'blocked',
                    'source': f'{season} public player, projection, ADP, or roster inputs',
                    'failure_mode': str(exc),
                    'transience': (
                        'unknown; source content or league model is semantically inadequate'
                    ),
                    'pipeline_dependencies': [
                        'replacement levels',
                        'recommendations',
                        'dashboard payload',
                    ],
                    'alternate_source': 'none used; silent fallback is prohibited',
                },
                indent=2,
            )
        )
        return 4

    timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    output_root = args.output_root or project_root / 'runtime' / 'runs' / f'draft_{season}'
    run_root = output_root / f'{timestamp}-{uuid4().hex}'
    private_directory(run_root)
    for profile in profiles:
        run_profile(
            profile,
            run_root / _sha256_json(profile.profile_id),
            project_root=project_root,
            fresh_inputs=fresh_inputs,
        )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
