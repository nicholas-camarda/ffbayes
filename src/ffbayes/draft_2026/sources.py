"""Current-season player, projection, and market source contracts."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from numbers import Integral, Real
from pathlib import Path
from typing import Any, Mapping, TypeGuard

import numpy as np
import pandas as pd
import requests

ESPN_POSITION_IDS = {1: 'QB', 2: 'RB', 3: 'WR', 4: 'TE', 5: 'K', 16: 'DST'}
ESPN_TEAM_ABBRS = {
    1: {'ATL'},
    2: {'BUF'},
    3: {'CHI'},
    4: {'CIN'},
    5: {'CLE'},
    6: {'DAL'},
    7: {'DEN'},
    8: {'DET'},
    9: {'GB'},
    10: {'TEN'},
    11: {'IND'},
    12: {'KC'},
    13: {'LV'},
    14: {'LA', 'LAR'},
    15: {'MIA'},
    16: {'MIN'},
    17: {'NE'},
    18: {'NO'},
    19: {'NYG'},
    20: {'NYJ'},
    21: {'PHI'},
    22: {'ARI', 'AZ'},
    23: {'PIT'},
    24: {'LAC'},
    25: {'SF'},
    26: {'SEA'},
    27: {'TB'},
    28: {'WAS'},
    29: {'CAR'},
    30: {'JAX'},
    33: {'BAL'},
    34: {'HOU'},
}
CURRENT_ROSTER_STATUSES = frozenset({'ACT', 'RES', 'E14'})
ESPN_PLAYER_URL = (
    'https://lm-api-reads.fantasy.espn.com/apis/v3/games/ffl/seasons/'
    '{season}/segments/0/leaguedefaults/1?view=kona_player_info'
)


class SemanticInputError(RuntimeError):
    """Raised when an input can be read but is unsafe for draft decisions."""


@dataclass(frozen=True)
class CoverageRequirements:
    """Minimum source coverage required before valuation is allowed."""

    minimum_players: Mapping[str, int]
    minimum_projections: Mapping[str, int]
    market_top_n: int
    minimum_market_fraction: float
    max_market_age_days: int

    @classmethod
    def production(cls) -> 'CoverageRequirements':
        return cls(
            minimum_players={
                'QB': 48,
                'RB': 90,
                'WR': 150,
                'TE': 70,
                'K': 28,
                'DST': 28,
            },
            minimum_projections={
                'QB': 48,
                'RB': 90,
                'WR': 150,
                'TE': 70,
                'K': 28,
                'DST': 28,
            },
            market_top_n=200,
            minimum_market_fraction=0.95,
            max_market_age_days=7,
        )


def _normalize_name(value: object) -> str:
    name = ' '.join(str(value or '').strip().lower().split())
    for suffix in (' jr.', ' sr.', ' iii', ' ii', ' iv', ' v'):
        if name.endswith(suffix):
            return name[: -len(suffix)].strip()
    return name


def espn_team_abbreviations(value: object) -> set[str]:
    team_id = pd.to_numeric(value, errors='coerce')
    if pd.isna(team_id):
        return set()
    return ESPN_TEAM_ABBRS.get(int(team_id), set())


def _roster_match_agrees(
    player: pd.Series, candidate: pd.Series, *, require_team: bool
) -> bool:
    candidate_position = str(candidate.get('position') or '').strip().upper()
    if candidate_position and candidate_position != str(player['position']).upper():
        return False
    raw_team = candidate.get('team')
    if pd.isna(raw_team) or not str(raw_team).strip():
        raw_team = candidate.get('team_abbr')
    candidate_team = str(raw_team or '').strip().upper()
    player_teams = espn_team_abbreviations(player.get('pro_team_id'))
    if require_team and (not candidate_team or not player_teams):
        return False
    if candidate_team and player_teams and candidate_team not in player_teams:
        return False
    return not require_team or candidate_team in player_teams


def _espn_id(value: Any) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise SemanticInputError('espn_id must be a nonzero integer')
    if isinstance(value, Integral) or (
        isinstance(value, str) and re.fullmatch(r'[+-]?[0-9]+', value.strip())
    ):
        result = int(value)
    elif (
        isinstance(value, Real) and math.isfinite(value) and value == math.floor(value)
    ):
        result = int(math.floor(value))
    else:
        raise SemanticInputError('espn_id must be a nonzero integer')
    if not -(2**63) <= result < 2**63 or result == 0:
        raise SemanticInputError('espn_id must be a nonzero signed 64-bit integer')
    return result


def _number(value: Any) -> float:
    if isinstance(value, (bool, np.bool_)):
        return math.nan
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError):
        return math.nan


def projection_stats(stats: object, context: str) -> dict[str, float]:
    """Validate a sparse stat record while preserving explicitly reported zeros."""
    if not isinstance(stats, Mapping) or not stats:
        raise SemanticInputError(f'{context} stats are missing or empty')
    normalized: dict[str, float] = {}
    for raw_key, raw_value in stats.items():
        key = str(raw_key)
        if (
            isinstance(raw_key, (bool, np.bool_))
            or not isinstance(raw_key, (str, Integral))
            or not re.fullmatch(r'0|[1-9][0-9]*|[A-Za-z][A-Za-z0-9_]*', key)
        ):
            raise SemanticInputError(f'{context} contains an invalid stat ID {raw_key!r}')
        if key in normalized:
            raise SemanticInputError(f'{context} contains duplicate stat ID {key!r}')
        value = _number(raw_value)
        if not math.isfinite(value):
            raise SemanticInputError(f'{context} stats contain an invalid value for {key!r}')
        normalized[key] = value
    return normalized


def _positive_period(value: object) -> TypeGuard[Integral]:
    return (
        isinstance(value, Integral)
        and not isinstance(value, (bool, np.bool_))
        and int(value) > 0
    )


def _verified_weekly_stats(
    weeks: object, periods: object, expected: tuple[int, ...], player_id: object
) -> list[dict[str, float]]:
    context = f'Weekly projection for espn_id {player_id}'
    if (
        not expected
        or not isinstance(weeks, list)
        or not isinstance(periods, (list, tuple))
        or len(weeks) != len(periods)
    ):
        raise SemanticInputError(f'{context} coverage requires expected and actual periods')
    seen: set[int] = set()
    projected: dict[int, dict[str, float]] = {}
    for period, week in zip(periods, weeks):
        if not _positive_period(period):
            raise SemanticInputError(f'{context} has an invalid scoring period {period!r}')
        period = int(period)
        if period in seen:
            raise SemanticInputError(f'{context} has duplicate scoring period {period}')
        seen.add(period)
        if week is None or (isinstance(week, Mapping) and not week):
            continue
        projected[period] = projection_stats(week, f'{context} period {period}')
    if projected.keys() != set(expected):
        raise SemanticInputError(
            f'{context} coverage must match expected scoring periods {list(expected)} '
            f'(received {sorted(projected)})'
        )
    return [projected[period] for period in sorted(projected)]


def verified_weekly_projections(
    frame: pd.DataFrame, expected: Mapping[str, tuple[int, ...]]
) -> pd.Series:
    required = {'espn_id', 'weekly_projection_stats', 'weekly_projection_periods'}
    if not required.issubset(frame.columns):
        missing = sorted(required.difference(frame.columns))
        raise SemanticInputError(
            f'Weekly projection coverage requires columns: {missing}'
        )
    ids = validated_player_ids(frame)
    return frame.assign(espn_id=ids).apply(
        lambda row: _verified_weekly_stats(
            row['weekly_projection_stats'],
            row['weekly_projection_periods'],
            expected.get(str(row['espn_id']), ()),
            row['espn_id'],
        ),
        axis=1,
    )


def _season_projection(
    projections: list[Mapping[str, Any]], context: str
) -> Mapping[str, Any] | None:
    matches = [
        stat
        for stat in projections
        if stat.get('statSplitTypeId') == 0 and stat.get('scoringPeriodId') == 0
    ]
    if len(matches) > 1:
        raise SemanticInputError(f'{context} has duplicate season projection records')
    return matches[0] if matches else None


def _weekly_projections(
    projections: list[Mapping[str, Any]],
) -> tuple[list[Any], list[Any]]:
    """Retain raw weekly records for bonus scoring after roster reconciliation."""
    weeks: list[tuple[Any, Any]] = []
    for stat in projections:
        if stat.get('statSplitTypeId') != 1:
            continue
        period = stat.get('scoringPeriodId')
        if type(period) is int and period == 0:
            continue
        weeks.append((period, stat.get('stats')))
    if all(_positive_period(period) for period, _ in weeks):
        weeks.sort(key=lambda week: week[0])
    return [period for period, _ in weeks], [stats for _, stats in weeks]


def parse_espn_player_payload(payload: Mapping[str, Any], season: int) -> pd.DataFrame:
    """Parse only current, rostered, projected players from ESPN's season feed."""
    players = payload.get('players')
    if not isinstance(players, list):
        raise SemanticInputError('ESPN player response has no players list')

    rows: list[dict[str, Any]] = []
    for entry in players:
        player = entry.get('player', entry) if isinstance(entry, Mapping) else {}
        if not isinstance(player, Mapping) or player.get('active') is not True:
            continue
        raw_position = player.get('defaultPositionId')
        position = (
            ESPN_POSITION_IDS.get(raw_position) if type(raw_position) is int else None
        )
        raw_team = player.get('proTeamId')
        if (
            position is None
            or raw_team is None
            or (raw_team == 0 and type(raw_team) is int)
        ):
            continue

        raw_stats = player.get('stats', [])
        if not isinstance(raw_stats, list) or not all(
            isinstance(stat, Mapping) for stat in raw_stats
        ):
            raise SemanticInputError(
                'ESPN projection records must be a list of objects'
            )
        projections = [
            stat
            for stat in raw_stats
            if stat.get('seasonId') == season and stat.get('statSourceId') == 1
        ]
        context = f'ESPN espn_id {player.get("id")!r}'
        projection = _season_projection(projections, context)
        if projection is None:
            continue

        player_id = _espn_id(player.get('id'))
        name = player.get('fullName')
        if not isinstance(name, str) or not name.strip():
            raise SemanticInputError(f'{context} has an invalid player name')
        if not _positive_period(raw_team):
            raise SemanticInputError(f'{context} has an invalid pro_team_id')
        points = _number(projection.get('appliedTotal'))
        if not math.isfinite(points):
            raise SemanticInputError(f'{context} has invalid season projection points')
        season_stats = projection_stats(
            projection.get('stats'), f'{context} season projection'
        )
        periods, weekly_stats = _weekly_projections(projections)
        ownership = player.get('ownership') or {}
        if not isinstance(ownership, Mapping):
            raise SemanticInputError(f'{context} has an invalid ADP ownership record')
        market_date = _number(ownership.get('date'))
        rows.append(
            {
                'espn_id': player_id,
                'name': name.strip(),
                'normalized_name': _normalize_name(name),
                'position': position,
                'pro_team_id': raw_team,
                'projection_season': season,
                'projected_points_standard': points,
                'projection_stats': season_stats,
                'weekly_projection_stats': weekly_stats,
                'weekly_projection_periods': periods,
                'adp': _number(ownership.get('averageDraftPosition')),
                'adp_updated_at': (
                    pd.to_datetime(
                        int(market_date), unit='ms', utc=True, errors='coerce'
                    )
                    if math.isfinite(market_date) and market_date.is_integer()
                    else pd.NaT
                ),
                'market_rank_standard': pd.to_numeric(
                    (player.get('draftRanksByRankType') or {})
                    .get('STANDARD', {})
                    .get('rank'),
                    errors='coerce',
                ),
                'market_rank_ppr': pd.to_numeric(
                    (player.get('draftRanksByRankType') or {})
                    .get('PPR', {})
                    .get('rank'),
                    errors='coerce',
                ),
                'eligibility_status': 'espn_current',
            }
        )

    if not rows:
        raise SemanticInputError('ESPN returned no current projected players')
    return pd.DataFrame(rows).sort_values(['position', 'name']).reset_index(drop=True)


def reconcile_current_players(
    espn_players: pd.DataFrame, nfl_roster: pd.DataFrame, season: int
) -> pd.DataFrame:
    """Require a current NFL roster match for players; retain current team defenses."""
    required = {'espn_id', 'name', 'position', 'projection_season'}
    missing = required.difference(espn_players.columns)
    if missing:
        raise SemanticInputError(
            f'ESPN player frame is missing columns: {sorted(missing)}'
        )

    roster = nfl_roster.copy()
    roster['season'] = pd.to_numeric(roster.get('season'), errors='coerce')
    roster['status'] = roster.get('status', '').astype(str).str.upper()
    roster = roster[
        roster['season'].eq(season) & roster['status'].isin(CURRENT_ROSTER_STATUSES)
    ].copy()
    roster['normalized_name'] = roster.get('full_name', '').map(_normalize_name)
    roster['normalized_espn_id'] = pd.to_numeric(roster.get('espn_id'), errors='coerce')

    frame = espn_players.copy()
    normalized = frame.get('normalized_name', frame['name'].map(_normalize_name))
    current_rows: list[bool] = []
    for index, player in frame.iterrows():
        if str(player['position']).upper() == 'DST':
            current_rows.append(True)
            continue

        player_id = pd.to_numeric(player['espn_id'], errors='coerce')
        id_candidates = roster.loc[
            roster['normalized_espn_id'].eq(player_id) if not pd.isna(player_id)
            else pd.Series(False, index=roster.index)
        ]
        if len(id_candidates) == 1:
            current_rows.append(True)
            continue
        if len(id_candidates) > 1:
            current_rows.append(False)
            continue

        name_candidates = roster.loc[roster['normalized_name'].eq(normalized.loc[index])]
        if len(name_candidates) != 1:
            current_rows.append(False)
            continue
        candidate = name_candidates.iloc[0]
        candidate_id = candidate.get('normalized_espn_id')
        if not pd.isna(candidate_id) and not pd.isna(player_id) and candidate_id != player_id:
            current_rows.append(False)
            continue
        current_rows.append(_roster_match_agrees(player, candidate, require_team=True))

    current = frame.index.to_series().map(dict(zip(frame.index, current_rows))).fillna(False)
    frame = frame[current].copy()
    frame['eligibility_status'] = 'current'
    if frame.empty:
        raise SemanticInputError('No ESPN players matched the current NFL roster')
    return frame.reset_index(drop=True)


def adp_summary(frame: pd.DataFrame) -> str:
    """Count valid values against the full eligible pool, including incomplete rows."""
    total = len(frame)
    if 'adp' not in frame:
        return f'No valid ADP · 0/{total} eligible'
    values = frame['adp'].map(_number)
    counts = values[np.isfinite(values) & values.gt(0)].value_counts()
    if counts.empty:
        return f'No valid ADP · 0/{total} eligible'
    count = int(counts.max())
    modes = counts[counts.eq(count)]
    if len(modes) > 1:
        label = f'{len(modes)} ADP values tied · {count}/{total} eligible each'
    else:
        value = str(float(modes.index[0])).removesuffix('.0')
        label = f'Most frequent ADP {value} · {count}/{total} eligible'
    return f'{label} ({count / total:.1%})'


def validated_adp(frame: pd.DataFrame) -> pd.Series:
    if 'adp' not in frame:
        raise SemanticInputError('ADP coverage is missing')
    adp = frame['adp'].map(_number)
    if adp.isna().any():
        raise SemanticInputError('ADP coverage contains missing ADP or invalid values')
    if (~np.isfinite(adp) | adp.le(0)).any():
        raise SemanticInputError(
            'ADP coverage requires finite positive values for every current player'
        )
    if adp.nunique() < 2:
        raise SemanticInputError('ADP feed is flat across the current player universe')
    return adp


def validated_player_ids(frame: pd.DataFrame) -> pd.Series:
    if 'espn_id' not in frame:
        raise SemanticInputError('Current player universe is missing espn_id')
    ids = frame['espn_id'].map(_espn_id)
    if ids.duplicated().any():
        raise SemanticInputError(
            'Current player universe contains duplicate espn_id values'
        )
    return ids


def validate_source_coverage(
    frame: pd.DataFrame,
    season: int,
    requirements: CoverageRequirements,
    *,
    as_of: pd.Timestamp | None = None,
    player_fetched_at: pd.Timestamp | None = None,
) -> dict[str, Any]:
    """Validate season, eligibility, positional depth, projections, and ADP."""
    if frame.empty:
        raise SemanticInputError('Current player universe is empty')
    validated_player_ids(frame)
    required = {
        'name',
        'position',
        'projection_season',
        'eligibility_status',
    }
    missing = required.difference(frame.columns)
    if missing:
        raise SemanticInputError(
            f'Current player universe is missing columns: {sorted(missing)}'
        )
    if not frame['position'].isin(ESPN_POSITION_IDS.values()).all():
        raise SemanticInputError('Current player universe has an invalid position')
    if (
        not frame['name']
        .map(lambda name: isinstance(name, str) and bool(name.strip()))
        .all()
    ):
        raise SemanticInputError('Current player universe has an invalid player name')
    if not frame['projection_season'].eq(season).all():
        raise SemanticInputError(f'Projection season does not equal {season}')
    if not frame['eligibility_status'].eq('current').all():
        raise SemanticInputError(
            'Player universe contains noncurrent eligibility records'
        )

    position_counts = frame.groupby('position')['name'].nunique().to_dict()
    shallow_players = {
        position: (position_counts.get(position, 0), minimum)
        for position, minimum in requirements.minimum_players.items()
        if position_counts.get(position, 0) < minimum
    }
    failures = []
    if shallow_players:
        failures.append(
            f'Current-player coverage is inadequate: {shallow_players}'
        )

    raw_points = frame.get('projected_points', frame.get('projected_points_standard'))
    if raw_points is None:
        raise SemanticInputError('Projection points are missing')
    valid_projection = np.isfinite(raw_points.map(_number))
    projection_counts = (
        frame.assign(valid_projection=valid_projection)
        .groupby('position')['valid_projection']
        .sum()
        .astype(int)
        .to_dict()
    )
    shallow_projections = {
        position: (projection_counts.get(position, 0), minimum)
        for position, minimum in requirements.minimum_projections.items()
        if projection_counts.get(position, 0) < minimum
    }
    if shallow_projections:
        failures.append(
            f'Projection coverage is inadequate: {shallow_projections}'
        )

    if not valid_projection.all():
        failures.append(
            'Projection points must be finite for every current player'
        )

    try:
        validated_adp(frame)
    except SemanticInputError as exc:
        failures.append(str(exc))
    top_n = min(requirements.market_top_n, len(frame))
    # The retained coverage-report fields are necessarily complete after the
    # all-player check, including the configured top-market subset.
    market_fraction = 1.0
    reference_time = (
        pd.to_datetime(as_of, utc=True)
        if as_of is not None
        else pd.Timestamp.now(tz='UTC')
    )
    if pd.isna(reference_time):
        raise SemanticInputError('ADP validation requires a valid reference timestamp')
    player_time = reference_time if player_fetched_at is None else player_fetched_at
    if pd.isna(player_time) or player_time > reference_time:
        failures.append('Player fetch must be valid and no later than roster fetch')
    dates = frame.get('adp_updated_at', pd.Series(pd.NaT, index=frame.index))
    market_dates = dates.map(
        lambda date: (
            pd.to_datetime(date, errors='coerce', utc=True)
            if isinstance(date, (str, datetime, np.datetime64))
            else pd.NaT
        )
    )
    if market_dates.isna().any():
        failures.append('ADP provenance timestamps are missing or invalid')
    valid_dates = market_dates.dropna()
    if not valid_dates.empty:
        if valid_dates.max() > player_time:
            failures.append('ADP provenance timestamps are in the future relative to player fetch')
        oldest_age = reference_time - valid_dates.min()
        if oldest_age > pd.Timedelta(days=requirements.max_market_age_days):
            failures.append(
                f'ADP market data is stale (oldest update {oldest_age.total_seconds() / 86400:.1f} days ago)'
            )
    if failures:
        raise SemanticInputError(' · '.join([*failures, adp_summary(frame)]))

    return {
        'season': season,
        'rows': int(len(frame)),
        'position_counts': position_counts,
        'projection_counts': projection_counts,
        'market_top_n': top_n,
        'market_coverage': float(market_fraction),
        'oldest_market_timestamp': market_dates.min().isoformat(),
        'status': 'passed',
    }


def fetch_espn_player_payload(
    season: int, *, session: requests.Session | None = None, timeout: float = 30.0
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fetch ESPN data without fallback and return response provenance."""
    client = session or requests.Session()
    url = ESPN_PLAYER_URL.format(season=season)
    player_filter = {
        'players': {
            'filterActive': {'value': True},
            'limit': 2000,
            'sortPercOwned': {'sortPriority': 1, 'sortAsc': False},
        }
    }
    response = client.get(
        url,
        headers={
            'x-fantasy-filter': json.dumps(player_filter, separators=(',', ':')),
            'User-Agent': 'ffbayes/0.1 current-season draft validation',
        },
        timeout=timeout,
    )
    response.raise_for_status()
    raw = response.content
    try:
        payload = response.json()
    except ValueError as exc:
        raise SemanticInputError('ESPN player response was not valid JSON') from exc
    fetched_at = datetime.now(timezone.utc).isoformat()
    canonical_payload = json.dumps(payload, sort_keys=True).encode('utf-8')
    provenance = {
        'source': 'espn_fantasy_players',
        'url': url,
        'season': season,
        'fetched_at': fetched_at,
        'cache_mode': 'off',
        'http_status': response.status_code,
        'bytes': len(raw),
        'sha256': hashlib.sha256(canonical_payload).hexdigest(),
        'transport_sha256': hashlib.sha256(raw).hexdigest(),
        'reported_players': len(payload.get('players', [])),
    }
    return payload, provenance


def write_source_snapshot(
    payload: Mapping[str, Any], provenance: Mapping[str, Any], output_dir: Path
) -> tuple[Path, Path]:
    """Write a run-scoped source snapshot and its matching manifest."""
    output_dir.mkdir(parents=True, exist_ok=False)
    payload_path = output_dir / 'espn_players.json'
    manifest_path = output_dir / 'source_manifest.json'
    payload_path.write_text(json.dumps(payload, sort_keys=True), encoding='utf-8')
    manifest_path.write_text(
        json.dumps(dict(provenance), indent=2, sort_keys=True), encoding='utf-8'
    )
    return payload_path, manifest_path
