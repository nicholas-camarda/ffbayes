"""Closed synthetic replay for forecast and timing arithmetic. No file inputs."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from statistics import mean
from typing import Any

import pandas as pd

from ffbayes.draft_2026.engine import _availability_probability

_STATUS = 'synthetic_unverified'
_SCORING = 'toy-league-points-v1'
_SLOTS = ('RB', 'WR', 'DST')
# One artificial season per draft. Explicit one-based owner schedules.
_SCHEDULES = {3: (1, 2, 3, 3, 2, 1, 1, 2, 3), 4: (1, 2, 3, 4, 4, 3, 2, 1, 1, 2, 3, 4)}
_PLAN = {2001: 3, 2002: 3, 2003: 4, 2004: 4}
Row = dict[str, Any]


@dataclass(frozen=True, slots=True)
class _Forecast:
    draft: str
    player: int
    position: str
    projected: float
    adp: float


@dataclass(frozen=True, slots=True)
class _Pick:
    draft: str
    overall: int
    team: int
    player: int
    at: datetime


@dataclass(frozen=True, slots=True)
class _Outcome:
    draft: str
    player: int
    status: str
    points: float | None


@dataclass(frozen=True, slots=True)
class _Fixture:
    status: str
    draft: str
    season: int
    teams: int
    scoring: str
    known_at: datetime  # Joint rules, projection and market snapshot
    cutoff: datetime
    forecasts: tuple[_Forecast, ...]
    picks: tuple[_Pick, ...]
    outcome_scoring: str
    season_complete_at: datetime
    outcomes: tuple[_Outcome, ...]


def _fixture(season: int) -> _Fixture:
    n = _PLAN[season]
    key = f'toy-{season}'
    start = datetime(season, 8, 20, 12, tzinfo=timezone.utc)
    forecasts = []
    outcomes = []
    picks = []
    for i in range(1, 3 * n + 2):
        player = i if i <= 2 * n else -i
        position = _SLOTS[(i - 1) // n] if i <= 3 * n else 'WR'
        # Straddle 35% for turn 2 in each format.
        adp = {3: 2 * n - 1 - 2.32, 4: 2 * n - 1 - 2.30}.get(i, float(i))
        forecasts.append(_Forecast(key, player, position, 100 - i, adp))
        if i == 1:
            outcomes.append(_Outcome(key, player, 'missed_season', 0))
        elif i == 2:
            outcomes.append(_Outcome(key, player, 'unverified', None))
        else:
            outcomes.append(
                _Outcome(key, player, 'complete', 100 - i + (-1) ** i * (season - 2000))
            )
        if i <= 3 * n:
            round_index, offset = divmod(i - 1, n)
            team = n - offset if round_index % 2 else offset + 1
            # Vary opponent selections within a round.
            selected = i
            if season % 2 == 0 and i in (n + 1, n + 2):
                selected = 2 * n + 3 - i
            picks.append(
                _Pick(
                    key,
                    i,
                    team,
                    -selected if selected > 2 * n else selected,
                    start + timedelta(minutes=i),
                )
            )
    return _Fixture(
        _STATUS,
        key,
        season,
        n,
        _SCORING,
        start - timedelta(days=1),
        start,
        tuple(forecasts),
        tuple(picks),
        _SCORING,
        datetime(season + 1, 2, 1, tzinfo=timezone.utc),
        tuple(outcomes),
    )


def _require(valid: bool, field: str) -> None:
    if not valid:
        raise ValueError(f'Invalid synthetic fixture: {field}')


def _number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(float(value))


def _validate(f: _Fixture) -> None:
    _require(
        f.status == _STATUS
        and type(f.season) is int
        and f.season in _PLAN
        and f.draft == f'toy-{f.season}'
        and type(f.teams) is int
        and f.teams == _PLAN[f.season],
        'draft identity',
    )
    _require(f.scoring == f.outcome_scoring == _SCORING, 'scoring')
    schedule = _SCHEDULES[f.teams]
    _require(len(f.picks) == len(schedule), 'pick count')
    for stamp in (f.known_at, f.cutoff, *(p.at for p in f.picks), f.season_complete_at):
        _require(
            type(stamp) is datetime and stamp.tzinfo is timezone.utc, 'UTC timestamp'
        )
    _require(
        f.known_at.year == f.cutoff.year == f.picks[-1].at.year == f.season
        and timedelta() <= f.cutoff - f.known_at <= timedelta(days=7)
        and f.season_complete_at == datetime(f.season + 1, 2, 1, tzinfo=timezone.utc),
        'season or snapshot time',
    )
    for rows in (f.forecasts, f.picks, f.outcomes):
        _require(
            all(
                r.draft == f.draft and type(r.player) is int and r.player != 0
                for r in rows
            )
            and len({r.player for r in rows}) == len(rows),
            'draft or player identity',
        )
    pool = {p.player: p.position for p in f.forecasts}
    _require(
        len(pool) == len(schedule) + 1 and {o.player for o in f.outcomes} == set(pool),
        'pool coverage',
    )
    for p in f.forecasts:
        _require(
            p.position in _SLOTS
            and _number(p.projected)
            and p.projected >= 0
            and _number(p.adp)
            and p.adp > 0,
            'forecast',
        )
    _require(len({p.adp for p in f.forecasts}) > 1, 'flat market')
    for o in f.outcomes:
        _require(
            (o.status == 'unverified' and o.points is None)
            or (o.status == 'complete' and _number(o.points))
            or (o.status == 'missed_season' and _number(o.points) and o.points == 0),
            'outcome',
        )
    previous = f.cutoff
    rosters: dict[int, set[str]] = defaultdict(set)
    for i, pick in enumerate(f.picks, 1):
        _require(
            type(pick.overall) is int
            and pick.overall == i
            and type(pick.team) is int
            and pick.team == schedule[i - 1]
            and pick.at > previous
            and pick.player in pool,
            'pick sequence',
        )
        previous = pick.at
        rosters[pick.team].add(pool[pick.player])
    _require(all(slots == set(_SLOTS) for slots in rosters.values()), 'roster')


def _summaries(
    rows: list[Row], keys: tuple[str, ...], metrics: tuple[str, ...]
) -> list[Row]:
    groups: dict[tuple[Any, ...], list[Row]] = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    results = []
    for key, group in sorted(groups.items()):
        scored = [r for r in group if r[metrics[0]] is not None]
        result = dict(zip(keys, key))
        result.update(
            rows=len(group),
            scored=len(scored),
            missing=len(group) - len(scored),
            drafts=len({r['draft'] for r in group}),
        )
        for metric in metrics:
            by_draft: dict[str, list[float]] = defaultdict(list)
            for r in scored:
                by_draft[r['draft']].append(r[metric])
            result[metric] = mean(r[metric] for r in scored) if scored else None
            result[metric + '_by_draft'] = {
                d: mean(values) for d, values in by_draft.items()
            }
        results.append(result)
    return results


def _evaluate(fixtures: tuple[_Fixture, ...]) -> Row:
    for f in fixtures:
        _validate(f)
    _require(
        len(fixtures) == len(_PLAN) and {f.season for f in fixtures} == set(_PLAN),
        'draft coverage',
    )
    _require(
        len({tuple(p.player for p in f.picks) for f in fixtures}) == len(fixtures),
        'repeated replay',
    )
    errors: list[Row] = []
    timing: list[Row] = []
    turns: list[Row] = []
    for f in fixtures:
        common = dict(draft=f.draft, format=f'{f.teams}-team snake RB/WR/DST')
        outcomes = {o.player: o for o in f.outcomes}
        selected = {p.player: p.overall for p in f.picks}
        for player in f.forecasts:
            outcome = outcomes[player.player]
            error = (
                None if outcome.points is None else player.projected - outcome.points
            )
            band = math.ceil(player.adp / f.teams)
            errors.append(
                dict(
                    **common,
                    player=player.player,
                    position=player.position,
                    adp_round=band,
                    outcome=outcome.status,
                    signed=error,
                    absolute=None if error is None else abs(error),
                )
            )
        for pick in f.picks:
            target = next(
                (p.overall for p in f.picks[pick.overall :] if p.team == pick.team),
                None,
            )
            status = (
                'last_turn'
                if target is None
                else 'back_to_back'
                if target == pick.overall + 1
                else 'active'
            )
            turns.append(
                dict(**common, current=pick.overall, target=target, status=status)
            )
            if target is None or status != 'active':
                continue
            available = [
                p
                for p in f.forecasts
                if p.player not in selected or selected[p.player] > pick.overall
            ]
            probabilities = _availability_probability(
                pd.Series([p.adp for p in available]), target
            )
            for p, prob in zip(available, probabilities, strict=True):
                survived = int(p.player not in selected or selected[p.player] >= target)
                baseline = int(p.adp >= target)
                timing.append(
                    dict(
                        **common,
                        current=pick.overall,
                        target=target,
                        intervening=target - pick.overall - 1,
                        player=p.player,
                        observed=survived,
                        live=prob,
                        baseline=baseline,
                        side='below' if prob < 0.35 else 'at_or_above',
                        live_brier=(prob - survived) ** 2,
                        baseline_brier=(baseline - survived) ** 2,
                    )
                )
    metrics = ('observed', 'live', 'baseline', 'live_brier', 'baseline_brier')
    return dict(
        status=_STATUS,
        fixtures=[asdict(f) for f in fixtures],
        turns=turns,
        errors=errors,
        timing=timing,
        points=_summaries(
            errors, ('format', 'position', 'adp_round'), ('signed', 'absolute')
        ),
        horizons=_summaries(timing, ('format', 'intervening'), metrics),
        live_calibration=_summaries(timing, ('format', 'intervening', 'side'), metrics),
        baseline_calibration=_summaries(
            timing, ('format', 'intervening', 'baseline'), metrics
        ),
    )


def evaluate_synthetic() -> Row:
    """Replay only the bundled examples. All variation is artificial."""
    return _evaluate(tuple(_fixture(year) for year in _PLAN))


if __name__ == '__main__':
    print(
        json.dumps(
            evaluate_synthetic(), default=datetime.isoformat, allow_nan=False, indent=2
        )
    )
