"""Read-only comparison of a league profile and local ESPN football settings."""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NoReturn

from .league import LeagueProfile
from .sources import ESPN_POSITION_IDS

LINEUP_SLOTS = {
    '0': 'QB',
    '2': 'RB',
    '4': 'WR',
    '6': 'TE',
    '16': 'DST',
    '17': 'K',
    '20': 'Bench',
    '21': 'IR',
    '23': 'FLEX',
}
STARTER_SLOTS = set(LINEUP_SLOTS.values()) - {'Bench', 'IR'}
POSITION_KEYS = {str(code): position for code, position in ESPN_POSITION_IDS.items()}
TURNOVERS = {'20': 'Passing interceptions', '72': 'Lost fumbles'}
# Linear scoring rules used by the portable profile, plus offensive turnovers.
# fmt: off
SUPPORTED_STATS = {
    '3', '4', '20', '24', '25', '42', '43', '53', '72',
    '74', '76', '77', '79', '80', '82', '85', '86', '88',
    '89', '90', '91', '92', '93', '94', '95', '96', '97', '98', '99',
    '101', '102', '103', '104', '105', '121', '122', '123', '124', '125',
}
# fmt: on
SCORING_METADATA = {
    'scoringItems',
    'scoringType',
    'allowOutOfPositionScoring',
    'homeTeamBonus',
    'playoffHomeTeamBonus',
    'playerRankType',
    'matchupTieRule',
    'matchupTieRuleBy',
    'playoffMatchupTieRule',
    'playoffMatchupTieRuleBy',
}


class InvalidInput(ValueError):
    """An error whose message contains only fixed labels."""


def _json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise InvalidInput('JSON contains duplicate object keys.')
        result[key] = value
    return result


def _invalid_constant(_: str) -> None:
    raise InvalidInput('JSON contains a nonfinite number.')


def _read_object(filename: str, label: str) -> dict[str, Any]:
    try:
        path = Path(filename)
        if not path.is_file():
            raise InvalidInput('Supply a readable local JSON file.')
        data = json.loads(
            path.read_text(encoding='utf-8'),
            object_pairs_hook=_json_object,
            parse_constant=_invalid_constant,
        )
    except InvalidInput as exc:
        raise InvalidInput(f'{label}. {exc}') from None
    except (OSError, ValueError, RecursionError):
        raise InvalidInput(f'{label}. Supply a readable local JSON file.') from None
    if not isinstance(data, dict):
        raise InvalidInput(f'{label}. Expected a JSON object.')
    return data


def _object_at(data: dict[str, Any], key: str) -> dict[str, Any]:
    value = data.get(key, {})
    if not isinstance(value, dict):
        raise InvalidInput(f'ESPN {key} must be an object.')
    return value


def _count_at(data: dict[str, Any], key: str, label: str) -> int | None:
    if key not in data:
        return None
    value = data[key]
    if type(value) is not int or value < 0:
        raise InvalidInput(f'ESPN {label} must be a nonnegative integer.')
    return value


def _points(value: Any, label: str = 'scoring points and overrides') -> float:
    try:
        if type(value) in (int, float) and math.isfinite(value):
            return float(value)
    except OverflowError:
        pass
    raise InvalidInput(f'ESPN {label} must be finite numbers.')


@dataclass
class Comparison:
    lines: list[str] = field(default_factory=list)
    has_findings: bool = False

    def unverified(self, message: str) -> None:
        self.lines.append(f'UNVERIFIED {message}')
        self.has_findings = True

    def compare(
        self,
        label: str,
        profile: object,
        espn: object,
        *,
        profile_text: str | None = None,
        espn_text: str | None = None,
    ) -> None:
        detail = (
            f'{label} | profile={profile if profile_text is None else profile_text}'
        )
        if espn is None:
            self.unverified(f'{detail} | ESPN=missing')
            return
        status = 'MATCH' if profile == espn else 'DIFFERENCE'
        self.lines.append(
            f'{status} {detail} | ESPN={espn if espn_text is None else espn_text}'
        )
        self.has_findings |= status == 'DIFFERENCE'


def _compare_roster(
    profile: LeagueProfile,
    settings: dict[str, Any],
    supplied_slots: set[str],
    report: Comparison,
) -> None:
    counts = _object_at(_object_at(settings, 'rosterSettings'), 'lineupSlotCounts')
    expected = {
        **profile.roster_slots,
        'Bench': profile.bench_slots,
        'IR': profile.ir_slots,
    }
    for code, slot in LINEUP_SLOTS.items():
        count = _count_at(counts, code, slot)
        report.compare(
            slot,
            expected[slot],
            count,
            profile_text='missing (effective 0)'
            if slot in STARTER_SLOTS and slot not in supplied_slots
            else None,
        )
        if slot not in STARTER_SLOTS or not (expected[slot] or count):
            continue
        eligibility = ', '.join(sorted(profile.eligible_positions(slot))) or 'none'
        espn_eligibility = (
            ', '.join(sorted(('RB', 'WR', 'TE'))) if slot == 'FLEX' else slot
        )
        report.compare(
            f'{slot} eligibility',
            eligibility,
            espn_eligibility if count is not None else None,
        )
    if any(
        count
        for slot, count in profile.roster_slots.items()
        if slot not in STARTER_SLOTS
    ):
        report.unverified('Profile has unsupported active lineup slots.')
    for index, code in enumerate(counts, start=1):
        if (
            not code.isascii()
            or not code.isdecimal()
            or (code != '0' and code.startswith('0'))
        ):
            raise InvalidInput('ESPN lineup slot IDs must use canonical numeric keys.')
        if code not in LINEUP_SLOTS and _count_at(counts, code, 'lineup slot count'):
            report.unverified(
                f'ESPN lineup entry {index} has an unsupported active slot.'
            )


@dataclass
class ScoringItem:
    base: float | None
    overrides: dict[str, float]
    comparable: bool


def _scoring_items(
    scoring: dict[str, Any], report: Comparison
) -> dict[str, ScoringItem]:
    raw_items = scoring.get('scoringItems', [])
    if not isinstance(raw_items, list):
        raise InvalidInput('ESPN scoringItems must be an array.')
    items: dict[str, ScoringItem] = {}
    seen: set[str] = set()
    for index, raw in enumerate(raw_items, start=1):
        if not isinstance(raw, dict):
            raise InvalidInput('ESPN scoringItems entries must be objects.')
        base = _points(raw['points']) if 'points' in raw else None
        overrides: dict[str, float] = {}
        comparable = True
        for code, value in _object_at(raw, 'pointsOverrides').items():
            points = _points(value)
            position = POSITION_KEYS.get(code)
            if position is None:
                report.unverified(
                    f'ESPN scoring item {index} has an unsupported override position.'
                )
                comparable = False
            else:
                overrides[position] = points

        stat_id = _count_at(raw, 'statId', 'stat ID')
        if stat_id is None:
            report.unverified(f'ESPN scoring item {index} is missing its stat ID.')
            continue
        key = str(stat_id)
        if raw.get('isReverseItem', False) is not False or raw.keys() - {
            'statId',
            'points',
            'pointsOverrides',
            'isReverseItem',
            'leagueRanking',
            'leagueRankingChange',
        }:
            report.unverified(f'ESPN scoring item {index} has unsupported rule fields.')
            comparable = False
        if key in seen:
            report.unverified(f'ESPN scoring item {index} repeats a stat ID.')
            comparable = False
        seen.add(key)
        if key in SUPPORTED_STATS:
            items[key] = ScoringItem(base, overrides, comparable)
        elif base != 0 or any(overrides.values()):
            report.unverified(
                f'ESPN scoring item {index} has an unsupported stat with active or missing points.'
            )
    return items


def _compare_scoring(
    profile: LeagueProfile, settings: dict[str, Any], report: Comparison
) -> None:
    scoring = _object_at(settings, 'scoringSettings')
    home_bonus = _points(scoring.get('homeTeamBonus', 0), 'home-team bonuses')
    playoff_bonus = _points(
        scoring.get('playoffHomeTeamBonus', 0), 'playoff home-team bonuses'
    )
    if (
        scoring.keys() - SCORING_METADATA
        or scoring.get('scoringType', 'H2H_POINTS') != 'H2H_POINTS'
        or scoring.get('allowOutOfPositionScoring', False) is not False
        or home_bonus != 0
        or playoff_bonus != 0
    ):
        report.unverified('ESPN scoring settings include unsupported scoring options.')
    if profile.bonuses:
        report.unverified('Profile has bonus rules that require manual comparison.')
    items = _scoring_items(scoring, report)
    configured = set(profile.scoring_items)
    for overrides in profile.scoring_overrides.values():
        configured.update(overrides)
    for weights in (profile.scoring_items, *profile.scoring_overrides.values()):
        if any(points for key, points in weights.items() if key not in SUPPORTED_STATS):
            report.unverified('Profile has unsupported active stat weights.')
            break
    for key in sorted(
        (configured | items.keys() | TURNOVERS.keys()) & SUPPORTED_STATS, key=int
    ):
        label = f'{TURNOVERS.get(key, "Scoring stat")} ({key})'
        item = items.get(key)
        base = profile.scoring_items.get(key, 0.0)
        if item is not None and not item.comparable:
            report.unverified(f'{label} | profile={base} | ESPN=ambiguous rule')
            continue
        espn_base = item.base if item else None
        report.compare(
            label,
            base,
            espn_base,
            profile_text=None
            if key in profile.scoring_items
            else 'missing (effective 0.0)',
        )
        espn_overrides = item.overrides if item else {}
        for position in ESPN_POSITION_IDS.values():
            overrides = profile.scoring_overrides.get(position, {})
            if key in overrides or position in espn_overrides:
                report.compare(
                    f'{label} effective {position}',
                    overrides.get(key, base),
                    espn_overrides.get(position, espn_base),
                    profile_text=f'{base} (base)' if key not in overrides else None,
                    espn_text=f'{espn_base} (base)'
                    if position not in espn_overrides
                    else None,
                )


def _compare(
    profile: LeagueProfile, rules: dict[str, Any], supplied_slots: set[str]
) -> Comparison:
    report = Comparison()
    settings = _object_at(rules, 'settings')
    report.compare('Season', profile.season, _count_at(rules, 'seasonId', 'season'))
    report.compare(
        'Teams', profile.team_count, _count_at(settings, 'size', 'team count')
    )
    draft = _object_at(settings, 'draftSettings')
    if 'type' in draft and type(draft['type']) not in (str, int):
        raise InvalidInput('ESPN draft type must be a string or integer.')
    if 'type' not in draft or draft['type'] == 'SNAKE':
        report.compare(
            'Draft type', profile.draft_format, 'snake' if 'type' in draft else None
        )
    else:
        report.unverified('Draft type | profile=snake | ESPN=unsupported type')
    _compare_roster(profile, settings, supplied_slots, report)
    _compare_scoring(profile, settings, report)
    return report


class _PrivateArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        super().error(
            'Use --profile and --rules exactly once each with local JSON files. See --help.'
        )


def main() -> int:
    parser = _PrivateArgumentParser(
        prog='ffbayes check-league',
        description='Compare an authorized local ESPN rules copy.',
    )
    parser.add_argument(
        '--profile',
        action='append',
        required=True,
        metavar='JSON',
        help='Local league profile',
    )
    parser.add_argument(
        '--rules',
        action='append',
        required=True,
        metavar='JSON',
        help='Local ESPN settings copy',
    )
    args = parser.parse_args()
    if len(args.profile) != 1 or len(args.rules) != 1:
        parser.error('Repeated file argument.')
    try:
        raw_profile = _read_object(args.profile[0], 'Profile')
        try:
            profile = LeagueProfile.from_mapping(raw_profile)
        except (ValueError, TypeError, OverflowError):
            raise InvalidInput(
                'Profile fields are invalid. Check the league profile format.'
            ) from None
        supplied_slots = {slot.upper().strip() for slot in raw_profile['roster_slots']}
        report = _compare(
            profile, _read_object(args.rules[0], 'ESPN rules'), supplied_slots
        )
    except InvalidInput as exc:
        print(f'Invalid input. {exc}', file=sys.stderr)
        return 2
    for line in report.lines:
        print(line)
    if report.has_findings:
        print(
            'Review differences and obtain explicit or manually confirmed settings before drafting.'
        )
    else:
        print('All supported fields match in the supplied files.')
    print(
        'Manually check waiver rules, draft order, tie-breakers, and other platform settings.'
    )
    return int(report.has_findings)
