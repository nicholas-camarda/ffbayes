"""Offline aggregate inventory of historical player-game rows."""

import csv
import json
import os
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import TextIO

_REQUIRED = {'Season', 'PlayerID', 'Tm', 'G#', 'Date', 'Opp', 'FantPt', 'FantPtPPR'}


class InventoryError(ValueError):
    """Only fixed diagnostic codes may reach the report."""


def _number(value: str) -> Decimal | None:
    if re.fullmatch(
        r'[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[Ee][+-]?[0-9]+)?', value
    ):
        try:
            return Decimal(value)
        except InvalidOperation:
            pass
    return None


def _date(value: str) -> date | None:
    try:
        if re.fullmatch(r'[0-9]{1,2}/[0-9]{1,2}/[0-9]{4}', value):
            return datetime.strptime(value, '%m/%d/%Y').date()
        if re.fullmatch(r'[0-9]{4}-[0-9]{2}-[0-9]{2}', value):
            return date.fromisoformat(value)
    except ValueError:
        pass
    return None


def _pairs(dated: Counter[str], undated: Counter[str]) -> tuple[int, int, bool]:
    """Maximum disjoint capacity, candidate rows and any nonunique choice."""
    exact = sum(min(n, undated[opp]) for opp, n in dated.items() if opp)
    # After exact matches, only a blank opponent can bridge the two sides.
    pairs = exact + min(
        dated.total() - exact, undated.total() - exact, dated[''] + undated['']
    )
    candidates = 0
    ambiguous = False
    for side, other in ((dated, undated), (undated, dated)):
        total = other.total()
        for opp, n in side.items():
            options = total if not opp else other[opp] + other['']
            if options:
                candidates += n
                ambiguous |= options > 1
    return pairs, candidates, ambiguous


@dataclass
class _Season:
    counts: Counter[str] = field(default_factory=Counter)
    positive: Counter[Decimal] = field(default_factory=Counter)
    games: dict[
        tuple[str, str, str], list[tuple[date | None, str, Decimal, Decimal]]
    ] = field(default_factory=lambda: defaultdict(list))

    def add(self, row: dict[str, str]) -> None:
        c = self.counts
        c['rows'] += 1
        if 'adp' in row:
            value = _number(row['adp'])
            if not row['adp']:
                c['adp_missing_rows'] += 1
            elif value is None or value <= 0:
                c['adp_invalid_rows'] += 1
            else:
                self.positive[value] += 1

        game = row['G#'].lstrip('0')
        day = _date(row['Date'])
        standard, ppr = _number(row['FantPt']), _number(row['FantPtPPR'])
        bad_date = bool(row['Date']) and day is None
        missing_key = not (
            row['PlayerID'] and row['Tm'] and re.fullmatch('[0-9]+', game)
        )
        c['missing_key_rows'] += missing_key
        c['invalid_date_rows'] += bad_date
        c['dated_rows'] += day is not None
        c['undated_rows'] += not row['Date']
        c['missing_opponent_rows'] += not row['Opp']
        c['incomplete_points_rows'] += standard is None or ppr is None
        if missing_key or bad_date or standard is None or ppr is None:
            c['excluded_rows'] += 1
            return
        self.games[row['PlayerID'], row['Tm'], game].append(
            (day, row['Opp'], standard, ppr)
        )

    def report(self, has_adp: bool) -> dict:
        c = self.counts.copy()
        for rows in self.games.values():
            if len(rows) == 1:
                c['unmatched_rows'] += 1
                continue
            dates = {day for day, *_ in rows if day}
            opponents = {opp for _, opp, *_ in rows if opp}
            groups: dict[
                tuple[Decimal, Decimal], tuple[Counter[str], Counter[str]]
            ] = {}
            dated = 0
            for day, opp, standard, ppr in rows:
                dated += day is not None
                sides = groups.setdefault((standard, ppr), (Counter(), Counter()))
                sides[day is None][opp] += 1
            c['repeated_dated_keys'] += dated > 1
            c['repeated_undated_keys'] += len(rows) - dated > 1
            c['conflicting_date_keys'] += len(dates) > 1
            c['conflicting_opponent_keys'] += len(opponents) > 1
            c['conflicting_points_keys'] += len(groups) > 1
            ambiguous = False
            for sides in groups.values():
                pairs, candidates, multiple = _pairs(*sides)
                c['possible_pairs'] += pairs
                c['excess_rows'] += candidates - 2 * pairs
                c['unmatched_rows'] += sum(side.total() for side in sides) - candidates
                if multiple:
                    c['ambiguous_rows'] += candidates
                    ambiguous = True
            c['ambiguous_keys'] += ambiguous

        status = 'absent'
        if has_adp:
            status = 'invalid' if c['adp_invalid_rows'] else 'all_missing'
            if self.positive:
                status = 'flat' if len(self.positive) == 1 else 'varied'
        keys = """
            rows dated_rows undated_rows invalid_date_rows missing_opponent_rows
            incomplete_points_rows missing_key_rows excluded_rows possible_pairs
            excess_rows unmatched_rows ambiguous_rows ambiguous_keys repeated_dated_keys
            repeated_undated_keys conflicting_date_keys conflicting_opponent_keys
            conflicting_points_keys adp_missing_rows adp_invalid_rows
        """
        return {
            **{key: c[key] for key in keys.split()},
            'adp_status': status,
            'adp_positive_rows': self.positive.total(),
            'adp_distinct_positive': len(self.positive),
            'adp_mode_count': max(self.positive.values(), default=0),
        }


def inventory(stream: TextIO) -> dict:
    reader = csv.reader(stream, strict=True)
    header = next(reader, [])
    consumed = {name.casefold() for name in _REQUIRED | {'adp'}}
    names = [name.strip().casefold() for name in header]
    aliases = [name for name in names if name in consumed]
    if (
        not _REQUIRED.issubset(header)
        or '' in names
        or any('\0' in name for name in header)
        or len(set(header)) != len(header)
        or len(set(aliases)) != len(aliases)
        or ('adp' in names and 'adp' not in header)
    ):
        raise InventoryError('invalid_header')
    seasons: dict[str, _Season] = defaultdict(_Season)
    for fields in reader:
        if len(fields) != len(header) or any('\0' in value for value in fields):
            raise InventoryError('invalid_row')
        row = dict(zip(header, (value.strip() for value in fields)))
        if not re.fullmatch('[1-9][0-9]{3}', row['Season']):
            raise InventoryError('invalid_season')
        seasons[row['Season']].add(row)
    if not seasons:
        raise InventoryError('no_rows')
    return {
        'rows': sum(s.counts['rows'] for s in seasons.values()),
        'draft_count': None,
        'adp_freshness': 'unverified',
        'seasons': {
            year: s.report('adp' in header) for year, s in sorted(seasons.items())
        },
    }


def main() -> int:
    try:
        if len(sys.argv) != 3 or sys.argv[1] != '--input':
            raise InventoryError('expected_input')
        path = Path(sys.argv[2])
        with path.open(encoding='utf-8-sig', newline='') as stream:
            before = os.fstat(stream.fileno())
            result = inventory(stream)
            after = path.stat()
            if not os.path.samestat(before, after) or (
                before.st_size,
                before.st_mtime_ns,
            ) != (after.st_size, after.st_mtime_ns):
                raise InventoryError('input_changed')
    except InventoryError as exc:
        result = {'error': str(exc)}
    except (OSError, UnicodeError, csv.Error, ValueError):
        result = {'error': 'unreadable_input'}
    except KeyboardInterrupt:
        result = {'error': 'interrupted'}
    print(json.dumps(result, sort_keys=True))
    return 2 if 'error' in result else 0


if __name__ == '__main__':
    sys.exit(main())
