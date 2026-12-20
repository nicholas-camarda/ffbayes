import json
import sys
from collections import Counter
from io import StringIO
from itertools import combinations_with_replacement, product

import pytest

from ffbayes.evaluation import inventory as audit

HEADER = 'Season,PlayerID,Tm,G#,Date,Opp,FantPt,FantPtPPR'
DATED = '2024,001,A,1,2024-09-01,B,-1,0'
UNDATED = '2024,001,A,01,,B,-1.0,0.00'


def report(*rows, header=HEADER):
    return audit.inventory(StringIO('\n'.join((header, *rows))))


def test_totals_and_identity_are_order_independent():
    rows = [
        DATED,
        UNDATED,
        UNDATED,
        DATED.replace('001', '1'),
        UNDATED.replace('2024', '2023'),
        UNDATED.replace(',A,', ',C,'),
        UNDATED.replace('01,,', '2,,'),
    ]
    result = report(*rows)
    assert result == report(*reversed(rows))
    assert result['rows'] == 7 and result['draft_count'] is None
    assert result['adp_freshness'] == 'unverified'
    assert result['seasons']['2023']['unmatched_rows'] == 1
    s = result['seasons']['2024']
    assert s['rows'] == 6 and s['dated_rows'] == 2 and s['undated_rows'] == 4
    assert s['possible_pairs'] == s['excess_rows'] == s['ambiguous_keys'] == 1
    assert s['ambiguous_rows'] == s['unmatched_rows'] == 3
    assert s['repeated_undated_keys'] == 1 and s['repeated_dated_keys'] == 0
    assert s['adp_status'] == 'absent' and s['adp_missing_rows'] == 0


@pytest.mark.parametrize(
    'second, diagnostic',
    [
        (DATED, 'repeated_dated_keys'),
        (DATED.replace('09-01', '09-02'), 'conflicting_date_keys'),
        (UNDATED.replace(',B,', ',C,'), 'conflicting_opponent_keys'),
        (UNDATED.replace('-1.0', '1'), 'conflicting_points_keys'),
        (UNDATED.replace('0.00', '1'), 'conflicting_points_keys'),
    ],
)
def test_conflicts_and_same_side_repeats(second, diagnostic):
    s = report(DATED, second)['seasons']['2024']
    assert s[diagnostic] == 1
    assert s['possible_pairs'] == 0 and s['unmatched_rows'] == 2


def test_missing_opponent_and_invalid_records():
    s = report(
        DATED.replace('2024-09-01', '9/1/2024'),
        UNDATED.replace(',B,', ',,'),
        DATED.replace('001', ''),
        UNDATED.replace(',A,', ',,'),
        DATED.replace(',1,', ',0,'),
        DATED.replace('09-01', '02-31'),
        UNDATED.replace('-1.0', 'NaN'),
        DATED[:-1],
    )['seasons']['2024']
    assert s['possible_pairs'] == s['missing_opponent_rows'] == 1
    assert s['missing_key_rows'] == 3 and s['invalid_date_rows'] == 1
    assert s['incomplete_points_rows'] == 2 and s['excluded_rows'] == 6
    assert s['unmatched_rows'] == s['excess_rows'] == 0


def test_disjoint_counts_against_exhaustive_assignments():
    def capacity(left, right):
        if not left:
            return 0
        return max(
            [capacity(left[1:], right)]
            + [
                1 + capacity(left[1:], right[:i] + right[i + 1 :])
                for i, opp in enumerate(right)
                if not left[0] or not opp or left[0] == opp
            ]
        )

    sides = [
        side
        for n in range(4)
        for side in combinations_with_replacement(('', 'B', 'C'), n)
    ]
    for left, right in product(sides, repeat=2):
        degrees = [
            sum(not x or not y or x == y for y in b)
            for a, b in ((left, right), (right, left))
            for x in a
        ]
        assert audit._pairs(Counter(left), Counter(right)) == (
            capacity(left, right),
            sum(d > 0 for d in degrees),
            any(d > 1 for d in degrees),
        )


@pytest.mark.parametrize(
    'values,status,missing,invalid,distinct,mode',
    [
        (['', ' '], 'all_missing', 2, 0, 0, 0),
        (['bad', 'NaN', 'inf', '-1', '0', '1_2'], 'invalid', 0, 6, 0, 0),
        (['2', '2.00', '0', ''], 'flat', 1, 1, 1, 2),
        (['2', '2.0', '3'], 'varied', 0, 0, 2, 2),
    ],
)
def test_adp_is_row_coverage_only(values, status, missing, invalid, distinct, mode):
    s = report(*(DATED + ',' + v for v in values), header=HEADER + ',adp')['seasons'][
        '2024'
    ]
    assert s['adp_status'] == status
    assert s['adp_missing_rows'] == missing and s['adp_invalid_rows'] == invalid
    assert s['adp_positive_rows'] == len(values) - missing - invalid
    assert s['adp_distinct_positive'] == distinct and s['adp_mode_count'] == mode


@pytest.mark.parametrize(
    'content',
    [
        '',
        HEADER,
        HEADER + ',adp,ADP',
        HEADER + ', ',
        HEADER.replace('Opp', 'other'),
        HEADER + '\n' + DATED + '\n\n',
        HEADER + '\n' + DATED + ',extra',
        HEADER + '\n' + DATED.replace('2024,', '2024.0,'),
        HEADER + '\n' + DATED + '\n"unfinished',
        None,
    ],
)
def test_cli_fails_closed(content, tmp_path, monkeypatch, capsys):
    path = tmp_path / 'sensitive.csv'
    if content is not None:
        path.write_text(content)
    monkeypatch.setattr(sys, 'argv', ['inventory', '--input', str(path)])
    assert audit.main() == 2
    out, err = capsys.readouterr()
    assert not err and json.loads(out) in [
        {'error': code}
        for code in (
            'invalid_header',
            'invalid_row',
            'invalid_season',
            'no_rows',
            'unreadable_input',
        )
    ]


def test_read_only_and_changed_or_interrupted_read(tmp_path, monkeypatch, capsys):
    path = tmp_path / 'sensitive.csv'
    content = HEADER + ',Name\n' + DATED + ',private'
    path.write_text(content)
    monkeypatch.setattr(sys, 'argv', ['inventory', '--input', str(path)])
    assert audit.main() == 0
    out, err = capsys.readouterr()
    assert not err and json.loads(out) == report(DATED)
    assert all(
        token not in out for token in ('private', '001', 'sensitive', '2024-09-01')
    )
    assert path.read_text() == content

    original = audit.inventory

    def changed(stream):
        result = original(stream)
        path.write_text(content + '\n')
        return result

    def interrupted(stream):
        raise KeyboardInterrupt

    for fake, code in [(changed, 'input_changed'), (interrupted, 'interrupted')]:
        monkeypatch.setattr(audit, 'inventory', fake)
        assert audit.main() == 2
        assert json.loads(capsys.readouterr().out) == {'error': code}


def test_case_distinct_unused_columns_are_ignored():
    assert report(DATED + ',X,Y', header=HEADER + ',Position,position') == report(DATED)


@pytest.mark.parametrize('extra', ['Position,Position', 'adp,ADP', 'playerid,x', ' Opp ,x'])
def test_duplicate_or_competing_headers(extra):
    with pytest.raises(audit.InventoryError, match='invalid_header'):
        report(DATED + ',X,Y', header=HEADER + ',' + extra)
