from __future__ import annotations

import json
import socket
from pathlib import Path

import pytest

from ffbayes.cli import main

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def inputs(tmp_path, monkeypatch, capsys):
    profile_path = tmp_path / 'private-profile-path.json'
    rules_path = tmp_path / 'private-rules-path.json'
    profile = json.loads((ROOT / 'config/leagues/example_2026.json').read_text())
    rules = json.loads((ROOT / 'examples/espn_settings_synthetic.json').read_text())
    monkeypatch.chdir(tmp_path)

    def check(*, raw_rules=None, extra_args=()):
        profile_path.write_text(json.dumps(profile))
        rules_path.write_text(json.dumps(rules) if raw_rules is None else raw_rules)
        status = main(
            [
                'check-league',
                '--profile',
                str(profile_path),
                '--rules',
                str(rules_path),
                *extra_args,
            ]
        )
        streams = capsys.readouterr()
        return status, streams.out + streams.err

    return profile, rules, check


def _items(rules):
    return rules['settings']['scoringSettings']['scoringItems']


def _stat(rules, stat_id):
    return next(item for item in _items(rules) if item['statId'] == stat_id)


def test_synthetic_comparison_is_read_only_and_offline(inputs, monkeypatch, tmp_path):
    profile, rules, check = inputs
    profile['league_name'] = 'synthetic-secret-profile-name'
    rules.update(
        id=9823377, name='synthetic-secret-league-name', token='synthetic-secret-token'
    )
    monkeypatch.setattr(
        socket.socket, 'connect', lambda *_: pytest.fail('network connection')
    )
    monkeypatch.setattr(
        socket.socket, 'connect_ex', lambda *_: pytest.fail('network connection')
    )
    monkeypatch.setattr(socket, 'getaddrinfo', lambda *_: pytest.fail('network lookup'))
    status, output = check()
    assert status == 0
    assert 'All supported fields match in the supplied files.' in output
    assert 'MATCH Season | profile=2026 | ESPN=2026' in output
    assert 'MATCH Teams | profile=12 | ESPN=12' in output
    assert 'MATCH Draft type | profile=snake | ESPN=snake' in output
    assert 'MATCH FLEX eligibility | profile=RB, TE, WR | ESPN=RB, TE, WR' in output
    assert (
        'MATCH Passing interceptions (20) | profile=missing (effective 0.0) | ESPN=0.0'
        in output
    )
    assert (
        'MATCH Lost fumbles (72) | profile=missing (effective 0.0) | ESPN=0.0' in output
    )
    assert 'MATCH Scoring stat (80) effective K | profile=3.0 | ESPN=3.0' in output
    assert 'MATCH Scoring stat (89) effective DST | profile=10.0 | ESPN=10.0' in output
    assert 'synthetic-secret' not in output and '9823377' not in output
    assert 'private-' not in output
    assert {file.name: file.read_text() for file in tmp_path.iterdir()} == {
        'private-profile-path.json': json.dumps(profile),
        'private-rules-path.json': json.dumps(rules),
    }


def test_reports_differences_on_both_sides(inputs):
    profile, rules, check = inputs
    rules['seasonId'] = 2025
    rules['settings']['size'] = 10
    rules['settings']['draftSettings']['type'] = 0
    counts = rules['settings']['rosterSettings']['lineupSlotCounts']
    counts.update({'2': 1, '20': 4, '21': 0})
    profile['flex_eligible'] = ['QB', 'RB']
    profile['scoring_items']['72'] = -1
    _stat(rules, 20)['points'] = -2
    _stat(rules, 72)['points'] = -2
    _stat(rules, 80)['pointsOverrides']['5'] = 2
    _stat(rules, 89)['pointsOverrides']['16'] = 7
    status, output = check()
    assert status == 1
    for difference in (
        'Season | profile=2026 | ESPN=2025',
        'Teams | profile=12 | ESPN=10',
        'RB | profile=2 | ESPN=1',
        'Bench | profile=6 | ESPN=4',
        'IR | profile=1 | ESPN=0',
        'FLEX eligibility | profile=QB, RB | ESPN=RB, TE, WR',
        'Passing interceptions (20) | profile=missing (effective 0.0) | ESPN=-2.0',
        'Lost fumbles (72) | profile=-1.0 | ESPN=-2.0',
        'Scoring stat (80) effective K | profile=3.0 | ESPN=2.0',
        'Scoring stat (89) effective DST | profile=10.0 | ESPN=7.0',
    ):
        assert f'DIFFERENCE {difference}' in output
    assert 'UNVERIFIED Draft type | profile=snake | ESPN=unsupported type' in output


def test_effective_overrides_follow_primary_position_ids(inputs):
    profile, rules, check = inputs
    profile['scoring_overrides'].update(
        {'QB': {'53': 0.0}, 'WR': {'53': 1.5}, 'TE': {'53': 1.0}, 'RB': {'53': 0.5}}
    )
    _stat(rules, 53)['pointsOverrides'] = {'1': 0, '3': 1.5, '4': 1}
    status, output = check()
    assert status == 0
    for pos, points in (('QB', '0.0'), ('WR', '1.5'), ('TE', '1.0')):
        assert (
            f'MATCH Scoring stat (53) effective {pos} | profile={points} | ESPN={points}'
            in output
        )
    assert (
        'MATCH Scoring stat (53) effective RB | profile=0.5 | ESPN=0.5 (base)' in output
    )
    del _stat(rules, 53)['pointsOverrides']['4']
    status, output = check()
    assert status == 1
    assert (
        'DIFFERENCE Scoring stat (53) effective TE | profile=1.0 | ESPN=0.5 (base)'
        in output
    )


def test_missing_never_matches_explicit_zero(inputs):
    profile, rules, check = inputs
    profile['ir_slots'] = 0
    profile['scoring_items']['20'] = 0
    del rules['settings']['rosterSettings']['lineupSlotCounts']['21']
    del _stat(rules, 20)['points']
    _items(rules).remove(_stat(rules, 72))
    status, output = check()
    assert status == 1
    assert 'UNVERIFIED IR | profile=0 | ESPN=missing' in output
    assert (
        'UNVERIFIED Passing interceptions (20) | profile=0.0 | ESPN=missing' in output
    )
    assert (
        'UNVERIFIED Lost fumbles (72) | profile=missing (effective 0.0) | ESPN=missing'
        in output
    )


def test_unknown_active_rules_and_duplicates_prevent_success(inputs):
    profile, rules, check = inputs
    lineup = rules['settings']['rosterSettings']['lineupSlotCounts']
    lineup['7'] = 0
    _items(rules).append({'statId': 555, 'points': 0})
    assert check()[0] == 0
    lineup['7'] = 1
    profile['scoring_items']['999'] = 1
    profile['bonuses'] = [
        {'stat_id': '3', 'scope': 'weekly', 'threshold': 300, 'points': 1}
    ]
    profile['expected_weekly_periods'] = {'123': [1]}
    _stat(rules, 555)['points'] = 1
    _stat(rules, 53)['weight'] = 2
    _stat(rules, 80)['pointsOverrides']['17'] = 3
    _items(rules).append(dict(_stat(rules, 4), points=6))
    _items(rules).append(dict(_stat(rules, 24)))
    rules['settings']['scoringSettings']['homeTeamBonus'] = 3
    status, output = check()
    assert status == 1
    for message in (
        'unsupported active slot',
        'unsupported active stat weights',
        'bonus rules',
        'unsupported stat with active or missing points',
        'unsupported rule fields',
        'unsupported override position',
        'unsupported scoring options',
    ):
        assert message in output
    assert output.count('repeats a stat ID') == 2
    assert 'MATCH Scoring stat (4) ' not in output
    assert 'MATCH Scoring stat (24) ' not in output


def test_empty_settings_are_unverified(inputs):
    _, rules, check = inputs
    rules.clear()
    status, output = check()
    assert status == 1
    for field in (
        'Season',
        'Teams',
        'Draft type',
        'QB',
        'Bench',
        'IR',
        'Lost fumbles (72)',
    ):
        assert f'UNVERIFIED {field} |' in output
    assert 'MATCH ' not in output


def test_comparison_keeps_profile_defaults_and_rejects_custom_active_slots(inputs):
    profile, rules, check = inputs
    del profile['roster_slots']['K']
    counts = rules['settings']['rosterSettings']['lineupSlotCounts']
    counts['17'] = 0
    status, output = check()
    assert status == 0
    assert 'MATCH K | profile=missing (effective 0) | ESPN=0' in output
    profile['roster_slots']['IR'] = 1
    profile['slot_eligibility'] = {
        'QB': ['QB'],
        'RB': ['RB'],
        'WR': ['WR'],
        'TE': ['TE'],
        'DST': ['DST'],
        'FLEX': ['RB', 'WR', 'TE'],
        'IR': ['QB'],
    }
    status, output = check()
    assert status == 1
    assert 'UNVERIFIED Profile has unsupported active lineup slots.' in output


@pytest.mark.parametrize(
    'raw',
    [
        '<html>synthetic-secret</html>',
        '{"private-key": 1, "private-key": 2}',
        '{"settings":{"size":true}}',
        '{"settings":{"rosterSettings":{"lineupSlotCounts":{"21":0.5}}}}',
        '{"settings":{"scoringSettings":{"scoringItems":[{"statId":20,"points":"secret"}]}}}',
        '{"settings":{"scoringSettings":{"scoringItems":[{"statId":20,"points":1e999}]}}}',
        '{"settings":{"scoringSettings":{"scoringItems":[{"statId":20,"pointsOverrides":null}]}}}',
        '{"settings":{"scoringSettings":{"scoringItems":false}}}',
        '{"seasonId": NaN}',
        '[]',
    ],
)
def test_invalid_rules_are_clean_errors(inputs, raw):
    _, _, check = inputs
    status, output = check(raw_rules=raw)
    assert status == 2
    assert output.startswith('Invalid input. ESPN')
    for forbidden in ('secret', 'private-', 'Traceback', 'MATCH '):
        assert forbidden not in output
    if 'private-key' in raw:
        assert 'duplicate object keys' in output


def test_missing_file_and_invalid_profile_do_not_echo_paths_or_field_values(
    inputs, capsys
):
    profile, _, check = inputs
    profile['roster_slots']['synthetic-private-slot'] = -1
    status, output = check()
    assert status == 2
    assert 'Profile fields are invalid' in output
    assert 'private-' not in output
    assert (
        main(
            [
                'check-league',
                '--profile',
                'synthetic-private-path',
                '--rules',
                'missing',
            ]
        )
        == 2
    )
    assert 'synthetic-private-path' not in capsys.readouterr().err
    assert (
        main(['check-league', '--profile', 'p', '--rules', 'r', '--private-path']) == 2
    )
    assert '--private-path' not in capsys.readouterr().err
