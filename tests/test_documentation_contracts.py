from __future__ import annotations

import json
import re
import shlex
import shutil
from pathlib import Path

import ffbayes.cli as cli

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = REPO_ROOT / 'docs'
CURRENT_DOCS = [
    REPO_ROOT / 'README.md',
    DOCS_DIR / 'README.md',
    DOCS_DIR / 'DEMO.md',
    DOCS_DIR / 'LAYPERSON_GUIDE.md',
    DOCS_DIR / 'TECHNICAL_DEEP_DIVE.md',
    DOCS_DIR / 'DASHBOARD_OPERATOR_GUIDE.md',
    DOCS_DIR / 'DATA_LINEAGE_AND_PATHS.md',
    DOCS_DIR / 'METRIC_REFERENCE.md',
    DOCS_DIR / 'OUTPUT_EXAMPLES.md',
    DOCS_DIR / 'DASHBOARD_FRONTEND_ARCHITECTURE.md',
    DOCS_DIR / 'EVALUATION_BASELINES.md',
    DOCS_DIR / 'LEAGUE_RULES_CHECK.md',
]


def _read(path: Path) -> str:
    return path.read_text(encoding='utf-8')


def _bash_commands(path: Path, prefix: str = 'ffbayes ') -> list[str]:
    commands: list[str] = []
    in_bash = False
    active = ''
    for raw in _read(path).splitlines():
        line = raw.strip()
        if line == '```bash':
            in_bash = True
            continue
        if in_bash and line == '```':
            if active:
                commands.append(active)
            active = ''
            in_bash = False
            continue
        if in_bash and line and not line.startswith('#'):
            active = f'{active} {line}'.strip() if active else line
            if active.endswith('\\'):
                active = active[:-1].rstrip()
            elif active:
                commands.append(active)
                active = ''
    return [command for command in commands if command.startswith(prefix)]


def test_docs_index_links_current_guides() -> None:
    text = _read(DOCS_DIR / 'README.md')
    for filename in [
        'DASHBOARD_OPERATOR_GUIDE.md',
        'DATA_LINEAGE_AND_PATHS.md',
        'METRIC_REFERENCE.md',
        'OUTPUT_EXAMPLES.md',
        'DASHBOARD_FRONTEND_ARCHITECTURE.md',
        'LEAGUE_RULES_CHECK.md',
    ]:
        assert filename in text


def test_operator_guide_has_shared_conventions() -> None:
    text = _read(DOCS_DIR / 'DASHBOARD_OPERATOR_GUIDE.md')
    for marker in [
        '## Preview and start a draft',
        '## First-time setup',
        '## Draft-day workflow',
        '## Resume offline or start with updated inputs',
        '## What the board checks before it opens',
        'runtime/runs/dashboard_2026',
    ]:
        assert marker in text


def test_current_docs_document_the_dashboard_and_generic_profiles() -> None:
    combined = '\n'.join(_read(path) for path in CURRENT_DOCS)
    assert combined.count('ffbayes dashboard --year 2026') >= 3
    assert 'example_2026.json' in combined
    assert '*.local.json' in combined
    # Guard against personal league names without publishing them in the tests.
    assert not re.search(r"\b[A-Z][a-z]+(?:['’]s [A-Z][a-z]+|-[A-Z][a-z]+ (?:Family|draft|league))\b", combined)
    assert 'runtime/runs/dashboard_2026' in combined
    assert 'loopback' in combined.lower()
    assert 'nflverse' in combined


def test_current_docs_do_not_advertise_legacy_board_commands() -> None:
    operator_surface = '\n'.join(
        _read(path)
        for path in [
            REPO_ROOT / 'README.md',
            DOCS_DIR / 'README.md',
            DOCS_DIR / 'DASHBOARD_OPERATOR_GUIDE.md',
        ]
    )
    for term in [
        'ffbayes pre-draft',
        'ffbayes stage-dashboard',
        'ffbayes draft-strategy',
        'dashboard/index.html',
        '--stage-pages',
    ]:
        assert term not in operator_surface


def test_documented_ffbayes_commands_match_the_public_cli() -> None:
    public_commands = {spec.name for spec in cli.COMMANDS}
    documented = set()
    for path in CURRENT_DOCS:
        for command in _bash_commands(path):
            tokens = shlex.split(command)
            assert tokens[0] == 'ffbayes'
            assert tokens[1] in public_commands
            documented.add(tokens[1])
            if tokens[1] == 'dashboard':
                if tokens[2:] == ['--demo']:
                    continue
                assert '--year' in tokens
                assert tokens[tokens.index('--year') + 1] == '2026'
            if tokens[1] == 'check-league':
                assert tokens[2:] == [
                    '--profile', 'config/leagues/example_2026.json',
                    '--rules', 'examples/espn_settings_synthetic.json',
                ]

    assert documented == public_commands == {'dashboard', 'check-league'}
    help_text = cli.build_parser().format_help()
    assert 'ffbayes dashboard --year 2026' in help_text
    assert 'ffbayes check-league --help' in help_text
    assert 'pre-draft' not in help_text


def test_metric_reference_defines_current_model_labels() -> None:
    text = _read(DOCS_DIR / 'METRIC_REFERENCE.md')
    for label in [
        'Scoring',
        'Roster demand and replacement',
        'VOR',
        'Scarcity',
        'ADP timing',
        'draft_now',
        'slot_required',
        'board_priority',
    ]:
        assert label in text
    assert 'does not mean a measured zero relationship' in text


def test_output_example_records_stable_ids_and_provenance() -> None:
    text = _read(DOCS_DIR / 'OUTPUT_EXAMPLES.md')
    for marker in [
        '"schema_version": "draft_2026_v1"',
        '"espn_id"',
        '"runtime_state"',
        '"state_sha256"',
        '"source_manifests"',
        '"players_sha256"',
        '"inputs_sha256"',
    ]:
        assert marker in text


def test_current_docs_do_not_contain_private_workflow_or_stale_trust_language() -> None:
    combined = '\n'.join(_read(path) for path in CURRENT_DOCS)
    assert 'public GitHub' not in combined
    assert 'unpushed worktree' not in combined
    assert 'Trust boundary:' not in combined


def test_profile_commands_use_the_copy_from_setup() -> None:
    guide = DOCS_DIR / 'DASHBOARD_OPERATOR_GUIDE.md'
    assert _bash_commands(REPO_ROOT / 'README.md', '') == [
        'python -m pip install .', 'ffbayes dashboard --demo',
    ]
    profiles = []
    for command in _bash_commands(guide, 'ffbayes dashboard'):
        args = shlex.split(command)
        assert args[args.index('--project-root') + 1] == '.'
        if '--profile' in args:
            profiles.append(args[args.index('--profile') + 1])
    assert profiles and set(profiles) == {'config/leagues/my-league.local.json'}
    assert 'config/leagues/my-league.local.json' in _read(guide).partition('## First-time setup')[2]


def test_documentation_uses_portable_paths() -> None:
    for path in DOCS_DIR.rglob('*.md'):
        assert not re.search(r'(?:/Users/|/home/|[A-Za-z]:\\Users\\)[^/\\\s]+', _read(path)), path


def test_baseline_example_runs_inside_the_project(tmp_path, monkeypatch) -> None:
    from ffbayes.evaluation.baselines import main

    root = tmp_path / 'project'
    (root / 'examples').mkdir(parents=True)
    sample = Path('examples/evaluation_synthetic.json')
    shutil.copyfile(REPO_ROOT / sample, root / sample)
    monkeypatch.chdir(root)
    commands = _bash_commands(
        DOCS_DIR / 'EVALUATION_BASELINES.md', 'PYTHONPATH=src python -m ffbayes.evaluation.baselines '
    )
    assert len(commands) == 2
    (synthetic,) = (shlex.split(cmd) for cmd in commands if '--synthetic' in cmd)
    assert main(synthetic[synthetic.index('--input'):]) == 0
    assert not (tmp_path / 'runtime').exists()
    report = json.loads((root / 'runtime/evaluation/synthetic.result.json').read_text())
    assert report['manifest']['temporal_status'] == 'synthetic_unverified'
    assert report['manifest']['metric_scope'] == 'projected_utility_only'
    assert len(report['simulations']) == 5
    for command in commands:
        args = shlex.split(command)
        for flag in ('--input', '--output'):
            path = Path(args[args.index(flag) + 1])
            assert path.resolve().is_relative_to(root)


def test_demo_guide_matches_the_public_board():
    guide = _read(DOCS_DIR / 'DEMO.md')
    for marker in ('Ari Vale', 'Bo Birch', 'Wes North', 'Taken', 'Mine',
                   'Save private snapshot', 'Ctrl+C', 'pick 19'):
        assert marker in guide
    for image in ('desktop.png', 'phone.png'):
        assert f'(demo/{image})' in guide
        assert (DOCS_DIR / 'demo' / image).read_bytes().startswith(b'\x89PNG')
    methods = _read(DOCS_DIR / 'METRIC_REFERENCE.md')
    for label in ('Back-to-back picks', 'Your last turn', 'No later pick',
                  'Draft complete', '35%', 'Output map'):
        assert label in methods


def test_walkthrough_links_resolve_on_github_and_pages():
    for page in [REPO_ROOT / 'README.md', DOCS_DIR / 'README.md', DOCS_DIR / 'DEMO.md',
                 DOCS_DIR / 'DASHBOARD_OPERATOR_GUIDE.md', DOCS_DIR / 'METRIC_REFERENCE.md']:
        for link in re.findall(r'\]\(([^)]+)\)', _read(page)):
            if link.startswith('https://'):
                continue
            path, _, anchor = link.partition('#')
            assert not path.endswith('README.md'), 'Pages serves README indexes at directory URLs'
            target = (page.parent / path).resolve() if path else page
            if target.is_dir():
                target /= 'README.md'
            assert target.is_relative_to(REPO_ROOT) and target.is_file(), (page, link)
            if anchor:
                headings = re.findall(r'^#+ (.+)$', _read(target), re.MULTILINE)
                assert anchor in {re.sub(r'[^\w -]', '', h.lower()).replace(' ', '-') for h in headings}, link
