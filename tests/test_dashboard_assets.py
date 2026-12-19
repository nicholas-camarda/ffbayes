"""Live page assembly, package integrity and replay identity."""

import shutil

import pytest

from ffbayes.draft_2026 import browser_assets, dashboard_app, pipeline


@pytest.mark.parametrize('demo', [False, True])
def test_inline_page_from_unrelated_directory(tmp_path, monkeypatch, demo):
    monkeypatch.chdir(tmp_path)
    (tmp_path / 'dashboard.js').write_text('wrong source')
    page = dashboard_app._dashboard_html(2027, demo=demo)
    assert '2027 Draft War Room' in page
    assert ('Synthetic demo · Ctrl+C' in page) == demo
    assert f'const demo={str(demo).lower()};' in page
    assert 'wrong source' not in page
    assert '<script src' not in page and '<link' not in page
    assert '__SEASON__' not in page and '__DEMO' not in page
    for name in browser_assets.INCLUDES:
        source = (pipeline.PACKAGE / 'draft_2026/browser' / name).read_text(encoding='utf-8')
        assert page.count(source.replace('__SEASON__', '2027').replace('__DEMO__', str(demo).lower())) == 1


@pytest.mark.parametrize('name', browser_assets.ASSETS)
def test_incomplete_install_fails_before_serving(tmp_path, monkeypatch, name):
    root = tmp_path / 'browser'
    shutil.copytree(pipeline.PACKAGE / 'draft_2026/browser', root)
    monkeypatch.setattr(browser_assets, 'files', lambda package: tmp_path)
    (root / name).unlink()
    with pytest.raises(FileNotFoundError, match=name):
        dashboard_app._dashboard_html()
    (root / name).write_bytes(b'')
    with pytest.raises(ValueError, match=name):
        dashboard_app._dashboard_html()


@pytest.mark.parametrize('count', [0, 2])
def test_missing_or_duplicate_script_include(count):
    assets = browser_assets.load_assets()
    marker = b'{{dashboard.js}}'
    assets['dashboard.html'] = assets['dashboard.html'].replace(marker, marker * count)
    with pytest.raises(ValueError, match='dashboard.js'):
        browser_assets.render_dashboard(assets=assets)


def test_each_browser_source_affects_checkout_and_installed_identity(tmp_path, monkeypatch):
    assets = browser_assets.load_assets()
    checkout = pipeline._git_revision(tmp_path, require_clean=True, browser_assets=assets)
    assert checkout == pipeline._git_revision(tmp_path, require_clean=True)
    installed = tmp_path / 'site-packages/ffbayes'
    shutil.copytree(pipeline.PACKAGE, installed)
    with monkeypatch.context() as wheel:
        wheel.setattr(pipeline, 'PACKAGE', installed)
        original = pipeline._git_revision(tmp_path)
        assert original.startswith('sha256:')
    for name, data in assets.items():
        modified = {**assets, name: data + b' '}
        with pytest.raises(pipeline.OutputProvenanceError, match='restore'):
            pipeline._git_revision(tmp_path, require_clean=True, browser_assets=modified)
        with monkeypatch.context() as wheel:
            wheel.setattr(pipeline, 'PACKAGE', installed)
            assert pipeline._git_revision(tmp_path, browser_assets=modified) != original
            assert pipeline._git_revision(tmp_path, browser_assets=assets) == original
