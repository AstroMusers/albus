import os
from pathlib import Path
import subprocess
import sys

from astropy.io import fits
import pytest

from paths import get_data_path, get_repository_path, get_visuals_path


def test_repository_paths_use_configured_root(monkeypatch, tmp_path):
    monkeypatch.setenv("ALBUS_PATH", str(tmp_path))
    assert get_repository_path() == tmp_path
    assert get_data_path() == tmp_path / "data"
    assert get_visuals_path() == tmp_path / "visuals"


def test_repository_path_defaults_to_checkout(monkeypatch):
    monkeypatch.delenv("ALBUS_PATH", raising=False)
    assert get_repository_path() == Path(__file__).resolve().parents[1]


def test_repository_path_repairs_blank_environment_value(monkeypatch):
    monkeypatch.setenv("ALBUS_PATH", " ")
    default_path = Path(__file__).resolve().parents[1]

    assert get_repository_path() == default_path
    assert os.environ["ALBUS_PATH"] == str(default_path)


@pytest.mark.parametrize('explicit', [False, True])
@pytest.mark.parametrize('verbosity', ['0', '1'])
def test_catalog_inspection_uses_configured_input(tmp_path, monkeypatch, explicit, verbosity):
    data_directory = tmp_path / 'data'
    data_directory.mkdir()
    catalog_path = (tmp_path / 'chosen.fits' if explicit else data_directory / 'gaiaedr3_wd_main.fits')
    table = fits.BinTableHDU.from_columns([fits.Column(name='SOURCE_ID', format='K', array=[1, 2])])
    fits.HDUList([fits.PrimaryHDU(), table]).writeto(catalog_path)
    before = catalog_path.read_bytes()
    monkeypatch.setenv('ALBUS_PATH', str(tmp_path))
    monkeypatch.setenv('TDPY_VERBOSITY', verbosity)
    script = Path(__file__).resolve().parents[1] / 'updatedata.py'
    command = [sys.executable, str(script)]
    if explicit:
        command.extend(['--input-fits', str(catalog_path)])
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    if verbosity == '1':
        assert result.stdout == f"Reading from {catalog_path}...\n['SOURCE_ID']\n"
    else:
        assert result.stdout == ''
    assert catalog_path.read_bytes() == before


def test_catalog_inspection_import_does_not_read_input(tmp_path, monkeypatch):
    monkeypatch.setenv('ALBUS_PATH', str(tmp_path))
    result = subprocess.run([sys.executable, '-c', 'import updatedata'], cwd=tmp_path,
                            capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert result.stdout == ''
    assert not (tmp_path / 'data').exists()


def test_catalog_inspection_missing_explicit_input_fails(tmp_path, monkeypatch):
    monkeypatch.setenv('ALBUS_PATH', str(tmp_path))
    missing = tmp_path / 'missing.fits'
    script = Path(__file__).resolve().parents[1] / 'updatedata.py'
    result = subprocess.run([sys.executable, str(script), '--input-fits', str(missing)],
                            cwd=tmp_path, capture_output=True, text=True, check=False)
    assert result.returncode != 0
    assert 'FileNotFoundError' in result.stderr
    assert str(missing) in result.stderr
    assert not (tmp_path / 'data').exists()