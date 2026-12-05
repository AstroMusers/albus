"""Behavioral comparisons for the analysis routines shared with Miletos."""

import sys
import ast
from pathlib import Path
import importlib
import pickle
from unittest.mock import Mock

from miletos.light_curve import LightCurve
import numpy as np
import pytest
from tdpy.verbosity import print

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from BLSFit import BLSfit


def test_archived_bls_script_uses_shared_binning_with_real_import(tmp_path, monkeypatch):
    import runpy
    from types import ModuleType, SimpleNamespace
    from astropy import units
    import astropy.timeseries
    import matplotlib.pyplot as plt
    import pandas as pd
    import miletos.box_least_squares as box_search
    import tdpy.numerics as numerics

    class Curve:
        def __init__(self, time=None, flux=None):
            self.time = np.arange(120.) if time is None else time
            self.flux = np.ones(120) * units.dimensionless_unscaled if flux is None else flux
            self.flux_err = np.ones(120) * units.dimensionless_unscaled

        def remove_nans(self):
            return self

        def flatten(self, **kwargs):
            return self

        def remove_outliers(self):
            return self

        def __getitem__(self, key):
            return getattr(self, key)

        def fold(self, **kwargs):
            return SimpleNamespace(scatter=lambda: plt.plot([0., 1.], [1., 1.]))

    lightkurve = ModuleType('lightkurve')
    lightkurve.search_lightcurve = lambda *args, **kwargs: SimpleNamespace(download_all=lambda: [Curve()])
    lightkurve.LightCurveCollection = lambda curves: SimpleNamespace(stitch=lambda: curves[0])
    lightkurve.LightCurve = Curve
    monkeypatch.setitem(sys.modules, 'lightkurve', lightkurve)
    periods = np.geomspace(1., 10., 2048) * units.day
    powers = np.ones(2048) * units.dimensionless_unscaled
    powers[500] = 4.0 * units.dimensionless_unscaled
    results = SimpleNamespace(period=periods, power=powers,
                              transit_time=np.full(2048, 0.4) * units.day,
                              duration=np.full(2048, 0.1) * units.day)
    monkeypatch.setattr(astropy.timeseries, 'BoxLeastSquares', lambda *args: SimpleNamespace(power=lambda *args: results))
    shared = Mock(wraps=box_search.binned_iqr_periodogram)
    monkeypatch.setattr(box_search, 'binned_iqr_periodogram', shared)
    nearest = Mock(wraps=numerics.find_nearest_index)
    monkeypatch.setattr(numerics, 'find_nearest_index', nearest)
    monkeypatch.setattr(plt, 'savefig', lambda *args, **kwargs: None)
    monkeypatch.chdir(tmp_path)
    print(f'Writing to {tmp_path / "tess_targets.csv"}...')
    pd.DataFrame({'Target ID': []}).to_csv(tmp_path / 'tess_targets.csv', index=False)
    print(f'Writing to {tmp_path / "candidates3.csv"}...')
    pd.DataFrame({'Target ID': []}).to_csv(tmp_path / 'candidates3.csv', index=False)
    script = Path(__file__).resolve().parents[1] / 'oldscripts' / 'blsfit.py'

    print(f'Reading from {script}...')
    namespace = runpy.run_path(str(script))
    namespace['BLSfit']('synthetic')

    shared.assert_called_once()
    assert shared.call_args.kwargs == {'skip_empty': False}
    expected = box_search.binned_iqr_periodogram(*shared.call_args.args, skip_empty=False)
    assert all(len(values) == 64 for values in expected)
    nearest.assert_called_once()
    np.testing.assert_array_equal(nearest.call_args.args[0], expected[0])
    assert nearest.call_args.args[1] == periods[500].value
    assert (tmp_path / 'blsfit3.csv').is_file()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('container', ['array', 'masked', 'quantity'])
def test_archived_bls_preserves_separate_flux_and_error_medians(dtype, container):
    from types import SimpleNamespace
    from astropy import units as u
    from tdpy.numerics import normalize_by_median

    source = Path(__file__).resolve().parents[1] / 'oldscripts' / 'blsfit.py'
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    assignments = [node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                   and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name)
                   and node.value.func.id == 'normalize_by_median']
    assert len(assignments) == 2
    assignments.sort(key=lambda node: node.lineno)
    flux = np.array([10., 20., 60., 100.], dtype=dtype)
    error = np.array([1., 2., 4., 8.], dtype=dtype)
    if container == 'masked':
        flux = np.ma.array(flux, mask=[False, True, False, False])
        error = np.ma.array(error, mask=[False, False, True, False])
    elif container == 'quantity':
        flux, error = flux * u.electron / u.s, error * u.electron / u.s
    originals = flux.copy(), error.copy()
    expected_flux = flux / np.median(flux)
    expected_error = error / np.median(error)
    curve = SimpleNamespace(flux=flux, flux_err=error)
    shared = Mock(wraps=normalize_by_median)
    namespace = {'lc_single': curve, 'normalize_by_median': shared}
    exec(compile(ast.Module(body=assignments, type_ignores=[]), str(source), 'exec'), namespace)

    for actual, expected in ((curve.flux, expected_flux), (curve.flux_err, expected_error)):
        np.testing.assert_equal(actual, expected)
        np.testing.assert_array_equal(np.ma.getmaskarray(actual), np.ma.getmaskarray(expected))
        assert type(actual) is type(expected) and actual.dtype == expected.dtype
    assert shared.call_count == 2
    assert shared.call_args_list[0].args[0] is flux
    assert shared.call_args_list[1].args[0] is error
    np.testing.assert_equal(flux, originals[0])
    np.testing.assert_equal(error, originals[1])


@pytest.mark.parametrize('dtype', [np.float32, np.float64, np.int32])
@pytest.mark.parametrize('kind', ['array', 'list', 'masked'])
@pytest.mark.parametrize('target', [1.0, 1.5, np.nan])
def test_archived_bls_nearest_value_preserves_original_selection(dtype, kind, target):
    from tdpy.numerics import find_nearest_index

    source = Path(__file__).resolve().parents[1] / 'oldscripts' / 'blsfit.py'
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text())
    function = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
                    and node.name == 'find_nearest')
    shared = Mock(wraps=find_nearest_index)
    namespace = {'np': np, 'find_nearest_index': shared}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), 'exec'), namespace)
    values = np.array([0, 1, 2, 2], dtype=dtype)
    if kind == 'list':
        values = values.tolist()
    elif kind == 'masked':
        values = np.ma.array(values, mask=[False, True, False, False])
    array = np.asarray(values)
    expected = array[(np.abs(array - target)).argmin()]

    actual = namespace['find_nearest'](values, target)

    np.testing.assert_equal(actual, expected)
    assert type(actual) is type(expected)
    shared.assert_called_once()
    np.testing.assert_array_equal(shared.call_args.args[0], array)
    np.testing.assert_equal(shared.call_args.args[1], target)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_legacy_tess_cadence_uses_shared_day_length(dtype):
    from tdpy.astro import seconds_per_day

    source = Path(__file__).resolve().parents[1] / 'oldscripts/injection.py'
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    imports = [node for node in tree.body if isinstance(node, ast.ImportFrom)
               and node.module == 'tdpy.astro' and any(alias.name == 'seconds_per_day' for alias in node.names)]
    assignment = next(node for node in tree.body if isinstance(node, ast.Assign)
                      and any(isinstance(target, ast.Name) and target.id == 'tess_time' for target in node.targets))
    namespace = {'np': np}
    exec(compile(ast.Module(body=imports, type_ignores=[]), str(source), 'exec'), namespace)
    assert namespace['seconds_per_day'] is seconds_per_day
    shared = Mock(wraps=seconds_per_day)
    time = np.linspace(0., 0.1, 21, dtype=dtype)  # [day]
    flux = np.linspace(0.9, 1., 21, dtype=dtype)
    original_time, original_flux = time.copy(), flux.copy()
    namespace.update(seconds_per_day=shared, time=time)
    exec(compile(ast.Module(body=[assignment], type_ignores=[]), str(source), 'exec'), namespace)
    expected = np.arange(0, time[-1], 120 / (24 * 3600))
    np.testing.assert_array_equal(namespace['tess_time'], expected)
    np.testing.assert_array_equal(np.interp(namespace['tess_time'], time, flux), np.interp(expected, time, flux))
    assert namespace['tess_time'].dtype == expected.dtype
    np.testing.assert_array_equal(time, original_time)
    np.testing.assert_array_equal(flux, original_flux)
    shared.assert_called_once_with()


def test_legacy_tess_cadence_script_imports_shared_day_length(monkeypatch):
    import runpy
    import matplotlib.pyplot as plt
    from miletos._compat import load_batman
    import tdpy.astro as astro

    load_batman()
    source = Path(__file__).resolve().parents[1] / 'oldscripts/injection.py'
    shared = Mock(wraps=astro.seconds_per_day)
    monkeypatch.setattr(astro, 'seconds_per_day', shared)
    show = Mock()
    monkeypatch.setattr(plt, 'show', show)
    existing_figures = set(plt.get_fignums())
    try:
        result = runpy.run_path(str(source))
        expected = np.arange(0, result['time'][-1], 120 / (24 * 3600))
        np.testing.assert_array_equal(result['tess_time'], expected)
        np.testing.assert_array_equal(result['tess_flux'], np.interp(expected, result['time'], result['flux']))
        shared.assert_called_once_with()
        show.assert_called_once_with()
    finally:
        for number in set(plt.get_fignums()) - existing_figures:
            plt.close(number)


@pytest.mark.parametrize('dtype', [np.float32, np.float64, np.int32])
def test_legacy_period_prefactor_uses_shared_day_length(dtype):
    from tdpy.astro import seconds_per_day
    from tdpy.dynamics import angular_frequency_from_period

    source = Path(__file__).resolve().parents[1] / 'oldscripts/old_main_inject.py'
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    imports = [node for node in tree.body if isinstance(node, ast.ImportFrom)
               and node.module in ('tdpy.astro', 'tdpy.dynamics')
               and any(alias.name in ('seconds_per_day', 'angular_frequency_from_period') for alias in node.names)]
    assignment = next(node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                      and any(isinstance(target, ast.Name) and target.id == 'K' for target in node.targets))
    namespace = {'np': np, 'G': 6.67e-11, 'rho': dtype(5500)}  # [m^3 kg^-1 s^-2], [kg m^-3]
    exec(compile(ast.Module(body=imports, type_ignores=[]), str(source), 'exec'), namespace)
    assert namespace['seconds_per_day'] is seconds_per_day
    shared = Mock(wraps=seconds_per_day)
    namespace['seconds_per_day'] = shared
    assert namespace['angular_frequency_from_period'] is angular_frequency_from_period
    frequency = Mock(wraps=angular_frequency_from_period)
    namespace['angular_frequency_from_period'] = frequency
    exec(compile(ast.Module(body=[assignment], type_ignores=[]), str(source), 'exec'), namespace)
    expected = (2 * np.pi / (24 * 3600)) * np.sqrt((1.5 * np.pi) / (namespace['G'] * namespace['rho']))
    np.testing.assert_equal(namespace['K'], expected)
    assert type(namespace['K']) is type(expected)
    assert np.asarray(namespace['K']).dtype == np.asarray(expected).dtype
    shared.assert_called_once_with()
    frequency.assert_called_once_with(86400.0)


@pytest.mark.parametrize('legacy_module,legacy_name,shared_module,shared_name', [
    ('BLSFit', 'BLSResults', 'box_least_squares', 'lightkurve_bls_results'),
    ('BLSFit', 'FoldedLC', 'box_least_squares', 'fold_lightkurve'),
    ('preprocess', 'preprocess', 'photometry', 'preprocess_tess_lightkurve'),
    ('BLStests', 'test_period', 'transit_metrics', 'period_at_max_power'),
    ('BLStests', 'test_duration', 'transit_metrics', 'duration_at_max_power'),
    ('BLStests', 'test_depth', 'transit_metrics', 'transit_depth'),
    ('BLStests', 'test_v_shape', 'transit_metrics', 'transit_v_shape'),
    ('BLStests', 'test_snr', 'transit_metrics', 'transit_snr'),
    ('BLStests', 'test_out_of_transit_variability', 'transit_metrics', 'out_of_transit_variability'),
    ('BLStests', 'transit_depth_quantile_phase', 'transit_metrics', 'transit_depth_quantile_phase'),
    ('BLStests', '_sigma_clip', 'transit_metrics', '_sigma_clip'),
    ('BLStests', '_wrap_centered_phase', 'transit_metrics', '_wrap_centered_phase'),
    ('BLStests', 'create_transit_mask_manual', 'transit_search', 'transit_mask'),
    ('injections', 'calc_a', 'simulation', 'semimajor_axis_from_period'),
    ('injections', 'albus_gravitational_constant', 'simulation', 'albus_gravitational_constant'),
    ('injections', 'albus_planet_density', 'simulation', 'albus_planet_density'),
    ('injections', 'albus_roche_scale', 'simulation', 'albus_roche_scale'),
    ('injections', 'albus_solar_mass_kg', 'simulation', 'albus_solar_mass_kg'),
    ('injections', 'albus_stellar_density_kg_m3', 'simulation', 'albus_stellar_density_kg_m3'),
    ('injections', 'solar_radius_m', 'simulation', 'solar_radius_m'),
    ('injections', 'spherical_radius_error_from_mass', 'simulation', 'spherical_radius_error_from_mass'),
    ('injections', 'spherical_radius_from_mass_density', 'simulation', 'spherical_radius_from_mass_density'),
    ('injections', 'orbital_period_from_mass_kg', 'simulation', 'orbital_period_from_mass_kg'),
    ('injections', 'minimum_transit_inclination', 'simulation', 'minimum_transit_inclination'),
    ('injections', 'generate_lightcurve', 'simulation', 'generate_batman_light_curve'),
    ('injections', 'inject_transit', 'simulation', 'inject_batman_transit'),
    ('injection_sampling', 'sample_power_law', 'simulation', 'sample_power_law'),
    ('injection_sampling', '_log_bound_ratio', 'simulation', '_log_bound_ratio'),
    ('injection_sampling', '_stable_power_quantile', 'simulation', '_stable_power_quantile'),
])
def test_legacy_analysis_names_are_shared_imports_and_remain_picklable(
    legacy_module, legacy_name, shared_module, shared_name,
):
    legacy = getattr(importlib.import_module(legacy_module), legacy_name)
    shared = getattr(importlib.import_module(f'miletos.{shared_module}'), shared_name)
    assert legacy is shared
    assert pickle.loads(pickle.dumps(legacy)) is shared


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_sample_bls_report_uses_shared_rounded_au(dtype):
    from tdpy.astro import rounded_astronomical_unit_m

    source = Path(__file__).resolve().parents[1] / 'sampleBLS.py'
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    imports = [node for node in tree.body if isinstance(node, ast.ImportFrom)
               and any(isinstance(item, ast.ImportFrom) and item.module == 'tdpy.astro'
                       and any(alias.name == 'rounded_astronomical_unit_m' for alias in item.names)
                       for item in [node])]
    statement = next(node for node in tree.body if isinstance(node, ast.Expr)
                     and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name)
                     and node.value.func.id == 'print' and isinstance(node.value.args[0], ast.JoinedStr)
                     and any(isinstance(part, ast.Constant) and 'solar radii' in str(part.value)
                             for part in node.value.args[0].values))
    output = Mock()
    namespace = {'print': output, 'r_s': dtype(7e6), 'e_r_s': dtype(1e5), 'SOLAR_RADIUS_M': 6.957e8,
                 'r_p': 1, 'a': dtype(2.3e9), 'period': dtype(3.2), 'inc': 90}
    exec(compile(ast.Module(body=imports, type_ignores=[]), str(source), 'exec'), namespace)
    assert namespace['rounded_astronomical_unit_m'] is rounded_astronomical_unit_m
    shared = Mock(wraps=rounded_astronomical_unit_m)
    namespace['rounded_astronomical_unit_m'] = shared
    exec(compile(ast.Module(body=[statement], type_ignores=[]), str(source), 'exec'), namespace)
    expected = (f"r_s: {namespace['r_s']/namespace['SOLAR_RADIUS_M']} solar radii, "
                f"e_r_s: {namespace['e_r_s']/namespace['SOLAR_RADIUS_M']}, r_p: 1 r_e, "
                f"a: {namespace['a']/1.496e11} au, period: {namespace['period']}, inc: 90")
    output.assert_called_once_with(expected)
    shared.assert_called_once_with()


def test_sample_bls_rounded_au_uses_tdpy():
    import subprocess

    source = Path(__file__).resolve().parents[1] / 'sampleBLS.py'
    code = '''
import ast, sys
from pathlib import Path
import tdpy.astro
assert callable(tdpy.astro.rounded_astronomical_unit_m)
source = Path(sys.argv[1])
print(f'Reading from {source}...')
tree = ast.parse(source.read_text())
imports = [node for node in tree.body if isinstance(node, ast.ImportFrom)
           and any(isinstance(item, ast.ImportFrom) and item.module == 'tdpy.astro'
                   and any(alias.name == 'rounded_astronomical_unit_m' for alias in item.names)
                   for item in [node])]
namespace = {}
exec(compile(ast.Module(body=imports, type_ignores=[]), str(source), 'exec'), namespace)
assert namespace['rounded_astronomical_unit_m']() == 1.496e11
assert type(namespace['rounded_astronomical_unit_m']()) is float
'''
    result = subprocess.run([sys.executable, '-c', code, str(source)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize('filename', ['main.py', 'main_parallel.py', 'sampleBLS.py', 'oldscripts/old_main_inject.py'])
@pytest.mark.parametrize('radius', [0.5, np.nextafter(2.5, 0.0), 2.5, 5.0])
def test_injection_density_assignments_share_original_prescription(filename, radius):
    source = Path(__file__).resolve().parents[1] / filename
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    imports = next(node for node in tree.body if isinstance(node, ast.ImportFrom) and node.module == 'injections')
    assignment = next(node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                      and any(isinstance(target, ast.Name) and target.id == 'rho' for target in node.targets))
    namespace = {'r_p': radius}
    exec(compile(ast.Module(body=[imports], type_ignores=[]), str(source), 'exec'), namespace)
    shared = Mock(wraps=namespace['albus_planet_density'])
    namespace['albus_planet_density'] = shared
    exec(compile(ast.Module(body=[assignment], type_ignores=[]), str(source), 'exec'), namespace)
    expected = 1186 * radius**0.4483 if radius < 2.5 else 2296 * radius**-1.413
    assert namespace['rho'] == expected
    assert type(namespace['rho']) is type(expected)
    shared.assert_called_once_with(radius)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('scalar', [False, True])
def test_historical_injection_inclination_preserves_clipping_and_spacing(dtype, scalar):
    from tdpy.exoplanet import inclination_from_cosine

    source = Path(__file__).resolve().parents[1] / 'oldscripts/old_main_inject.py'
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    imports = [node for node in tree.body if isinstance(node, ast.ImportFrom)
               and node.module == 'tdpy.exoplanet']
    names = {'x', 'inc_min', 'inc'}
    assignments = [node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                   and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                   and node.targets[0].id in names]
    assert {node.targets[0].id for node in assignments} == names
    radius = dtype(.5)
    axis = np.array([.1, .51, 1., 10., -1., np.inf, np.nan], dtype=dtype)
    if scalar:
        axis = axis[2]
    original = axis.copy()
    namespace = {'np': np, 'r_p': radius, 'a': axis, 'k': 7, 'res': 20}
    exec(compile(ast.Module(body=imports, type_ignores=[]), str(source), 'exec'), namespace)
    assert namespace['inclination_from_cosine'] is inclination_from_cosine
    shared = Mock(wraps=inclination_from_cosine)
    namespace['inclination_from_cosine'] = shared
    exec(compile(ast.Module(body=assignments, type_ignores=[]), str(source), 'exec'), namespace)

    clipped = np.clip((0.01 + radius) / axis, -1.0, 1.0)
    expected_minimum = np.degrees(np.arccos(clipped))
    expected_inclination = 90 - (7 * (90 - expected_minimum) / 20)
    np.testing.assert_equal(namespace['x'], clipped)
    np.testing.assert_equal(namespace['inc_min'], expected_minimum)
    np.testing.assert_equal(namespace['inc'], expected_inclination)
    assert type(namespace['inc']) is type(expected_inclination)
    np.testing.assert_equal(axis, original)
    np.testing.assert_equal(shared.call_args.args[0], clipped)
    assert shared.call_args.kwargs == {'degrees_ufunc': True}
    shared.assert_called_once()


def test_historical_injection_preserves_solar_radius_arguments():
    from types import SimpleNamespace

    source = Path(__file__).resolve().parents[1] / 'oldscripts/old_main_inject.py'
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    imports = next(node for node in tree.body if isinstance(node, ast.ImportFrom) and node.module == 'injections')
    expression = next(node for node in ast.walk(tree) if isinstance(node, ast.Call)
                      and isinstance(node.func, ast.Name) and node.func.id == 'inject_transit')
    radius = 6.5e6  # [m]
    axis = 2.3e9  # [m]
    namespace = {'tic_id': 123, 'lc': {'time': SimpleNamespace(value=np.array([0., 1.]))},
                 'r_s': radius, 'a': axis, 'massH': 0.6, 'r_p': 1.0,
                 'real_period': 2.0, 'inc': 90.0, 'ID': '001'}
    exec(compile(ast.Module(body=[imports], type_ignores=[]), str(source), 'exec'), namespace)
    solar_radius = Mock(wraps=namespace['solar_radius_m'])
    injection = Mock()
    namespace.update(solar_radius_m=solar_radius, inject_transit=injection)
    statement = ast.fix_missing_locations(ast.Module(body=[ast.Expr(value=expression)], type_ignores=[]))
    exec(compile(statement, str(source), 'exec'), namespace)
    assert injection.call_args.kwargs['radius_star'] == radius / 6.957e8
    assert injection.call_args.kwargs['a'] == axis / (radius / 6.957e8)
    assert solar_radius.call_count == 2


@pytest.mark.parametrize(('axis', 'inclination', 'radius'), [
    (2.3e9, 87., 0.01), (np.float32(1e9), np.float32(80.), np.float32(0.02)),
])
def test_legacy_injection_projected_separation_preserves_original_arithmetic(axis, inclination, radius):
    source = Path(__file__).resolve().parents[1] / 'oldscripts/injection.py'
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    imports = [node for node in tree.body if isinstance(node, ast.ImportFrom)
               and node.module == 'miletos.simulation']
    assignment = next(node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                      and any(isinstance(target, ast.Name) and target.id == 'b' for target in node.targets))
    namespace = {'np': np, 'a': axis, 'inclination': inclination, 'radius_star': radius}
    exec(compile(ast.Module(body=imports, type_ignores=[]), str(source), 'exec'), namespace)
    shared = Mock(wraps=namespace['projected_separation_in_radius_units'])
    namespace['projected_separation_in_radius_units'] = shared
    exec(compile(ast.Module(body=[assignment], type_ignores=[]), str(source), 'exec'), namespace)
    expected = axis * np.cos(np.radians(inclination)) / radius
    assert namespace['b'] == expected
    assert type(namespace['b']) is type(expected)
    shared.assert_called_once_with(axis, np.cos(np.radians(inclination)), radius)


@pytest.mark.parametrize('dtype', [float, np.float32, np.float64])
@pytest.mark.parametrize('inclination', [0., 90.])
def test_legacy_injection_reuses_nominal_solar_radius(dtype, inclination):
    from types import SimpleNamespace
    from miletos.simulation import solar_radius_m
    from tdpy.angles import unit_circle_ordinate

    source = Path(__file__).resolve().parents[1] / 'oldscripts/injection.py'
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    nodes = [node for node in tree.body
             if isinstance(node, ast.ImportFrom) and node.module in ('miletos.simulation', 'tdpy.angles')
             or isinstance(node, ast.FunctionDef) and node.name == 'generate_lightcurve']
    params = SimpleNamespace()
    model = SimpleNamespace(light_curve=lambda parameters: np.ones(5))
    axis = dtype(2.3e9)  # [m]
    namespace = {'np': np, 'batman': SimpleNamespace(TransitParams=lambda: params,
                 TransitModel=lambda parameters, time: model)}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), 'exec'), namespace)
    assert namespace['solar_radius_m'] is solar_radius_m
    assert namespace['unit_circle_ordinate'] is unit_circle_ordinate
    shared = Mock(wraps=solar_radius_m)
    ordinate = Mock(wraps=unit_circle_ordinate)
    namespace['solar_radius_m'] = shared
    namespace['unit_circle_ordinate'] = ordinate
    namespace['calc_a'] = lambda mass, period: axis
    radius = dtype(0.01)
    expected_axis = axis / (6.957 * 10**8)
    impact = axis * np.cos(np.radians(inclination)) / radius
    with np.errstate(invalid='ignore'):
        time, flux, duration = namespace['generate_lightcurve'](
            radius, 1., 0.1, 0.5, 0.2, 2., inclination, 1., time_resolution=5)
        expected_duration = (2. / np.pi) * np.arcsin((radius + 0.1) / axis + np.sqrt(1 - impact**2))
    assert params.a == expected_axis and type(params.a) is type(expected_axis)
    np.testing.assert_array_equal(time, np.linspace(0, 1, 5))
    np.testing.assert_array_equal(flux, np.full(5, 0.4))
    np.testing.assert_equal(duration, expected_duration)
    shared.assert_called_once_with()
    ordinate.assert_called_once_with(impact)


@pytest.mark.parametrize('mass_solar', [0.1, 0.6, 1.0, 1.4])
def test_historical_driver_uses_original_solar_mass_conversion(mass_solar):
    source = Path(__file__).resolve().parents[1] / 'oldscripts/old_main_inject.py'
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    imports = next(node for node in tree.body if isinstance(node, ast.ImportFrom) and node.module == 'injections')
    assignment = next(node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                      and isinstance(node.value, ast.Call)
                      and any(isinstance(target, ast.Name) and target.id == 'm_s' for target in node.targets))
    namespace = {'massH': mass_solar}
    exec(compile(ast.Module(body=[imports], type_ignores=[]), str(source), 'exec'), namespace)
    shared = Mock(wraps=namespace['albus_solar_mass_kg'])
    namespace['albus_solar_mass_kg'] = shared
    exec(compile(ast.Module(body=[assignment], type_ignores=[]), str(source), 'exec'), namespace)
    assert namespace['m_s'] == float(mass_solar * 1.989e30)
    assert type(namespace['m_s']) is float
    shared.assert_called_once_with()


@pytest.mark.parametrize('filename', ['sampleBLS.py', 'oldscripts/old_main_inject.py'])
def test_historical_radius_assignments_share_sphere_kernel(filename):
    source = Path(__file__).resolve().parents[1] / filename
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    imports = next(node for node in tree.body if isinstance(node, ast.ImportFrom) and node.module == 'injections')
    assignment = next(node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                      and isinstance(node.value, ast.Call)
                      and any(isinstance(target, ast.Name) and target.id == 'r_s' for target in node.targets))
    mass = 1.2e30  # [kg]
    namespace = {'m_s': mass}
    exec(compile(ast.Module(body=[imports], type_ignores=[]), str(source), 'exec'), namespace)
    shared = Mock(wraps=namespace['spherical_radius_from_mass_density'])
    namespace['spherical_radius_from_mass_density'] = shared
    stellar_density = Mock(wraps=namespace['albus_stellar_density_kg_m3'])
    namespace['albus_stellar_density_kg_m3'] = stellar_density
    exec(compile(ast.Module(body=[assignment], type_ignores=[]), str(source), 'exec'), namespace)
    expected = np.cbrt(mass / (1e9 * (4 / 3 * np.pi)))
    assert namespace['r_s'] == expected
    assert type(namespace['r_s']) is type(expected)
    shared.assert_called_once_with(mass, 1e9)
    stellar_density.assert_called_once_with()


@pytest.mark.parametrize('filename', ['sampleBLS.py', 'oldscripts/old_main_inject.py'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_historical_radius_error_preserves_original_rounding(filename, dtype):
    import pandas as pd

    source = Path(__file__).resolve().parents[1] / filename
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    imports = next(node for node in tree.body if isinstance(node, ast.ImportFrom) and node.module == 'injections')
    assignment = next(node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                      and isinstance(node.value, ast.Call)
                      and any(isinstance(target, ast.Name) and target.id == 'e_r_s' for target in node.targets))
    frame = pd.DataFrame({'MassH': np.array([0.6], dtype=dtype), 'E_MassH': np.array([0.03], dtype=dtype)})
    radius = np.float64(6.5e6)  # [m]
    namespace = {'r_s': radius, 'df': frame, 'rand': 0}
    exec(compile(ast.Module(body=[imports], type_ignores=[]), str(source), 'exec'), namespace)
    shared = Mock(wraps=namespace['spherical_radius_error_from_mass'])
    namespace['spherical_radius_error_from_mass'] = shared
    exec(compile(ast.Module(body=[assignment], type_ignores=[]), str(source), 'exec'), namespace)
    scaled = radius * 1 / 3 if filename == 'sampleBLS.py' else radius * (1 / 3)
    expected = scaled * frame['E_MassH'].iloc[0] / frame['MassH'].iloc[0]
    assert namespace['e_r_s'] == expected
    assert type(namespace['e_r_s']) is type(expected)
    assert shared.call_count == 1
    assert shared.call_args.kwargs.get('divide_after_multiply', False) is (filename == 'sampleBLS.py')


@pytest.mark.parametrize('filename', ['main.py', 'main_parallel.py', 'main_testing.py', 'oldscripts/old_main_inject.py'])
def test_driver_gravitational_constant_uses_shared_historical_value(filename):
    source = Path(__file__).resolve().parents[1] / filename
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    imports = next(node for node in tree.body if isinstance(node, ast.ImportFrom) and node.module == 'injections')
    assignment = next(node for node in tree.body if isinstance(node, ast.Assign)
                      and any(isinstance(target, ast.Name) and target.id == 'G' for target in node.targets))
    namespace = {}
    exec(compile(ast.Module(body=[imports], type_ignores=[]), str(source), 'exec'), namespace)
    shared = Mock(wraps=namespace['albus_gravitational_constant'])
    namespace['albus_gravitational_constant'] = shared
    exec(compile(ast.Module(body=[assignment], type_ignores=[]), str(source), 'exec'), namespace)
    assert namespace['G'] == 6.67e-11
    assert type(namespace['G']) is float
    shared.assert_called_once_with()


@pytest.mark.parametrize('filename', ['main.py', 'main_parallel.py'])
def test_injection_driver_period_uses_shared_kernel_and_original_constant(filename):
    source = Path(__file__).resolve().parents[1] / filename
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    imports = next(node for node in tree.body if isinstance(node, ast.ImportFrom) and node.module == 'injections')
    assignment = next(node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                      and any(isinstance(target, ast.Name) and target.id == 'P_try' for target in node.targets))
    axis = 2.3e9  # [m]
    mass = 1.1e30  # [kg]
    gravitational_constant = 6.67e-11  # [m^3 kg^-1 s^-2]
    namespace = {'np': np, 'a_try': axis, 'm_s': mass, 'G': gravitational_constant}
    exec(compile(ast.Module(body=[imports], type_ignores=[]), str(source), 'exec'), namespace)
    shared = Mock(wraps=namespace['orbital_period_from_mass_kg'])
    namespace['orbital_period_from_mass_kg'] = shared
    exec(compile(ast.Module(body=[assignment], type_ignores=[]), str(source), 'exec'), namespace)
    expected = np.sqrt((4 * np.pi**2 * axis**3) / (gravitational_constant * mass)) / (24 * 3600)
    if filename == 'main_parallel.py':
        expected = float(expected)
    assert namespace['P_try'] == expected
    assert type(namespace['P_try']) is type(expected)
    shared.assert_called_once_with(axis, mass, gravitational_constant=gravitational_constant)


@pytest.mark.parametrize(('filename', 'target', 'gravitational_constant'), [
    ('sampleBLS.py', 'period', 6.67 * 10**-11),
    ('oldscripts/old_main_inject.py', 'real_period', 6.67e-11),
])
@pytest.mark.parametrize(('axis', 'mass'), [(2.3e9, 1.1e30), (8e9, 2e30), (np.float64(2.3e9), 1.1e30)])
def test_historical_period_assignments_reuse_original_constant(filename, target, gravitational_constant, axis, mass):
    source = Path(__file__).resolve().parents[1] / filename
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    imports = next(node for node in tree.body if isinstance(node, ast.ImportFrom) and node.module == 'injections')
    assignment = next(node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                      and isinstance(node.value, ast.Call)
                      and any(isinstance(name, ast.Name) and name.id == target for name in node.targets))
    namespace = {'a': axis, 'm_s': mass, 'G': gravitational_constant}
    exec(compile(ast.Module(body=[imports], type_ignores=[]), str(source), 'exec'), namespace)
    shared = Mock(wraps=namespace['orbital_period_from_mass_kg'])
    namespace['orbital_period_from_mass_kg'] = shared
    constant = Mock(wraps=namespace['albus_gravitational_constant'])
    namespace['albus_gravitational_constant'] = constant
    exec(compile(ast.Module(body=[assignment], type_ignores=[]), str(source), 'exec'), namespace)
    expected = np.sqrt((4 * np.pi**2 * axis**3) / (gravitational_constant * mass)) / (24 * 3600)
    assert namespace[target] == expected
    assert type(namespace[target]) is type(expected)
    shared.assert_called_once_with(axis, mass, gravitational_constant=gravitational_constant)
    assert constant.call_count == (1 if filename == 'sampleBLS.py' else 0)

@pytest.mark.parametrize('filename', ['main.py', 'main_parallel.py', 'sampleBLS.py', 'oldscripts/old_main_inject.py'])
@pytest.mark.parametrize(('mass', 'density'), [(1e30, 600.), (1.2e30, 2000.)])
def test_injection_roche_assignments_share_original_formula(filename, mass, density):
    source = Path(__file__).resolve().parents[1] / filename
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    imports = next(node for node in tree.body if isinstance(node, ast.ImportFrom) and node.module == 'injections')
    assignment = next(node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                      and any(isinstance(target, ast.Name) and target.id == 'roche' for target in node.targets))
    namespace = {'m_s': mass, 'rho': density}
    exec(compile(ast.Module(body=[imports], type_ignores=[]), str(source), 'exec'), namespace)
    shared = Mock(wraps=namespace['albus_roche_scale'])
    namespace['albus_roche_scale'] = shared
    exec(compile(ast.Module(body=[assignment], type_ignores=[]), str(source), 'exec'), namespace)
    expected = np.cbrt((3 / 2) * np.pi * mass / density)
    assert namespace['roche'] == expected
    assert type(namespace['roche']) is type(expected)
    shared.assert_called_once_with(mass, density)

def test_blsfit_keeps_legacy_keyword_and_uses_native_miletos_backend(monkeypatch):
    shared = importlib.import_module('miletos.box_least_squares')
    result, curve = object(), object()
    fit = Mock(return_value=result)
    monkeypatch.setattr(shared, 'fixed_grid_box_least_squares', fit)
    assert BLSfit(flatlc=curve) is result
    fit.assert_called_once_with(curve)


def test_dataframe_transit_injection_preserves_legacy_flux_model():
    import setuptools
    import pandas as pd

    from injections import inject_transit_df, generate_lightcurve

    time = np.linspace(0.0, 4.0, 200)  # [day]
    baseline = np.full(time.size, 2.0)
    frame = pd.DataFrame({'Flux': baseline.copy()})
    _, transit_flux, _ = generate_lightcurve(
        radius_star=0.01,
        mass_star=0.6,
        radius_planet=0.005,
        albedo_planet=0.1,
        period=2.0,
        inclination=90.0,
        time_array=time,
    )

    result = inject_transit_df(
        frame,
        radius_star=0.01,
        mass_star=0.6,
        radius_planet=0.005,
        luminosity_star=0.001,
        albedo_planet=0.1,
        period=2.0,
        inclination=90.0,
        time_array=time,
    )

    assert result is frame
    np.testing.assert_array_equal(result['Flux'], baseline + transit_flux)


def test_shared_preprocessing_defaults_to_tic_identifiers(monkeypatch):
    from inspect import signature
    from preprocess import preprocess
    import miletos.photometry as shared

    assert signature(preprocess).parameters['TICID'].default is True
    collection, expected = object(), object()
    download = Mock(return_value=collection)
    prepare = Mock(return_value=expected)
    monkeypatch.setattr(shared, 'download_tess_light_curves', download)
    monkeypatch.setattr(shared, 'prepare_light_curve_collection', prepare)

    assert preprocess('123') is expected
    download.assert_called_once_with('123', tic_id=True)


@pytest.mark.parametrize('tic_id', [False, True])
@pytest.mark.parametrize('outcome', ['empty', 'failure', 'success'])
def test_shared_download_wrapper_retains_targets_options_and_failure_behavior(monkeypatch, tic_id, outcome):
    from preprocess import preprocess
    import miletos.photometry as shared

    failure = shared.TessDownloadError('download failure')
    collection, expected = object(), object()
    download = Mock(return_value=None if outcome == 'empty' else collection)
    if outcome == 'failure':
        download.side_effect = failure
    prepare = Mock(return_value=expected)
    monkeypatch.setattr(shared, 'download_tess_light_curves', download)
    monkeypatch.setattr(shared, 'prepare_light_curve_collection', prepare)
    actual = preprocess('123', TICID=tic_id, injection=True, plots=True, report=True)
    download.assert_called_once_with('123', tic_id=tic_id)
    if outcome == 'success':
        assert actual is expected
        prepare.assert_called_once_with(collection, target_label='123', injection=True, plots=True, report=True)
    else:
        assert actual is None
        prepare.assert_not_called()


def test_shared_download_wrapper_propagates_search_failures(monkeypatch):
    from preprocess import preprocess
    import miletos.photometry as shared

    failure = RuntimeError('search failure')
    monkeypatch.setattr(shared, 'download_tess_light_curves', Mock(side_effect=failure))
    with pytest.raises(RuntimeError) as caught:
        preprocess(123)
    assert caught.value is failure


@pytest.mark.parametrize('injection', [False, True])
@pytest.mark.parametrize('plots', [False, True])
def test_real_collection_preprocessing_preserves_flux_errors_and_figures(monkeypatch, tmp_path, injection, plots):
    from scipy.signal import medfilt
    from preprocess import preprocess

    time = np.arange(1200) / 50  # [day]
    flux = 100 + 0.2 * np.sin(time)
    flux[100:105] -= 2
    curves = [LightCurve(time=time + offset, flux=flux, flux_err=np.full(time.size, 0.3))
              for offset in (0, 30)]
    expected_curves = []
    for curve in curves:
        normalized = curve.remove_nans()
        expected_curves.append(normalized.normalize().remove_outliers())
    expected_curves = [curve.normalize() for curve in expected_curves]
    expected = LightCurve(np.concatenate([curve.time for curve in expected_curves]),
                         np.concatenate([curve.flux for curve in expected_curves]),
                         np.concatenate([curve.flux_err for curve in expected_curves]))
    trend = medfilt(expected.flux, kernel_size=501)
    expected_flux = expected.flux - trend if injection else expected.flux - trend + 1

    monkeypatch.setattr('miletos.photometry.download_tess_light_curves',
                        lambda *args, **kwargs: [curve.copy() for curve in curves])
    monkeypatch.chdir(tmp_path)
    (tmp_path / 'presentation_plots').mkdir()
    actual = preprocess(123, injection=injection, plots=plots, report=True)

    np.testing.assert_array_equal(actual.time.value, expected.time.value)
    np.testing.assert_array_equal(actual.flux, expected_flux)
    np.testing.assert_array_equal(actual.flux_err, expected.flux_err)
    output = sorted((tmp_path / 'presentation_plots').glob('*.png'))
    assert [filename.name for filename in output] == (
        ['miletos_123_detrendedlc.png', 'miletos_123_flattenedlc.png', 'miletos_123_rawlc.png'] if plots else []
    )
    if plots:
        import matplotlib.pyplot as plt
        for filename in output:
            print(f'Reading from {filename}...')
            image = plt.imread(filename)
            assert image.shape[0] > 100 and np.ptp(image[..., :3]) > 0


@pytest.mark.parametrize('include_edges', [False, True])
def test_shared_mask_retains_both_boundary_conventions(include_edges):
    from miletos.transit_search import transit_mask
    from BLStests import create_transit_mask_manual

    time = np.array([0, 0.125, 0.25, 0.5, 0.75, 0.875, 1])  # [day]
    expected = [True, True, include_edges, False, include_edges, True, True]
    np.testing.assert_array_equal(transit_mask(time, 1, 0, 0.5, include_edges=include_edges), expected)
    np.testing.assert_array_equal(create_transit_mask_manual(time, 1, 0, 0.5),
                                  transit_mask(time, 1, 0, 0.5))


def test_fixed_grid_bls_preserves_lightkurve_results():
    pytest.importorskip('lightkurve')
    from miletos.benchmarks import compare_lightkurve_bls
    from astropy.time import Time

    time = np.linspace(0, 20, 100)  # [day]
    flux = np.ones(time.size)
    flux[np.abs((time + 1.7) % 3.4 - 1.7) < 0.04] -= 0.02
    curve = LightCurve(time=time, flux=flux, flux_err=np.full(time.size, 0.001))
    comparison = compare_lightkurve_bls(curve)
    actual, expected = comparison['native'], comparison['lightkurve']
    for name in ('period', 'power', 'transit_time', 'duration', 'depth'):
        reference = getattr(expected, name)
        observed = getattr(actual, name)
        np.testing.assert_allclose(getattr(observed, 'value', observed),
                                   getattr(reference, 'value', reference), rtol=3e-15, atol=0)


def test_fixed_grid_bls_propagates_native_exceptions(monkeypatch):
    failure = RuntimeError('native BLS failure')

    monkeypatch.setattr('miletos.box_least_squares.BoxLeastSquares', Mock(side_effect=failure))
    with pytest.raises(RuntimeError) as caught:
        BLSfit(LightCurve([0., 1., 2.], [1., 1., 1.]))
    assert caught.value is failure