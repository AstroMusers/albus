import importlib
import os
from pathlib import Path
import subprocess
import sys

import matplotlib
import numpy as np
import pandas as pd
import pytest
from tdpy.verbosity import print

matplotlib.use('Agg')

ROOT = Path(__file__).resolve().parents[1]
SHARED_NAMES = (
    'ensure_out', '_save_figure',
    'confusion_counts', 'f1_score', 'pr_from_conf', 'uniform_edges',
    'binned_metrics_uniform', 'binned_metrics_2d_uniform', 'confusion_matrix_plot',
    'basic_line_plot', 'calibration_curve_plot', 'planet_star_radius_ratio', 'rounded_earth_radius_m',
)


@pytest.fixture
def plot_modules(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    return tuple(importlib.import_module(f'datavis_scripts.{name}') for name in ('recallplots', 'recallplots_old'))


@pytest.mark.parametrize('dtype', [np.float32, np.float64, np.int16])
@pytest.mark.parametrize('masked', [False, True])
def test_historical_harmonic_rmse_reuses_original_arithmetic(dtype, masked):
    import ast
    from unittest.mock import Mock
    from tdpy.numerics import root_mean_square

    source = ROOT / 'oldscripts/harmonicsanalysis.py'
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    imports = [node for node in tree.body if isinstance(node, ast.ImportFrom)
               and node.module == 'tdpy.numerics']
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'RMSE')
    namespace = {'np': np}
    exec(compile(ast.Module(body=imports + [function], type_ignores=[]), str(source), 'exec'), namespace)
    assert namespace['root_mean_square'] is root_mean_square
    shared = Mock(wraps=root_mean_square)
    namespace['root_mean_square'] = shared
    truth = np.array([1., 2., 4.], dtype=dtype)
    prediction = np.array([2., 1., 6.], dtype=dtype)
    if masked:
        truth = np.ma.array(truth, mask=[False, True, False])
    original = truth.copy(), prediction.copy()
    expected = np.sqrt(np.mean((truth - prediction)**2))
    actual = namespace['RMSE'](truth, prediction)
    np.testing.assert_equal(actual, expected)
    assert type(actual) is type(expected)
    np.testing.assert_array_equal(truth, original[0])
    np.testing.assert_array_equal(prediction, original[1])
    shared.assert_called_once()
    np.testing.assert_array_equal(shared.call_args.args[0], truth - prediction)


def test_historical_harmonic_script_runs_with_temporary_catalogs(tmp_path):
    old_data = tmp_path / 'old_data'
    output = tmp_path / 'data_outputs'
    old_data.mkdir()
    output.mkdir()
    rows = pd.DataFrame({'ID': [1], 'Powers': ['[1,2]'], 'Periods': ['[1,2]']})
    for filename in ('injected_transits_output1.csv', 'noninjected_transits_output1.csv'):
        path = old_data / filename
        print(f'Writing to {path}...')
        rows.to_csv(path, index=False)
    path = output / 'harmonics.csv'
    print(f'Writing to {path}...')
    pd.DataFrame({'Power': [2., 0.5]}).to_csv(path, index=False)
    script = ROOT / 'oldscripts/harmonicsanalysis.py'
    code = '''
import runpy, sys
namespace = runpy.run_path(sys.argv[1])
assert namespace['count1'] == namespace['count2'] == 0
'''
    result = subprocess.run([sys.executable, '-c', code, str(script)],
                            cwd=tmp_path, env=dict(os.environ, MPLBACKEND='Agg'), capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert 'Injections: 0' in result.stdout and 'No Injections: 0' in result.stdout


def test_classifier_counts_use_tdpy():
    from datavis_scripts import classifier_metrics
    from tdpy.numerics import bin_centers_from_edges, classification_metrics_over_thresholds, histogram2d_detected, positive_classification_counts, precision_recall, precision_recall_f1, quantile_bin_edges

    assert classifier_metrics.bin_centers_from_edges is bin_centers_from_edges
    assert classifier_metrics.classification_metrics_over_thresholds is classification_metrics_over_thresholds
    assert classifier_metrics.quantile_bin_edges is quantile_bin_edges
    assert classifier_metrics.histogram2d_detected is histogram2d_detected
    assert classifier_metrics.positive_classification_counts is positive_classification_counts
    assert classifier_metrics.precision_recall is precision_recall
    assert classifier_metrics.precision_recall_f1 is precision_recall_f1
    code = '''
import numpy as np
import tdpy.numerics
from datavis_scripts.classifier_metrics import bin_centers_from_edges, classification_metrics_over_thresholds, histogram2d_detected, positive_classification_counts, precision_recall, precision_recall_f1, quantile_bin_edges
truth = np.array([1, 0, 1])
prediction = np.array([1, 1, 0])
actual = positive_classification_counts(truth, prediction)
assert actual == (1, 1, 1)
assert all(isinstance(value, np.integer) for value in actual)
masked = np.ma.array([1, 0], mask=[True, True])
assert all(np.ma.is_masked(value) for value in positive_classification_counts(masked, np.array([1, 0])))
assert precision_recall_f1(0, 0, 0) == (0., 0., 0.)
assert precision_recall(-1, 2, 2) == (-1., -1.)
assert precision_recall_f1(2, 3, 5) == (2 / 5, 2 / 7, 2 * (2 / 5) * (2 / 7) / (2 / 5 + 2 / 7))
metrics = classification_metrics_over_thresholds(truth, np.array([1., 2., np.nan]), [1., 2., 3.])
np.testing.assert_array_equal(metrics[0], [.5, 0., 0.])
np.testing.assert_array_equal(metrics[1], [.5, 0., 0.])
np.testing.assert_array_equal(metrics[2], [.5, 0., 0.])
np.testing.assert_array_equal(quantile_bin_edges(np.array([1., 1., 2.]), 4, minimum_unique_edges=5), np.linspace(1., 2., 5))
np.testing.assert_array_equal(bin_centers_from_edges(np.array([0., 1., 3.])), [0.5, 2.])
coordinates = np.array([0., .5, 1., 2.])
detected = np.array([True, False, True, True])
edges = np.array([0., 1., 2.])
total, selected = histogram2d_detected(coordinates, coordinates, detected, edges, edges)
np.testing.assert_array_equal(total, np.histogram2d(coordinates, coordinates, bins=[edges, edges])[0])
np.testing.assert_array_equal(selected, np.histogram2d(coordinates[detected], coordinates[detected], bins=[edges, edges])[0])
'''
    result = subprocess.run([sys.executable, '-c', code], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(('values', 'nbins'), [
    ([0., 1., 2., 3., 4.], 4),
    ([0., 0., 1., 1.], 8),
    ([3., 3., 3.], 4),
    ([1., np.nan, 3.], 4),
    ([1., np.nan, 3.], 1),
    ([np.nan, np.inf], 4),
])
def test_plot_quantile_bins_preserve_individual_policies(values, nbins):
    import ast
    from unittest.mock import Mock
    from datavis_scripts import metric_corner_plots as corner
    from datavis_scripts.classifier_metrics import quantile_bin_edges

    source = ROOT / 'datavis_scripts/poster_plots.py'
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'nice_bins')
    shared = Mock(wraps=quantile_bin_edges)
    namespace = {'quantile_bin_edges': shared}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), 'exec'), namespace)
    series = pd.Series(values)
    finite = series.to_numpy()[np.isfinite(series.to_numpy())]
    if finite.size:
        expected_corner = np.unique(np.quantile(finite, np.linspace(0, 1, nbins + 1)))
        if expected_corner.size < max(5, nbins // 3):
            expected_corner = np.linspace(np.nanmin(finite), np.nanmax(finite), nbins + 1)
    else:
        expected_corner = np.array([0, 1])
    np.testing.assert_array_equal(corner.make_bins(series.to_numpy(), kind='quantile', nbins=nbins), expected_corner)
    if np.isinf(series).any():
        return
    expected_poster = np.unique(np.quantile(series.values, np.linspace(0, 1, nbins + 1)))
    if len(expected_poster) < nbins / 2:
        expected_poster = np.linspace(series.min(), series.max(), nbins + 1)
    np.testing.assert_array_equal(namespace['nice_bins'](series, nbins), expected_poster)
    shared.assert_called_once()


@pytest.mark.parametrize('container', ['array', 'series'])
def test_detected_histogram_preserves_numpy_bin_boundaries_and_inputs(container):
    from datavis_scripts.classifier_metrics import histogram2d_detected

    x = np.array([-1., 0., 0.5, 1., 2., np.nan, 3.])
    y = np.array([0., 0., 0.5, 1., 2., 1., 3.])
    detected = np.array([True, False, True, False, True, True, True])
    if container == 'series':
        index = [4, 4, 8, 8, 9, 9, 10]
        x, y, detected = (pd.Series(values, index=index) for values in (x, y, detected))
    original = [values.copy() for values in (x, y, detected)]
    x_edges = np.array([0., 1., 2.])
    y_edges = np.array([0., 1., 2.])
    expected_total = np.histogram2d(x, y, bins=[x_edges, y_edges])[0]
    expected_selected = np.histogram2d(x[detected], y[detected], bins=[x_edges, y_edges])[0]

    total, selected = histogram2d_detected(x, y, detected, x_edges, y_edges)

    np.testing.assert_array_equal(total, expected_total)
    np.testing.assert_array_equal(selected, expected_selected)
    for values, reference in zip((x, y, detected), original, strict=True):
        np.testing.assert_array_equal(values, reference)


@pytest.mark.parametrize('metric', ['precision', 'recall'])
@pytest.mark.parametrize('minimum', [1, 3])
def test_corner_binned_metrics_reuse_detected_histogram(monkeypatch, metric, minimum):
    from unittest.mock import Mock
    from datavis_scripts import metric_corner_plots as corner

    x_positive = np.array([0., 0.5, 1., 2., np.nan, 3.])
    y_positive = np.array([0., 0.5, 1., 2., 1., 3.])
    positive_detection = np.array([True, False, True, True, True, False])
    x_negative = np.array([0.2, 1., 2., 3.])
    y_negative = np.array([0.2, 1., 2., 3.])
    negative_detection = np.array([True, True, False, True])
    edges = np.array([0., 1., 2.])
    total = np.histogram2d(x_positive, y_positive, bins=[edges, edges])[0]
    true_positive = np.histogram2d(x_positive[positive_detection], y_positive[positive_detection], bins=[edges, edges])[0]
    false_positive = np.histogram2d(x_negative[negative_detection], y_negative[negative_detection], bins=[edges, edges])[0]
    denominator = true_positive + false_positive if metric == 'precision' else total
    with np.errstate(divide='ignore', invalid='ignore'):
        expected = np.where(denominator > 0, true_positive / denominator, np.nan)
    expected[denominator < minimum] = np.nan
    shared = Mock(wraps=corner.histogram2d_detected)
    monkeypatch.setattr(corner, 'histogram2d_detected', shared)

    actual = corner.metric_in_bins(x_positive, y_positive, positive_detection, x_negative, y_negative,
                                   negative_detection, edges, edges, metric=metric,
                                   min_total=minimum, min_pred=minimum)

    np.testing.assert_array_equal(actual, expected.T)
    shared.assert_called_once()


@pytest.mark.parametrize('package', ['datavis_scripts', ''])
def test_poster_detected_histogram_uses_actual_import_and_preserves_counts(monkeypatch, package):
    import ast
    from unittest.mock import Mock

    source = ROOT / 'datavis_scripts/poster_plots.py'
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    imports = next(node for node in tree.body if isinstance(node, ast.If))
    assignment = next(node for node in tree.body if isinstance(node, ast.Assign)
                      and isinstance(node.targets[0], ast.Tuple)
                      and any(isinstance(target, ast.Name) and target.id == 'H_total' for target in node.targets[0].elts))
    data = pd.DataFrame({'r_p': [0., 0.5, 1., 2., np.nan], 'P_days': [0., 0.5, 1., 2., 1.],
                         'detected': [True, False, True, True, True]}, index=[4, 4, 8, 8, 9])
    original = data.copy(deep=True)
    edges = np.array([0., 1., 2.])
    namespace = {'__package__': package, 'inj_det': data, 'r_bins': edges, 'p_bins': edges}
    monkeypatch.syspath_prepend(str(source.parent))
    exec(compile(ast.Module(body=[imports], type_ignores=[]), str(source), 'exec'), namespace)
    shared = Mock(wraps=namespace['histogram2d_detected'])
    namespace['histogram2d_detected'] = shared
    exec(compile(ast.Module(body=[assignment], type_ignores=[]), str(source), 'exec'), namespace)
    expected_total = np.histogram2d(data['r_p'], data['P_days'], bins=[edges, edges])[0]
    expected_selected = np.histogram2d(data.loc[data['detected'], 'r_p'],
                                      data.loc[data['detected'], 'P_days'], bins=[edges, edges])[0]
    np.testing.assert_array_equal(namespace['H_total'], expected_total)
    np.testing.assert_array_equal(namespace['H_det'], expected_selected)
    pd.testing.assert_frame_equal(data, original)
    shared.assert_called_once()


@pytest.mark.parametrize(('numerator', 'denominator', 'expected'), [
    (3, 2, 1.5), (3, 0, 0.0), (3, -1, 0.0), (3, np.nan, 0.0),
])
def test_shared_two_argument_safe_division(numerator, denominator, expected):
    from datavis_scripts.classifier_metrics import safe_div_zero

    assert safe_div_zero(numerator, denominator) == expected
    with pytest.raises(TypeError):
        safe_div_zero(numerator, denominator, fill=-5.0)


@pytest.mark.parametrize(('numerator', 'denominator', 'expected'), [
    (3, 2, 1.5), (3, 0, 0.0), (3, -1, 0.0), (3, np.nan, 0.0),
])
@pytest.mark.parametrize('package', ['datavis_scripts', ''])
def test_scalar_safe_division_preserves_script_apis(monkeypatch, numerator, denominator, expected, package):
    import ast
    import importlib
    from datavis_scripts import classifier_metrics, metric_corner_plots, statcurves

    source = ROOT / 'datavis_scripts/poster_plots.py'
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    imports = next(node for node in tree.body if isinstance(node, ast.If))
    monkeypatch.syspath_prepend(str(source.parent))
    namespace = {'__package__': package}
    exec(compile(ast.Module(body=[imports], type_ignores=[]), str(source), 'exec'), namespace)

    assert metric_corner_plots.safe_div is classifier_metrics.safe_div
    assert statcurves.safe_div is classifier_metrics.safe_div_zero
    imported = importlib.import_module('datavis_scripts.classifier_metrics' if package else 'classifier_metrics')
    assert namespace['safe_div'] is imported.safe_div_zero
    for function in (metric_corner_plots.safe_div, statcurves.safe_div, namespace['safe_div']):
        assert function(numerator, denominator) == expected
    assert metric_corner_plots.safe_div(numerator, denominator, fill=-5.0) == (expected if denominator > 0 else -5.0)
    with pytest.raises(TypeError):
        statcurves.safe_div(numerator, denominator, fill=-5.0)
    with pytest.raises(TypeError):
        namespace['safe_div'](numerator, denominator, fill=-5.0)


@pytest.mark.parametrize('name', SHARED_NAMES)
def test_older_workflow_reexports_the_current_numerical_helper(plot_modules, name):
    current, older = plot_modules
    assert getattr(older, name) is getattr(current, name)


@pytest.mark.parametrize(('tp', 'fp', 'fn'), [(0, 0, 0), (2, 3, 5), (-1, 2, 2), (1, -2, 1), (np.nan, 1, 1)])
def test_plot_precision_recall_reuses_shared_values_and_retains_f1_behavior(plot_modules, monkeypatch, tp, fp, fn):
    from unittest.mock import Mock

    current, _ = plot_modules
    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    shared = Mock(wraps=current._precision_recall)
    score = Mock(wraps=current.f1_score)
    monkeypatch.setattr(current, '_precision_recall', shared)
    monkeypatch.setattr(current, 'f1_score', score)

    actual = current.pr_from_conf(tp, fp, fn)

    np.testing.assert_equal(actual, (precision, recall, f1))
    assert [type(value) for value in actual] == [type(value) for value in (precision, recall, f1)]
    shared.assert_called_once_with(tp, fp, fn)
    score.assert_called_once_with(precision, recall)


def test_rounded_earth_radius_is_shared_without_changing_scalar_type():
    from datavis_scripts import classifier_metrics
    from tdpy.astro import mean_earth_radius_m, rounded_earth_radius_m

    assert classifier_metrics.rounded_earth_radius_m is rounded_earth_radius_m
    assert rounded_earth_radius_m() == 6_400_000  # [m]
    assert type(rounded_earth_radius_m()) is int
    assert mean_earth_radius_m() == 6.371e6  # [m]


def test_rounded_earth_radius_uses_tdpy():
    code = '''
import tdpy.astro
assert callable(tdpy.astro.rounded_earth_radius_m)
from datavis_scripts.classifier_metrics import rounded_earth_radius_m
assert rounded_earth_radius_m() == 6_400_000
assert type(rounded_earth_radius_m()) is int
'''
    result = subprocess.run([sys.executable, '-c', code], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_radius_ratio_uses_tdpy():
    from datavis_scripts.classifier_metrics import planet_star_radius_ratio
    from tdpy.exoplanet import planet_star_radius_ratio as shared_ratio

    assert planet_star_radius_ratio is shared_ratio
    code = '''
import numpy as np
import tdpy.exoplanet
assert callable(tdpy.exoplanet.planet_star_radius_ratio)
from datavis_scripts.classifier_metrics import planet_star_radius_ratio
planet = np.array([1., 2., np.nan])
star = np.array([1e7, 2e7, 3e7])
np.testing.assert_array_equal(planet_star_radius_ratio(planet, star, planet_radius_scale=6400000.0),
                              planet * 6400000.0 / star)
'''
    result = subprocess.run([sys.executable, '-c', code], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize('module_name', ['recallplots', 'recallplots_old'])
def test_recall_radius_assignment_preserves_rounded_scale(monkeypatch, module_name):
    import ast
    from unittest.mock import Mock

    module = importlib.import_module(f'datavis_scripts.{module_name}')
    source = ROOT / 'datavis_scripts' / f'{module_name}.py'
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    assignment = next(node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                      and any(isinstance(target, ast.Name) and target.id == 'radius_ratio' for target in node.targets))
    planet = np.array([1., 2., np.nan])
    star = np.array([1e7, 2e7, 3e7])
    shared = Mock(wraps=module.planet_star_radius_ratio)
    radius = Mock(wraps=module.rounded_earth_radius_m)
    namespace = {'r_p': planet, 'r_s': star, 'planet_star_radius_ratio': shared, 'rounded_earth_radius_m': radius}
    exec(compile(ast.Module(body=[assignment], type_ignores=[]), str(source), 'exec'), namespace)
    np.testing.assert_array_equal(namespace['radius_ratio'], planet * 6_400_000.0 / star)
    shared.assert_called_once_with(planet, star, planet_radius_scale=6_400_000.0)
    radius.assert_called_once_with()


def test_demographic_script_preserves_integer_radius_scaling(tmp_path, monkeypatch):
    import runpy
    from matplotlib import pyplot as plt

    source = ROOT / 'datavis_scripts/datademographics.py'
    data_directory = tmp_path / 'data_outputs'
    (data_directory / 'run6analysis').mkdir(parents=True)
    data = pd.DataFrame({'r_p': np.array([1, 2, 2**40], dtype=np.int64),
                         'r_s': [1e7, 2e7, 3e7], 'P_days': [1., 2., 3.], 'inc': [80., 82., 85.]})
    input_path = data_directory / 'injected_transits_output6.csv'
    print(f'Writing to {input_path}...')
    data.to_csv(input_path, index=False)
    expected = data['r_p'] * 6400000 / data['r_s']
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(source.parent))
    monkeypatch.setattr(plt, 'show', lambda: None)
    namespace = runpy.run_path(str(source), run_name='__main__')
    pd.testing.assert_series_equal(namespace['data']['Radius Ratio'], expected, check_names=False)
    assert (data_directory / 'run6analysis/histograms_radius_period_inclination6.png').is_file()
    plt.close(namespace['fig'])


@pytest.mark.parametrize(('truth', 'prediction', 'expected'), [
    ([1, 1, 0, 0], [1, 0, 1, 0], (1, 1, 1, 1)),
    ([], [], (0, 0, 0, 0)),
    ([1, 1], [1, 1], (2, 0, 0, 0)),
    ([0, 0], [1, 1], (0, 0, 2, 0)),
])
def test_confusion_counts_preserve_the_documented_order(plot_modules, truth, prediction, expected):
    current, _ = plot_modules
    assert current.confusion_counts(np.array(truth), np.array(prediction)) == expected


@pytest.mark.parametrize(('truth', 'prediction'), [
    ([1, 1, 0, 0], [1, 0, 1, 0]), ([], []), ([1, 2, np.nan], [1, 0, 1]),
])
def test_statcurves_confusion_uses_shared_counts_without_changing_order_or_types(
        plot_modules, monkeypatch, truth, prediction):
    from unittest.mock import Mock

    current, _ = plot_modules
    statcurves = importlib.import_module('datavis_scripts.statcurves')
    shared = Mock(wraps=current._confusion_counts_numpy)
    monkeypatch.setattr(statcurves, '_confusion_counts_numpy', shared)
    truth, prediction = np.array(truth), np.array(prediction)
    expected = (np.sum((truth == 1) & (prediction == 1)), np.sum((truth == 0) & (prediction == 1)),
                np.sum((truth == 0) & (prediction == 0)), np.sum((truth == 1) & (prediction == 0)))

    actual = statcurves.confusion(truth, prediction)

    shared.assert_called_once()
    assert actual == expected
    assert [type(value) for value in actual] == [type(value) for value in expected]
    assert all(type(value) is int for value in current.confusion_counts(truth, prediction))


@pytest.mark.parametrize(('labels', 'scores', 'thresholds'), [
    ([True, True, False, False], [1., 10., 10., 50.], [1., 10., 100.]),
    ([], [], [1.]), ([True, False], [np.nan, np.inf], [0., np.inf]),
    ([False, False], [1., 2.], [0., 3.]),
])
def test_poster_threshold_metrics_reuse_positive_counts(monkeypatch, labels, scores, thresholds):
    import ast
    from unittest.mock import Mock
    from datavis_scripts.classifier_metrics import classification_metrics_over_thresholds

    source = ROOT / 'datavis_scripts/poster_plots.py'
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name == 'pr_over_thresholds']
    shared = Mock(wraps=classification_metrics_over_thresholds)
    namespace = {'np': np, 'classification_metrics_over_thresholds': shared}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), 'exec'), namespace)
    data = pd.DataFrame({'is_injected': labels, 'snr': scores})
    actual = namespace['pr_over_thresholds'](data, thresholds)
    truth = data['is_injected'].values.astype(bool)
    expected = [[], [], []]
    for threshold in thresholds:
        predicted = data['snr'].values >= threshold
        tp = np.sum(predicted & truth)
        fp = np.sum(predicted & ~truth)
        fn = np.sum(~predicted & truth)
        precision = tp / (tp + fp) if tp + fp > 0 else 0.
        recall = tp / (tp + fn) if tp + fn > 0 else 0.
        f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.
        for values, value in zip(expected, (precision, recall, f1), strict=True):
            values.append(value)
    for values, reference in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(values, reference)
        assert values.dtype == np.dtype(float)
    shared.assert_called_once()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('masked', [None, 'first', 'second', 'third', 'fourth'])
def test_classifier_plot_filters_reuse_finite_masks_without_reordering(dtype, masked, monkeypatch):
    import ast
    from unittest.mock import Mock
    from datavis_scripts import recallplots
    from tdpy.statistics import finite_pair_mask, finite_values_mask

    source = ROOT / 'datavis_scripts/recallplots.py'
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    names = {'calibration_curve_plot', 'binned_metrics_uniform',
             'binned_metrics_2d_uniform', 'binned_stat_2d_uniform'}
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in functions} == names
    first = np.array([0., 1., np.nan, np.inf, -2.], dtype=dtype)
    second = np.array([-1., np.nan, 3., 4., 5.], dtype=dtype)
    third = np.array([1., 2., 3., np.inf, 5.], dtype=dtype)
    fourth = np.array([1., 2., 3., 4., np.nan], dtype=dtype)
    if masked == 'first':
        first = np.ma.array(first, mask=[True, False, False, False, False])
    elif masked == 'second':
        second = np.ma.array(second, mask=[True, False, False, False, False])
    elif masked == 'third':
        third = np.ma.array(third, mask=[True, False, False, False, False])
    elif masked == 'fourth':
        fourth = np.ma.array(fourth, mask=[True, False, False, False, False])
    namespace = {'np': np, 'by': first, 'y_true': second, 'y_score': third, 'y_pred': fourth,
                 'x': first, 'y': second, 'z': third}
    expected = {
        'calibration_curve_plot': np.isfinite(second) & np.isfinite(third),
        'binned_metrics_uniform': np.isfinite(first) & np.isfinite(second) & np.isfinite(fourth),
        'binned_metrics_2d_uniform': np.isfinite(first) & np.isfinite(second) & np.isfinite(second) & np.isfinite(fourth),
        'binned_stat_2d_uniform': np.isfinite(first) & np.isfinite(second) & np.isfinite(third),
    }
    assert recallplots.finite_pair_mask is finite_pair_mask
    shared = Mock(wraps=finite_pair_mask)
    monkeypatch.setattr(recallplots, 'finite_pair_mask', shared)
    namespace['finite_pair_mask'] = shared
    assert recallplots.finite_values_mask is finite_values_mask
    shared_values = Mock(wraps=finite_values_mask)
    monkeypatch.setattr(recallplots, 'finite_values_mask', shared_values)
    namespace['finite_values_mask'] = shared_values
    for function in functions:
        shared.reset_mock()
        shared_values.reset_mock()
        assignment = next(node for node in function.body if isinstance(node, ast.Assign)
                          and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                          and node.targets[0].id == 'mask')
        exec(compile(ast.Module(body=[assignment], type_ignores=[]), str(source), 'exec'), namespace)
        actual = namespace['mask']
        np.testing.assert_equal(actual, expected[function.name])
        assert type(actual) is type(expected[function.name])
        np.testing.assert_array_equal(np.ma.getmaskarray(actual), np.ma.getmaskarray(expected[function.name]))
        assert shared.call_count == (2 if function.name == 'binned_metrics_2d_uniform'
                         else 1 if function.name == 'calibration_curve_plot' else 0)
        assert shared_values.call_count == int(function.name in {'binned_metrics_uniform', 'binned_stat_2d_uniform'})
        if function.name == 'binned_metrics_2d_uniform':
            assert shared.call_args_list[0].args[0] is first and shared.call_args_list[0].args[1] is second
            assert shared.call_args_list[1].args[0] is second and shared.call_args_list[1].args[1] is fourth


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('masked', [False, True])
def test_corner_plot_reuses_finite_pair_masks(dtype, masked, monkeypatch):
    import ast
    from unittest.mock import Mock
    from datavis_scripts import metric_corner_plots as corner
    from tdpy.statistics import finite_pair_mask

    source = ROOT / 'datavis_scripts/metric_corner_plots.py'
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    assignments = [node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                   and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                   and node.targets[0].id in {'mpos', 'mneg'}]
    assert {node.targets[0].id for node in assignments} == {'mpos', 'mneg'}
    first = np.array([0., 1., np.nan, np.inf, -2.], dtype=dtype)
    second = np.array([-1., np.nan, 3., 4., -np.inf], dtype=dtype)
    if masked:
        first = np.ma.array(first, mask=[True, False, False, False, False])
    originals = first.copy(), second.copy()
    assert corner.finite_pair_mask is finite_pair_mask
    shared = Mock(wraps=finite_pair_mask)
    monkeypatch.setattr(corner, 'finite_pair_mask', shared)
    namespace = {'x_pos': first, 'y_pos': second, 'x_neg': second, 'y_neg': first,
                 'finite_pair_mask': shared}
    exec(compile(ast.Module(body=assignments, type_ignores=[]), str(source), 'exec'), namespace)
    for name, left, right in [('mpos', first, second), ('mneg', second, first)]:
        expected = np.isfinite(left) & np.isfinite(right)
        np.testing.assert_equal(namespace[name], expected)
        assert type(namespace[name]) is type(expected)
        np.testing.assert_array_equal(np.ma.getmaskarray(namespace[name]), np.ma.getmaskarray(expected))
    assert shared.call_count == 2
    np.testing.assert_equal(first, originals[0])
    np.testing.assert_equal(second, originals[1])


@pytest.mark.parametrize(('positive', 'negative'), [
    ([1., 10., 100.], [2., 10., 50.]), ([], []), ([2., 2.], [2., 2.]),
    ([np.nan, 3.], [np.inf, 0.]),
])
def test_corner_threshold_reuses_positive_counts_without_changing_results(plot_modules, monkeypatch, positive, negative):
    from unittest.mock import Mock

    corner = importlib.import_module('datavis_scripts.metric_corner_plots')
    shared = Mock(wraps=corner.classification_metrics_over_thresholds)
    monkeypatch.setattr(corner, 'classification_metrics_over_thresholds', shared)
    positive, negative = np.array(positive), np.array(negative)
    thresholds = np.logspace(0., 2., 5)
    truth = np.concatenate([np.ones_like(positive, int), np.zeros_like(negative, int)])
    scores = np.concatenate([positive, negative])
    best_f1, best_threshold = -1., thresholds[0]
    for threshold in thresholds:
        predicted = (scores >= threshold).astype(int)
        tp = np.sum((truth == 1) & (predicted == 1))
        fp = np.sum((truth == 0) & (predicted == 1))
        fn = np.sum((truth == 1) & (predicted == 0))
        precision = tp / (tp + fp) if tp + fp > 0 else 0.
        recall = tp / (tp + fn) if tp + fn > 0 else 0.
        score = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.
        if score > best_f1:
            best_f1, best_threshold = score, threshold

    actual = corner.f1_optimal_threshold(positive, negative, n=5, lo=1., hi=100.)

    assert actual == (float(best_threshold), float(best_f1))
    shared.assert_called_once()


@pytest.mark.parametrize('as_module', [False, True])
def test_corner_plot_cli_imports_shared_counts(tmp_path, as_module):
    command = [sys.executable]
    command += ['-m', 'datavis_scripts.metric_corner_plots'] if as_module else [str(ROOT / 'datavis_scripts/metric_corner_plots.py')]
    result = subprocess.run(command + ['--help'], cwd=ROOT if as_module else tmp_path,
                            capture_output=True, text=True, check=True)
    assert '--pos' in result.stdout and '--neg' in result.stdout


def test_corner_radius_uses_shared_value(monkeypatch):
    import miletos.simulation as simulation
    from datavis_scripts import metric_corner_plots as corner
    from unittest.mock import Mock

    shared = Mock(wraps=simulation.earth_radius_m)
    monkeypatch.setattr(simulation, 'earth_radius_m', shared)
    assert corner._earth_radius_m() == 6.371e6  # [m]
    shared.assert_called_once_with()


def test_corner_projected_separation_uses_miletos():
    code = '''
import numpy as np
import pandas as pd
import miletos.simulation
assert callable(miletos.simulation.projected_separation_in_radius_units)
from datavis_scripts.metric_corner_plots import projected_separation_in_radius_units
axis = pd.Series([1e9, 2e9], index=[4, 8])
cosine = pd.Series([0.1, -0.2], index=[4, 8])
radius = pd.Series([1e7, 3e7], index=[4, 8])
actual = projected_separation_in_radius_units(axis, cosine, radius)
pd.testing.assert_series_equal(actual, axis * cosine / radius)
'''
    result = subprocess.run([sys.executable, '-c', code], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_corner_main_uses_shared_radius_for_both_populations(tmp_path, monkeypatch):
    import miletos.simulation as simulation
    from datavis_scripts import metric_corner_plots as corner
    from unittest.mock import Mock

    positive = pd.DataFrame({'r_p': [1., 2.], 'r_s': [1e7, 2e7], 'P_days': [1., 2.],
                             'a': [1e9, 2e9], 'inc': [80., 85.], 'snr': [2., 4.]})
    negative = pd.DataFrame({'r_p': [3., 4.], 'r_s': [3e7, 4e7], 'P_days': [3., 4.],
                             'a': [3e9, 4e9], 'inc': [82., 87.], 'snr': [1., 3.]})
    shared = Mock(wraps=simulation.earth_radius_m)
    shared_ratio = Mock(wraps=corner.planet_star_radius_ratio)
    shared_separation = Mock(wraps=corner.projected_separation_in_radius_units)
    monkeypatch.setattr(simulation, 'earth_radius_m', shared)
    monkeypatch.setattr(corner, 'planet_star_radius_ratio', shared_ratio)
    monkeypatch.setattr(corner, 'projected_separation_in_radius_units', shared_separation)
    monkeypatch.setattr(corner.pd, 'read_csv', Mock(side_effect=[positive, negative]))
    monkeypatch.setattr(sys, 'argv', ['corner', '--outdir', str(tmp_path), '--threshold', '3'])

    class CapturedBins(Exception):
        pass

    captured = []

    def capture(values, **kwargs):
        captured.append((values, kwargs))
        if len(captured) == 4:
            raise CapturedBins
        return np.array([0., 1.])

    monkeypatch.setattr(corner, 'make_bins', capture)
    with pytest.raises(CapturedBins):
        corner.main()
    expected_radius = np.concatenate([(positive.r_p * 6.371e6 / positive.r_s).to_numpy(),
                                      (negative.r_p * 6.371e6 / negative.r_s).to_numpy()])
    expected_axis = np.concatenate([positive.a.to_numpy() / 1.495978707e11,
                                    negative.a.to_numpy() / 1.495978707e11])
    expected_impact = np.concatenate([
        np.log10(np.maximum(frame.a * np.cos(np.deg2rad(frame.inc)) / frame.r_s, 1e-12))
        for frame in (positive, negative)
    ])
    np.testing.assert_array_equal(captured[0][0], expected_radius)
    assert captured[0][1]['kind'] == 'log'
    np.testing.assert_array_equal(captured[2][0], expected_impact)
    np.testing.assert_array_equal(captured[3][0], expected_axis)
    assert captured[3][1]['kind'] == 'linear'
    shared.assert_called_once_with()
    assert shared_ratio.call_count == 2
    assert shared_separation.call_count == 2


@pytest.mark.parametrize('as_module', [False, True])
def test_statcurves_import_does_not_require_classifier_plotting(tmp_path, as_module):
    code = '''
import importlib
import runpy
import sys
import tdpy.verbosity
sys.modules['tdpy.plotting'] = None
if sys.argv[1] == 'module':
    module = importlib.import_module('datavis_scripts.statcurves')
    confusion = module.confusion
else:
    sys.path.insert(0, sys.argv[2])
    namespace = runpy.run_path(sys.argv[2] + '/statcurves.py')
    confusion = namespace['confusion']
import numpy as np
assert confusion(np.array([1, 0]), np.array([1, 0])) == (1, 0, 1, 0)
'''
    environment = dict(os.environ, TDPY_VERBOSITY='0', MPLBACKEND='Agg')
    result = subprocess.run([sys.executable, '-c', code, 'module' if as_module else 'script',
                             str(ROOT / 'datavis_scripts')], cwd=ROOT if as_module else tmp_path,
                            env=environment, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_statcurves_confusion_preserves_masked_counts(plot_modules):
    statcurves = importlib.import_module('datavis_scripts.statcurves')
    truth = np.ma.array([1, 0], mask=[True, True])
    prediction = np.array([1, 0])
    expected = (np.sum((truth == 1) & (prediction == 1)), np.sum((truth == 0) & (prediction == 1)),
                np.sum((truth == 0) & (prediction == 0)), np.sum((truth == 1) & (prediction == 0)))
    actual = statcurves.confusion(truth, prediction)
    assert all(np.ma.is_masked(value) for value in expected)
    assert all(np.ma.is_masked(value) for value in actual)


@pytest.mark.parametrize('as_module', [False, True])
def test_statcurves_cli_preserves_threshold_metrics(tmp_path, as_module):
    positive = tmp_path / 'positive.csv'
    negative = tmp_path / 'negative.csv'
    output = tmp_path / 'plots'
    print(f'Writing to {positive}...')
    pd.DataFrame({'snr': [1., 10., 100., np.nan]}).to_csv(positive, index=False)
    print(f'Writing to {negative}...')
    pd.DataFrame({'snr': [2., 10., 50.]}).to_csv(negative, index=False)
    command = [sys.executable]
    command += ['-m', 'datavis_scripts.statcurves'] if as_module else [str(ROOT / 'datavis_scripts/statcurves.py')]
    environment = dict(os.environ, TDPY_VERBOSITY='0', MPLBACKEND='Agg')
    subprocess.run(command + ['--pos', str(positive), '--neg', str(negative), '--outdir', str(output),
                              '--n-thresholds', '3'], cwd=ROOT if as_module else tmp_path,
                   env=environment, capture_output=True, text=True, check=True)

    metrics_path = output / 'metrics_by_threshold.csv'
    print(f'Reading from {metrics_path}...')
    metrics = pd.read_csv(metrics_path)
    np.testing.assert_array_equal(metrics['threshold'], [1., 10., 100.])
    np.testing.assert_array_equal(metrics[['TP', 'FP', 'TN', 'FN']], [[3, 3, 0, 0], [2, 2, 1, 1], [1, 0, 3, 2]])
    np.testing.assert_allclose(metrics['precision'], [.5, .5, 1.])
    np.testing.assert_allclose(metrics['recall'], [1., 2/3, 1/3])
    np.testing.assert_allclose(metrics['f1'], [2/3, 4/7, .5])
    assert len(list(output.glob('*.png'))) == 7


def test_one_and_two_dimensional_bins_keep_boundary_samples_and_metrics(plot_modules):
    current, _ = plot_modules
    truth = np.array([1, 1, 0, 0])
    prediction = np.array([1, 0, 1, 0])
    values = np.array([1.0, 2.0, 3.0, 4.0])

    table = current.binned_metrics_uniform(truth, prediction, values, 1, False)
    grid = current.binned_metrics_2d_uniform(truth, prediction, values, values, 1, False, False)

    assert table['count'].tolist() == [4]
    for lower, upper in [('tp', 'TP'), ('tn', 'TN'), ('fp', 'FP'), ('fn', 'FN')]:
        assert table[lower].tolist() == [1]
        np.testing.assert_array_equal(grid[upper], [[1]])
    for name in ('precision', 'recall', 'f1'):
        assert table[name].tolist() == [0.5]
        np.testing.assert_array_equal(grid[name], [[0.5]])
    assert current.pr_from_conf(0, 0, 0) == (0.0, 0.0, 0.0)


@pytest.mark.parametrize('log_scale', [False, True])
@pytest.mark.parametrize('values', [[1., 2., 4., 16.], [-3., -1., 2., 4.], [2., 2., 2., 2.], [np.nan] * 4])
def test_binned_metrics_preserve_original_midpoints(plot_modules, monkeypatch, log_scale, values):
    from unittest.mock import Mock
    from tdpy.numerics import arithmetic_midpoint

    current, _ = plot_modules
    assert current.arithmetic_midpoint is arithmetic_midpoint
    shared = Mock(wraps=arithmetic_midpoint)
    monkeypatch.setattr(current, 'arithmetic_midpoint', shared)
    values = np.asarray(values)
    truth = np.array([1., 1., 0., 0.])
    prediction = np.array([1., 0., 1., 0.])
    valid = np.isfinite(values)
    edges = current.uniform_edges(values[valid], 4, log_scale=log_scale)
    expected = [10**((np.log10(lower) + np.log10(upper)) / 2.0)
                if log_scale and lower > 0 and upper > 0 else (lower + upper) / 2.0
                for lower, upper in zip(edges[:-1], edges[1:])]

    result = current.binned_metrics_uniform(truth, prediction, values, 4, log_scale)

    np.testing.assert_array_equal(result['center'], np.sort(expected))
    assert result['count'].sum() == valid.sum()
    assert shared.call_count == len(edges) - 1
    for call, lower, upper in zip(shared.call_args_list, edges[:-1], edges[1:]):
        expected_args = ((np.log10(lower), np.log10(upper))
                         if log_scale and lower > 0 and upper > 0 else (lower, upper))
        assert call.args == expected_args and call.kwargs == {'divide': True}


@pytest.mark.parametrize('column', ['truth', 'prediction', 'x', 'y'])
@pytest.mark.parametrize('value', [np.inf, -np.inf, np.nan])
@pytest.mark.parametrize('log_scale', [False, True])
def test_binned_metrics_exclude_nonfinite_rows_without_misaligning_samples(plot_modules, column, value, log_scale):
    current, _ = plot_modules
    data = {
        'truth': np.array([1.0, 0.0, 1.0, 0.0]),
        'prediction': np.array([1.0, 0.0, 0.0, 1.0]),
        'x': np.array([1.0, 2.0, 3.0, 4.0]),
        'y': np.array([2.0, 4.0, 6.0, 8.0]),
    }
    data[column][0] = value
    valid = np.isfinite(data['truth']) & np.isfinite(data['prediction']) & np.isfinite(data['x'])

    actual = current.binned_metrics_uniform(data['truth'], data['prediction'], data['x'], 2, log_scale)
    expected = current.binned_metrics_uniform(data['truth'][valid], data['prediction'][valid], data['x'][valid], 2, log_scale)

    pd.testing.assert_frame_equal(actual, expected)
    assert actual['count'].sum() == (4 if column == 'y' else 3)
    valid &= np.isfinite(data['y'])
    actual_grid = current.binned_metrics_2d_uniform(data['truth'], data['prediction'], data['x'], data['y'], 2, log_scale, log_scale)
    expected_grid = current.binned_metrics_2d_uniform(*(data[name][valid] for name in ('truth', 'prediction', 'x', 'y')), 2, log_scale, log_scale)
    for name in actual_grid:
        np.testing.assert_array_equal(actual_grid[name], expected_grid[name])
    assert sum(actual_grid[name].sum() for name in ('TP', 'TN', 'FP', 'FN')) == 3


def test_all_nonfinite_coordinates_preserve_empty_metric_tables(plot_modules):
    current, _ = plot_modules
    truth = np.array([1.0, 0.0])
    values = np.array([np.inf, -np.inf])

    summary = current.binned_metrics_uniform(truth, truth, values, 2, False)
    grid = current.binned_metrics_2d_uniform(truth, truth, values, values, 2, False, False)

    assert summary['count'].tolist() == [0]
    for name in ('precision', 'recall', 'f1'):
        assert summary[name].tolist() == [0.0]
        np.testing.assert_array_equal(grid[name], [[0.0]])


def test_confusion_matrix_aligns_unequal_counts_with_true_and_predicted_labels(plot_modules, monkeypatch, tmp_path):
    current, older = plot_modules
    captured = {}
    save = current.plt.Figure.savefig

    def capture_and_save(figure, path, **kwargs):
        axis = figure.axes[0]
        captured['matrix'] = axis.images[0].get_array().copy()
        captured['horizontal'] = [label.get_text() for label in axis.get_xticklabels()]
        captured['vertical'] = [label.get_text() for label in axis.get_yticklabels()]
        captured['annotations'] = {text.get_position(): text.get_text() for text in axis.texts}
        return save(figure, path, **kwargs)

    monkeypatch.setattr(current.plt.Figure, 'savefig', capture_and_save)
    filename = tmp_path / 'unequal_confusion_counts.png'
    print(f'Writing to {filename}...')
    older.confusion_matrix_plot(tp=2, tn=3, fp=5, fn=7, out_path=filename)

    np.testing.assert_array_equal(captured['matrix'], [[2, 7], [5, 3]])
    assert captured['horizontal'] == ['Pred:1', 'Pred:0']
    assert captured['vertical'] == ['True:1', 'True:0']
    assert captured['annotations'] == {(0, 0): '2', (1, 0): '7', (0, 1): '5', (1, 1): '3'}
    print(f'Reading from {filename}...')
    image = current.plt.imread(filename)
    assert image.shape[0] > 100 and image.shape[1] > 100
    assert np.ptp(image[..., :3]) > 0


@pytest.mark.parametrize('script', ['recallplots', 'recallplots_old'])
@pytest.mark.parametrize('as_module', [False, True])
def test_both_command_line_entry_points_remain_import_safe(script, as_module, tmp_path):
    command = [sys.executable]
    if as_module:
        command += ['-m', f'datavis_scripts.{script}']
    else:
        command += [str(ROOT / 'datavis_scripts' / f'{script}.py')]
    result = subprocess.run(command + ['--help'], cwd=ROOT if as_module else tmp_path, capture_output=True, text=True, check=True)
    assert '--pos_csv' in result.stdout
    assert '--neg_csv' in result.stdout


@pytest.mark.parametrize(('truth', 'scores', 'expected_x', 'expected_y', 'probability'), [
    ([0, 1, 0, 1], [5, 5, 5, 5], [5], [0.5], False),
    ([0, 1, 0, 1], [2, 4, 6, 8], [3, 7], [0.5, 0.5], False),
    ([0, 1, 0, 1], [0.1, 0.2, 0.3, 0.4], [0.15, 0.35], [0.5, 0.5], True),
    ([0, 1, 0, 1], [0.1, 0.2, 0.3, 0.4], [0.15, 0.35], [0.5, 0.5], False),
    ([0, 1, 0, 1], [5, np.inf, np.nan, 5], [5], [0.5], False),
    ([0, np.inf, 1, 1], [1, 2, 3, 4], [2, 4], [0.5, 1], False),
    ([], [], [], [], False),
    ([0, 1], [np.inf, np.nan], [], [], False),
])
def test_score_plot_preserves_coordinates_and_explicit_probability_mode(plot_modules, monkeypatch, tmp_path, truth, scores, expected_x, expected_y, probability):
    current, older = plot_modules
    captured = {}
    save = current.plt.Figure.savefig

    def capture_and_save(figure, path, **kwargs):
        axis = figure.axes[0]
        captured['lines'] = [(line.get_xdata(), line.get_ydata()) for line in axis.lines]
        captured['xlabel'] = axis.get_xlabel()
        return save(figure, path, **kwargs)

    monkeypatch.setattr(current.plt.Figure, 'savefig', capture_and_save)
    filename = tmp_path / 'score_curve.png'
    print(f'Writing to {filename}...')
    older.calibration_curve_plot(np.asarray(truth), np.asarray(scores), 2, filename, score_is_probability=probability)

    assert len(captured['lines']) == (2 if probability else 1)
    np.testing.assert_allclose(captured['lines'][-1][0], expected_x)
    np.testing.assert_allclose(captured['lines'][-1][1], expected_y)
    assert captured['xlabel'] == ('Predicted probability' if probability else 'Detection score (SNR)')
    if probability:
        np.testing.assert_array_equal(captured['lines'][0], [[0, 1], [0, 1]])
    print(f'Reading from {filename}...')
    assert np.ptp(current.plt.imread(filename)[..., :3]) > 0


@pytest.mark.parametrize('n_bins', [0, -1])
def test_score_plot_rejects_nonpositive_bin_counts(plot_modules, tmp_path, n_bins):
    current, _ = plot_modules
    with pytest.raises(ValueError, match='n_bins must be positive'):
        current.calibration_curve_plot(np.array([0, 1]), np.array([2, 3]), n_bins, tmp_path / 'unused.png')


@pytest.mark.parametrize('score', [-0.1, 1.1])
def test_score_plot_rejects_scores_outside_explicit_probability_support(plot_modules, tmp_path, score):
    current, _ = plot_modules
    with pytest.raises(ValueError, match='probabilities must lie between zero and one'):
        current.calibration_curve_plot(np.array([0, 1]), np.array([score, 0.5]), 2, tmp_path / 'unused.png', score_is_probability=True)


@pytest.mark.parametrize('module_index', [0, 1])
@pytest.mark.parametrize('typeplotback', ['white', 'dark'])
@pytest.mark.parametrize('kind', ['line', 'heatmap', 'confusion', 'score', 'corner'])
def test_classifier_plots_render_requested_theme(plot_modules, monkeypatch, tmp_path, module_index, typeplotback, kind):
    import inspect
    from matplotlib.colors import to_rgba
    from PIL import Image
    from tdpy.plotting import plot_background_colors

    module = plot_modules[module_index]
    background, foreground = plot_background_colors(typeplotback)
    captured = []
    save = module.plt.Figure.savefig

    def capture_and_save(figure, path, **kwargs):
        captured.append(figure)
        assert figure.get_facecolor() == to_rgba(background)
        for axis in figure.axes:
            assert axis.get_facecolor() == to_rgba(background)
            assert axis.xaxis.label.get_color() == foreground
            assert axis.yaxis.label.get_color() == foreground
            assert all(spine.get_edgecolor() == to_rgba(foreground) for spine in axis.spines.values())
        return save(figure, path, **kwargs)

    monkeypatch.setattr(module.plt.Figure, 'savefig', capture_and_save)
    filename = tmp_path / 'theme.png'
    values = np.array([1.0, 2.0, 3.0, 4.0])
    truth = np.array([0, 1, 0, 1])
    options = {'typeplotback': typeplotback}
    if kind == 'line':
        module.basic_line_plot(values, values, 'x', 'y', 'Title', filename, **options)
    elif kind == 'heatmap':
        module.basic_heatmap(np.array([[0.5]]), [0, 1], [0, 1], 'x', 'y', 'Title', filename, **options)
    elif kind == 'confusion':
        module.confusion_matrix_plot(2, 3, 5, 7, filename, **options)
    elif kind == 'score':
        module.calibration_curve_plot(truth, values, 2, filename, **options)
    else:
        if 'cell_inches' in inspect.signature(module.corner_heatmap).parameters:
            options['cell_inches'] = 2.4
        module.corner_heatmap({'x': values, 'y': values}, truth, truth, 2, 'recall', filename, log_params=[], **options)
    assert len(captured) == 1
    print(f'Reading from {filename}...')
    with Image.open(filename) as image:
        pixels = np.asarray(image.convert('RGB'))
        expected = tuple(int(channel * 255) for channel in to_rgba(background)[:3])
        assert tuple(pixels[0, 0]) == expected
        assert np.any(pixels != expected)


@pytest.mark.parametrize('script', ['recallplots', 'recallplots_old'])
@pytest.mark.parametrize('typeplotback', ['white', 'dark'])
def test_classifier_cli_themes_every_generated_plot(tmp_path, script, typeplotback):
    from PIL import Image

    values = np.arange(1.0, 5.0)
    columns = {
        'r_p': values,
        'r_s': values * 1e7,
        'a': values,
        'inc': values / 10,
        'period': values,
        'duration': values / 100,
        'mean': values / 1000,
    }
    positive = tmp_path / 'positive.csv'
    negative = tmp_path / 'negative.csv'
    print(f'Writing to {positive}...')
    pd.DataFrame(columns | {'snr': [2, 4, 5, 1]}).to_csv(positive, index=False)
    print(f'Writing to {negative}...')
    pd.DataFrame(columns | {'snr': [5, 1, 2, 6]}).to_csv(negative, index=False)
    output = tmp_path / 'plots'
    environment = os.environ.copy()
    environment['TDPY_VERBOSITY'] = '1'
    result = subprocess.run(
        [sys.executable, str(ROOT / 'datavis_scripts' / f'{script}.py'),
         '--pos_csv', str(positive), '--neg_csv', str(negative), '--out', str(output),
         '--bins', '2', '--typeplotback', typeplotback],
        cwd=tmp_path, env=environment, capture_output=True, text=True, check=True,
    )
    print(f'Reading from {output / "summary.txt"}...')
    assert 'TP=2, FP=2, FN=2, TN=2' in (output / 'summary.txt').read_text()
    images = sorted(output.glob('*.png'))
    assert len(images) == (32 if script == 'recallplots' else 52)
    for path in images:
        print(f'Reading from {path}...')
    output_lines = result.stdout.splitlines()
    assert output_lines[:2] == [f'Reading from {positive}...', f'Reading from {negative}...']
    written_paths = [line.removeprefix('Writing to ').removesuffix('...') for line in output_lines
                     if line.startswith('Writing to ')]
    assert len(written_paths) == len(list(output.iterdir()))
    assert set(written_paths) == {str(path) for path in output.iterdir()}
    expected = (0, 0, 0) if typeplotback == 'dark' else (255, 255, 255)
    for path in images:
        with Image.open(path) as image:
            pixels = np.asarray(image.convert('RGB'))
            assert tuple(pixels[0, 0]) == expected, path.name
            assert np.any(pixels != expected), path.name
