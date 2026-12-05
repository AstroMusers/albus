import os
import ast
import subprocess
import sys
from pathlib import Path

import pandas as pd
import numpy as np
import pytest
from tdpy.verbosity import print


def test_multiplot_binned_summaries_reuse_midpoint_kernel():
    from unittest.mock import Mock
    from tdpy.numerics import bin_centers_from_edges

    source = Path(__file__).resolve().parents[1] / 'datavis_scripts/multiplot.py'
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef)
             and node.name in {'binned_summary', 'compute_2d_grid'}]
    shared = Mock(wraps=bin_centers_from_edges)
    namespace = {'np': np, 'bin_centers_from_edges': shared}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), 'exec'), namespace)
    x = np.array([0., 0.5, 1., 1.5, 2.])
    y = np.array([0., 0.5, 1., 1.5, 2.])
    z = np.array([1., 2., 3., 4., 5.])
    centers, means, counts, edges = namespace['binned_summary'](x, z, n_bins=2)
    np.testing.assert_array_equal(centers, 0.5 * (edges[:-1] + edges[1:]))
    np.testing.assert_array_equal(means, [1.5, 3.5])
    np.testing.assert_array_equal(counts, [2, 2])
    x_edges, y_edges, x_centers, y_centers, grid, counts_2d = namespace['compute_2d_grid'](x, y, z, nx=2, ny=2)
    np.testing.assert_array_equal(x_centers, 0.5 * (x_edges[:-1] + x_edges[1:]))
    np.testing.assert_array_equal(y_centers, 0.5 * (y_edges[:-1] + y_edges[1:]))
    np.testing.assert_array_equal(grid, [[1.5, np.nan], [np.nan, 3.5]])
    np.testing.assert_array_equal(counts_2d, [[2, 0], [0, 2]])
    assert shared.call_count == 3


@pytest.mark.parametrize("verbosity", ["0", "1"])
def test_multiplot_narrates_csv_and_png_paths(tmp_path, verbosity):
    data_directory = tmp_path / "data_outputs"
    output_directory = data_directory / "run6analysis"
    output_directory.mkdir(parents=True)
    input_path = data_directory / "injected_transits_output6.csv"
    values = range(12)
    print(f"Writing to {input_path}...")
    pd.DataFrame(
        {
            "r_s": [10.0] * 12,
            "r_p": [1.0 + index / 10 for index in values],
            "P_days": [2.0 + index for index in values],
            "inc": [80.0 + index for index in values],
            "snr": [1.0 + index for index in values],
        }
    ).to_csv(input_path, index=False)
    repository_path = Path(__file__).resolve().parents[1]
    environment = os.environ.copy()
    python_paths = [str(repository_path / "datavis_scripts")]
    if environment.get("PYTHONPATH"):
        python_paths.append(environment["PYTHONPATH"])
    environment.update(
        {
            "MPLBACKEND": "Agg",
            "PYTHONPATH": os.pathsep.join(python_paths),
            "TDPY_VERBOSITY": verbosity,
        }
    )
    result = subprocess.run(
        [sys.executable, "-c", "import multiplot"],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        check=True,
        text=True,
    )

    output_path = output_directory / "snr_vs_parameters_smooth_summary6.png"
    assert output_path.is_file()
    assert output_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    if verbosity == "0":
        assert result.stdout == ""
    else:
        assert result.stdout.splitlines() == [
            "Reading from data_outputs/injected_transits_output6.csv...",
            "Loaded file: data_outputs/injected_transits_output6.csv  (rows: 12)",
            "Dropped 0 rows with invalid/missing snr or parameters. Remaining rows: 12",
            "Writing to data_outputs/run6analysis/snr_vs_parameters_smooth_summary6.png...",
            "Done: single figure with 6 subplots generated. Adjust input_csv, n_bins_1d, n_bins_2d, sigma as needed.",
        ]