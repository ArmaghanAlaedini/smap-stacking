"""Checks of the EASE-Grid 2.0 module against numbers known from earlier work.

Run from the repository folder:  pytest
"""

import numpy as np

from smapstack import grid

IOWA_BBOX = [-97.0, 40.0, -89.0, 44.0]


def test_cell_size_matches_files():
    assert abs(grid.CELL_SIZE_M - 9008.055210146) < 1e-6
    assert abs(grid.Y_NORTH_EDGE_M - 7314540.830638585) < 1e-3


def test_iowa_lattice_matches_old_lattice():
    """The old 01_smap_lattice.py lattice: 42 rows x 86 columns, 3,612 cells."""
    rows, cols = grid.lattice_in_bbox(IOWA_BBOX)
    assert rows.tolist() == list(range(247, 289))
    assert cols.tolist() == list(range(889, 975))


def test_old_patched_pixel_is_a_grid_centre():
    """The pixel the old script patched in, from the coordinates stored in the files."""
    x, y = -9264784.560657388, 4823813.511327039
    assert abs(grid.x_to_col(x) - 899) < 1e-3
    assert abs(grid.y_to_row(y) - 276) < 1e-3


def test_south_fork_cell():
    """South Fork network centroid (validation plan): row 263, column 927."""
    row, col = grid.lonlat_to_rowcol(-93.4077, 42.4225)
    assert (int(row), int(col)) == (263, 927)
    assert abs(grid.row_to_lat(263) - 42.4225) < 1e-3
    assert abs(grid.col_to_lon(927) - (-93.4077)) < 1e-3


def test_round_trip():
    rows = np.array([0, 263, 1623])
    cols = np.array([0, 927, 3855])
    assert np.allclose(grid.y_to_row(grid.row_to_y(rows)), rows)
    assert np.allclose(grid.x_to_col(grid.col_to_x(cols)), cols)
