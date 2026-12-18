"""The global 9 km EASE-Grid 2.0 that SPL3SMP_E uses, and the study-area lattice on it.

EASE-Grid 2.0 global (EPSG:6933) is a cylindrical equal-area projection, so
the latitude of a cell depends only on its row and the longitude only on its
column. The 9 km grid has 1624 rows and 3856 columns; row 0 is the northern
edge and column 0 the western edge (180 degrees W).

Numbers checked against your own files
    Cell centres are 9,008.055 m apart and the western edge of column 0 is at
    x = -17,367,530.45 m. Your old lattice (built from the latitude and
    longitude stored in the files) sits exactly on these centres: its patched
    pixel west of Omaha lands on row 276.000, column 899.000.
    The user guide (Table 5) gives 9,024.31 m and calls -17,367,530.45 m a
    pixel centre; the files contradict both, so this module follows the files.
"""

from __future__ import annotations

import numpy as np
from pyproj import Transformer

EPSG = 6933
N_ROWS = 1624
N_COLS = 3856
X_WEST_EDGE_M = -17_367_530.44516138           # western edge of column 0
CELL_SIZE_M = 2 * -X_WEST_EDGE_M / N_COLS      # 9,008.055210146 m
Y_NORTH_EDGE_M = N_ROWS / 2 * CELL_SIZE_M      # 7,314,540.830638585 m, northern edge of row 0

_TO_LONLAT = Transformer.from_crs(EPSG, 4326, always_xy=True)
_TO_XY = Transformer.from_crs(4326, EPSG, always_xy=True)


def col_to_x(col):
    """x (m) of the centre of a global column."""
    return X_WEST_EDGE_M + (np.asarray(col) + 0.5) * CELL_SIZE_M


def row_to_y(row):
    """y (m) of the centre of a global row."""
    return Y_NORTH_EDGE_M - (np.asarray(row) + 0.5) * CELL_SIZE_M


def x_to_col(x):
    """Global column of an x (m), as a decimal number; a cell centre gives a whole number."""
    return (np.asarray(x) - X_WEST_EDGE_M) / CELL_SIZE_M - 0.5


def y_to_row(y):
    """Global row of a y (m), as a decimal number; a cell centre gives a whole number."""
    return (Y_NORTH_EDGE_M - np.asarray(y)) / CELL_SIZE_M - 0.5


def row_to_lat(row):
    """Latitude (degrees) of the centre of a global row."""
    y = row_to_y(row)
    _, lat = _TO_LONLAT.transform(np.zeros_like(y, dtype=float), y)
    return lat


def col_to_lon(col):
    """Longitude (degrees) of the centre of a global column."""
    x = col_to_x(col)
    lon, _ = _TO_LONLAT.transform(x, np.zeros_like(x, dtype=float))
    return lon


def lonlat_to_rowcol(lon, lat):
    """Global (row, column) of the cell that contains a point."""
    x, y = _TO_XY.transform(np.asarray(lon, dtype=float), np.asarray(lat, dtype=float))
    return np.floor(y_to_row(y) + 0.5).astype(int), np.floor(x_to_col(x) + 0.5).astype(int)


def lattice_in_bbox(bbox_lonlat: list[float]) -> tuple[np.ndarray, np.ndarray]:
    """Global rows and columns whose cell centres lie inside a box (edges included).

    bbox_lonlat is [west, south, east, north] in degrees. Because latitude
    depends only on the row and longitude only on the column, the lattice is
    every combination of the returned rows and columns.
    """
    west, south, east, north = bbox_lonlat
    rows = np.arange(N_ROWS)
    cols = np.arange(N_COLS)
    lat = row_to_lat(rows)
    lon = col_to_lon(cols)
    return rows[(lat >= south) & (lat <= north)], cols[(lon >= west) & (lon <= east)]
