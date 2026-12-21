"""Naming rules of the raw SPL3SMP_E files.

Each raw file is one UTC day of NASA SMAP Enhanced L3 radiometer soil moisture
(SPL3SMP_E), subset to the study box by NASA Harmony. A file holds two
retrievals in separate groups:
    Soil_Moisture_Retrieval_Data_AM   morning pass (descending, ~6 AM local solar time)
    Soil_Moisture_Retrieval_Data_PM   evening pass (ascending, ~6 PM local solar time)
The PM group has the same variables as the AM group with "_pm" added to each
name (soil_moisture -> soil_moisture_pm).

The date in the file name is a UTC date, not a local one. Over Iowa, for
example, the UTC day ends during the evening pass, so some PM pixels of file D
were observed on the Iowa evening of D-1 (see local_time.py).
"""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass
from pathlib import Path

import netCDF4
import numpy as np

# Example: SMAP_L3_SM_P_E_20150509_R19240_001_subsetted.nc4
#   20150509  UTC date
#   R19240    CRID, the NSIDC processing release
#   001       NSIDC counter, raised when a day is reprocessed in the same release
FILE_NAME_PATTERN = re.compile(
    r"^SMAP_L3_SM_P_E_(?P<date>\d{8})_(?P<crid>R\d{5})_(?P<counter>\d{3})(_subsetted)?\.nc4$"
)

PASSES = ("am", "pm")

# Variables that say when and where each pixel was observed. Step 01 uses them
# to place the pixels and stores the result in its own variables, so they are
# not copied into the cube.
PLACEMENT_VARIABLES = ("tb_time_utc", "EASE_row_index", "EASE_column_index")

# Fill values of SPL3SMP_E by data type (user guide, Table A-1), used only when
# a variable has no _FillValue attribute of its own.
DOCUMENTED_FILL = {"f": -9999.0, "u2": 65534, "u1": 254}


@dataclass(frozen=True)
class RawFileName:
    """What the name of a raw file says about it."""

    path: Path
    date: dt.date             # UTC date
    crid: str
    counter: int


def parse_file_name(path: Path) -> RawFileName | None:
    """Read date, CRID and counter from a raw file name. None if the name does not match."""
    match = FILE_NAME_PATTERN.match(path.name)
    if match is None:
        return None
    return RawFileName(
        path=path,
        date=dt.datetime.strptime(match["date"], "%Y%m%d").date(),
        crid=match["crid"],
        counter=int(match["counter"]),
    )


def cube_variables(study: dict) -> list[str]:
    """Variables step 01 copies into the cube: every one in smap.variables except the placement ones."""
    return [name for name in study["smap"]["variables"] if name not in PLACEMENT_VARIABLES]


def group_name(pass_name: str) -> str:
    """Group of one pass, e.g. "am" -> "Soil_Moisture_Retrieval_Data_AM"."""
    _check_pass(pass_name)
    return f"Soil_Moisture_Retrieval_Data_{pass_name.upper()}"


def variable_name(base_name: str, pass_name: str) -> str:
    """Name of a variable in one pass, e.g. ("soil_moisture", "pm") -> "soil_moisture_pm"."""
    _check_pass(pass_name)
    return base_name if pass_name == "am" else f"{base_name}_pm"


def _check_pass(pass_name: str) -> None:
    if pass_name not in PASSES:
        raise ValueError(f"pass must be one of {PASSES}, got {pass_name!r}")


def read_values(variable: netCDF4.Variable) -> np.ma.MaskedArray:
    """All stored values of a variable, with only the fill value masked.

    By default netCDF4 also hides values outside a variable's valid_min and
    valid_max. That is switched off here, because those bounds are not always
    right for this product (the user guide gives 963 as the largest
    EASE_column_index, but Iowa reaches column 974) and because no value should
    be dropped without a decision. Values outside the valid range stay visible
    and are reported by the scripts.
    """
    variable.set_auto_mask(False)
    values = np.asarray(variable[:])
    fill = getattr(variable, "_FillValue", None)
    if fill is None:
        key = "f" if values.dtype.kind == "f" else f"{values.dtype.kind}{values.dtype.itemsize}"
        fill = DOCUMENTED_FILL.get(key)
    mask = np.zeros(values.shape, dtype=bool) if fill is None else (values == fill)
    if values.dtype.kind == "f":
        mask |= np.isnan(values)
    masked = np.ma.masked_array(values, mask=mask)
    if fill is not None:
        masked.fill_value = fill
    return masked
