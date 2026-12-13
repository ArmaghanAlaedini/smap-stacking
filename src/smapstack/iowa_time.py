"""Turn SMAP observation times (UTC) into Iowa local times and dates.

SMAP stores the observation time of each pixel in tb_time_utc as text, for
example "2018-07-15T00:05:12.345Z" (24 characters, UTC). This module reads that
text and converts it with a real time zone (America/Chicago), so the offset is
-6 hours on standard-time dates (CST) and -5 hours on daylight-saving dates
(CDT). The switch dates come from the time zone database, not from this code.

Why tb_time_utc and not tb_time_seconds: tb_time_utc is labelled UTC.
The user guide (p. 27) defines tb_time_seconds in Barycentric Dynamical Time,
which would put it about a minute off UTC, yet in the 2018-07-02 file it reads
as the same second as tb_time_utc. Using the field that says UTC avoids
depending on either reading.

Unreadable milliseconds: SMAP sometimes writes "***" in place of the
milliseconds (2018-07-02 AM, one pixel: "2018-07-02T12:24:53.***Z"). This is
what a fixed 3-digit number field prints when the value overflows, most likely
milliseconds that rounded up to 1000. Such times are read with .000. That can be
up to one second early, but never moves a pixel to another date, because
rounding down stays inside the same second.
"""

from __future__ import annotations

import netCDF4
import numpy as np
import pandas as pd

UTC_TEXT_FORMAT = "%Y-%m-%dT%H:%M:%S.%fZ"
UNREADABLE_MS = ".***Z"


def read_time_text(variable: netCDF4.Variable) -> np.ndarray:
    """tb_time_utc as an array of Python strings with the shape of the grid.

    netCDF files can store text two ways: as a string variable, or as an array
    of single characters with one extra dimension (24 here). Both are handled.
    """
    variable.set_auto_mask(False)
    values = variable[:]
    if variable.dtype is str:                                   # string variable
        return np.asarray(values, dtype=object).astype(str)
    if values.dtype.kind == "S" and values.dtype.itemsize == 1:  # array of characters
        return netCDF4.chartostring(values).astype(str)
    if values.dtype.kind in ("S", "U"):                          # fixed-length text
        return np.char.decode(values) if values.dtype.kind == "S" else values
    raise TypeError(f"{variable.name} is stored as {values.dtype}, which is not text")


def parse_utc(text: np.ndarray) -> np.ndarray:
    """UTC text -> datetime64[ms] (UTC, without zone). Text that is not a time gives NaT.

    "***" in place of the milliseconds is read as .000 (see the module notes).
    """
    flat = pd.Series(text.ravel()).str.replace(UNREADABLE_MS, ".000Z", regex=False)
    times = pd.to_datetime(flat, format=UTC_TEXT_FORMAT, errors="coerce")
    return times.to_numpy(dtype="datetime64[ms]").reshape(text.shape)


def count_unreadable_ms(text: np.ndarray) -> int:
    """How many times have "***" in place of the milliseconds."""
    return int(np.char.endswith(text.astype(str), UNREADABLE_MS).sum())


def to_local(utc: np.ndarray, time_zone: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert UTC times to local clock time in time_zone.

    Returns, all with the shape of utc:
        local_time    datetime64[ms], local clock time (NaT where utc is NaT)
        offset_hours  int8, local minus UTC in hours (-6 for CST, -5 for CDT; 0 where NaT)
        local_date    datetime64[D], local calendar date (NaT where utc is NaT)
    """
    series = pd.Series(utc.ravel()).dt.tz_localize("UTC").dt.tz_convert(time_zone)
    local_time = series.dt.tz_localize(None).to_numpy(dtype="datetime64[ms]")
    offset = (local_time - utc.ravel()) / np.timedelta64(1, "h")
    offset_hours = np.where(np.isnan(offset), 0, offset).astype(np.int8)
    local_date = local_time.astype("datetime64[D]")
    shape = utc.shape
    return local_time.reshape(shape), offset_hours.reshape(shape), local_date.reshape(shape)
