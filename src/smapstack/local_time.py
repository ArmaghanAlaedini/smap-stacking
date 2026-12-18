"""Turn SMAP observation times (UTC) into local times and dates of the study area.

SMAP stores the observation time of each pixel in tb_time_utc as text, for
example "2018-07-15T00:05:12.345Z" (24 characters, UTC). This module reads that
text and converts it with the time zone of study.yaml (for Iowa America/Chicago:
-6 hours on standard-time dates, CST, and -5 hours on daylight-saving dates,
CDT). The switch dates come from the time zone database, not from this code.
Offsets are kept in minutes, because some zones are not whole hours from UTC
(Asia/Kolkata is +5:30).

Raw files are named by UTC date, and a local date can take pixels from the UTC
file of the same date, the date before or the date after. Which files a pass
needs is read from the data (needed_file_offsets) rather than assumed, so the
same code works west and east of Greenwich. Over Iowa: the morning pass of
local date D is in UTC file D; the evening pass is in UTC files D and D+1.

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

from collections.abc import Container, Iterable

import netCDF4
import numpy as np
import pandas as pd

UTC_TEXT_FORMAT = "%Y-%m-%dT%H:%M:%S.%fZ"
UNREADABLE_MS = ".***Z"
NO_OFFSET = np.iinfo(np.int16).min          # offset_minutes where there is no observation
ONE_DAY = np.timedelta64(1, "D")

# Whether the UTC files a local date and pass needs are there (codes stored in the cube)
FILE_STATUS_MEANINGS = [
    "all_needed_utc_files_present",     # 0
    "some_needed_utc_files_missing",    # 1  the pass may be incomplete
    "all_needed_utc_files_missing",     # 2
]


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
        local_time      datetime64[ms], local clock time (NaT where utc is NaT)
        offset_minutes  int16, local minus UTC in minutes (-360 CST, -300 CDT, +330 India;
                        NO_OFFSET where utc is NaT, so 0 can mean UTC itself)
        local_date      datetime64[D], local calendar date (NaT where utc is NaT)
    """
    series = pd.Series(utc.ravel()).dt.tz_localize("UTC").dt.tz_convert(time_zone)
    local_time = series.dt.tz_localize(None).to_numpy(dtype="datetime64[ms]")
    offset = (local_time - utc.ravel()) / np.timedelta64(1, "m")
    offset_minutes = np.where(np.isnan(offset), NO_OFFSET, offset).astype(np.int16)
    local_date = local_time.astype("datetime64[D]")
    shape = utc.shape
    return local_time.reshape(shape), offset_minutes.reshape(shape), local_date.reshape(shape)


def offset_text(minutes: int) -> str:
    """UTC offset as people write it: -300 -> "UTC-5", 330 -> "UTC+5:30", 0 -> "UTC+0"."""
    sign = "-" if minutes < 0 else "+"
    hours, rest = divmod(abs(int(minutes)), 60)
    return f"UTC{sign}{hours}" + (f":{rest:02d}" if rest else "")


def needed_file_offsets(offsets_seen: Iterable[int]) -> list[int]:
    """UTC files a pass needs, as days from the local date (file date - local date).

    offsets_seen are the file offsets of the pixels actually observed in that
    pass (for Iowa: AM [0], PM [0, 1]). If a pass has no observation at all,
    only the file of the same date is assumed.
    """
    found = sorted({int(o) for o in offsets_seen})
    return found or [0]


def file_status(dates: np.ndarray, offsets: list[int], available: Container) -> np.ndarray:
    """Code of FILE_STATUS_MEANINGS for each local date, given the file offsets one pass needs.

    available holds the UTC dates (datetime.date) that have a raw file.
    """
    status = np.empty(len(dates), dtype=np.int8)
    for n, day in enumerate(dates.astype("datetime64[D]")):
        found = [(day + o * ONE_DAY).astype(object) in available for o in offsets]
        status[n] = 0 if all(found) else (2 if not any(found) else 1)
    return status
