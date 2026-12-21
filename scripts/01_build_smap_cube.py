#!/usr/bin/env python3
"""
01_build_smap_cube.py

Turn the daily raw SMAP files (one per UTC date) into one NetCDF file per
year, organized by local calendar date of the study area.

How a pixel finds its local date
    Every pixel carries its own observation time (tb_time_utc). The script
    converts it to local time with the time zone of study.yaml (daylight
    saving follows the date) and stores the pixel under that local date.
    A local date can therefore take pixels from the UTC file of the same
    date, the date before (east of Greenwich) or the date after (west of it),
    so local date D is built from UTC files D-1, D and D+1. Over Iowa:
        AM pixels of UTC file D                       -> local date D, morning
        PM pixels of UTC file D, before 00:00 UTC     -> local date D, evening
        PM pixels of UTC file D, from 00:00 UTC on    -> local date D-1, evening

Which UTC files a pass needs
    Read from the data, not assumed: the file offsets (file date minus local
    date) of the pixels each pass actually has in the year. Over Iowa that
    gives AM: same date; PM: same date and next date. source_status then says,
    for each local date and pass, whether all, some or none of those files exist.

What is kept unchanged
    Every variable in study.yaml smap.variables (the TB targets, their flags,
    the surface flags, the inputs of SMAP's retrieval and SMAP's soil moisture)
    is copied as stored, except tb_time_utc, EASE_row_index and
    EASE_column_index, which place the pixels. Only fill values become
    missing. No flag, range or temperature rule is applied here; that is step 02.

Checks (the script stops with a message if one fails)
    - the inventory (step 00) lists no date with two files, no other CRID and
      no unreadable file;
    - every file covers the same window of the global grid;
    - every pixel with a target value (smap.targets) has an observation time;
    - every pixel falls on a local date at most one day from its file's date
      (if not, time_zone in study.yaml does not fit the area);
    - no two retrievals land on the same cell, date and pass;
    - each file's count of every target equals the count in the inventory.

Inputs
    raw SPL3SMP_E files (config/paths.yaml: raw_smap)
    <data_root>/00_inventory/raw_files.csv
    config/study.yaml: area, smap, time_zone, lattice, period

Outputs, in <data_root>/01_smap_cube/ (<area> is area.name in study.yaml)
    smap_<area>_<year>.nc     cube of one year (layout below)
    files_<year>.csv          one row per UTC file read: where its pixels went
    summary_<year>.txt        totals and checks in plain text
    run_info.txt, study_used.yaml

Layout of smap_<area>_<year>.nc
    dimensions   date (local), pass (am, pm), y (lattice rows), x (lattice columns)
    tb_h_corrected, tb_v_corrected, ...  (date, pass, y, x)  every copied variable, as in the raw files
    obs_time_local      (date, pass, y, x)  local clock time of the observation
    utc_offset_minutes  (date, pass, y, x)  local time minus UTC (Iowa: -360 CST, -300 CDT)
    source_file_offset  (date, pass, y, x)  date of the raw file minus local date:
                                            -1 previous date, 0 same date, 1 next date
    source_status       (date, pass)        whether the UTC files the pass needs exist
    coordinates          x, y (EASE-Grid 2.0 m), ease_row, ease_col, lat (y), lon (x), crs

Run
    python scripts/01_build_smap_cube.py                  every year of the period
    python scripts/01_build_smap_cube.py --years 2018     one year (or several: --years 2018 2019)
"""

from __future__ import annotations

import argparse
import datetime as dt
from dataclasses import dataclass, field
from pathlib import Path

import netCDF4
import numpy as np
import pandas as pd
import xarray as xr
from pyproj import CRS

from smapstack import grid
from smapstack.config import Config, cube_file_name, git_commit, load_config, period, period_years, write_run_info
from smapstack.local_time import (FILE_STATUS_MEANINGS, NO_OFFSET, count_unreadable_ms, file_status,
                                  needed_file_offsets, parse_utc, read_time_text, to_local)
from smapstack.reporting import date_ranges
from smapstack.smap_raw import PLACEMENT_VARIABLES, cube_variables, group_name, read_values, variable_name

STEP = "01_smap_cube"
INVENTORY_STEP = "00_inventory"
ONE_DAY = np.timedelta64(1, "D")
NO_SOURCE = np.int8(-128)            # source_file_offset where there is no observation

# Where an observed pixel of a raw file went. The counts add up to n_observed.
DESTINATIONS = ["placed", "outside_lattice", "other_year", "before_start", "after_end"]


class StepError(Exception):
    """An assumption of this step does not hold; the message says which."""


def main() -> None:
    args = parse_args()
    cfg = load_config()
    study = cfg.study
    check_settings(study)

    out_dir = cfg.output_dir(STEP)
    write_run_info(cfg, out_dir)

    inventory = read_inventory(cfg)
    files_by_date = {d: cfg.raw_smap / name for d, name in zip(inventory["date"], inventory["file_name"])}
    lattice_rows, lattice_cols = grid.lattice_in_bbox(study["area"]["bbox_lonlat"])
    template = find_template(sorted(files_by_date.items()), study)

    start, end = (np.datetime64(day, "D") for day in period(study))
    years = args.years or period_years(study)
    outside = [y for y in years if y not in period_years(study)]
    if outside:
        raise StepError(f"--years {outside} lie outside the period {start} to {end} (study.yaml)")

    for year in years:
        print(f"building {year}")
        build_year(year, start, end, files_by_date, inventory, lattice_rows, lattice_cols,
                   template, cfg, out_dir)
    print(f"Outputs written to {out_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the SMAP cubes by local date.")
    parser.add_argument("--years", type=int, nargs="+", default=None,
                        help="years to build (default: every year of the period in study.yaml)")
    return parser.parse_args()


def check_settings(study: dict) -> None:
    if study.get("lattice") != "centres_in_bbox":
        raise StepError(f"lattice: {study.get('lattice')!r} is not supported; use centres_in_bbox")
    missing = [name for name in PLACEMENT_VARIABLES if name not in study["smap"]["variables"]]
    if missing:
        raise StepError(f"smap.variables must list {missing}: step 01 places each pixel with them")


# ---------------------------------------------------------------- inventory

def read_inventory(cfg: Config) -> pd.DataFrame:
    """raw_files.csv of step 00, after checking that it allows a clean build."""
    path = cfg.data_root / INVENTORY_STEP / "raw_files.csv"
    if not path.is_file():
        raise StepError(f"{path} not found. Run scripts/00_inventory_raw.py first.")
    inventory = pd.read_csv(path, dtype={"error": "string"})
    inventory["error"] = inventory["error"].fillna("")          # a file that read fine has no error text
    inventory["date"] = pd.to_datetime(inventory["date"]).dt.date

    problems = []
    repeated = inventory[inventory.duplicated("date", keep=False)]
    if not repeated.empty:
        problems.append("dates with more than one file: " + ", ".join(sorted(repeated["file_name"])))
    other_crid = inventory[inventory["crid"] != cfg.study["smap"]["crid"]]
    if not other_crid.empty:
        problems.append("files with another CRID: " + ", ".join(other_crid["file_name"]))
    unreadable = inventory[inventory["error"] != ""]
    if not unreadable.empty:
        problems.append("files that could not be read: " + ", ".join(unreadable["file_name"]))
    if problems:
        raise StepError("The inventory shows files that need a decision before building:\n  "
                        + "\n  ".join(problems))
    return inventory.set_index(inventory["date"], drop=False)


# ---------------------------------------------------------------- reading raw files

@dataclass
class RawPass:
    """One pass of one raw file, on the raw grid window."""
    data: dict[str, np.ma.MaskedArray]
    units: dict[str, str]               # units attribute of each variable in the raw file
    time_text: np.ndarray
    window: tuple[int, int] | None      # global (row, col) of the window's first cell, None if no pixel says


@dataclass
class Template:
    """What every raw file is expected to look like (taken from the first file with located pixels)."""
    window: tuple[int, int]
    shape: tuple[int, int]
    dtypes: dict[str, np.dtype] = field(default_factory=dict)
    fills: dict[str, object] = field(default_factory=dict)
    units: dict[str, str] = field(default_factory=dict)


def read_raw_file(path: Path, study: dict) -> dict[str, RawPass]:
    """Read the variables step 01 needs from both passes of one raw file."""
    passes = {}
    with netCDF4.Dataset(path, mode="r") as dataset:
        for pass_name in study["smap"]["passes"]:
            group = dataset.groups[group_name(pass_name)]

            def get(base_name: str) -> netCDF4.Variable:
                name = variable_name(base_name, pass_name)
                if name not in group.variables:
                    raise StepError(f"{path.name}: {name} not found. Rerun step 00 to see which files lack it.")
                return group.variables[name]

            data = {name: read_values(get(name)) for name in cube_variables(study)}
            units = {name: str(getattr(get(name), "units", "")) for name in data}
            time_text = read_time_text(get("tb_time_utc"))
            window = window_of(read_values(get("EASE_row_index")), read_values(get("EASE_column_index")), path)
            first_target = study["smap"]["targets"][0]
            shape = data[first_target].shape
            if time_text.shape != shape:
                raise StepError(f"{path.name} {pass_name}: tb_time_utc has shape {time_text.shape}, "
                                f"{first_target} {shape}")
            passes[pass_name] = RawPass(data=data, units=units, time_text=time_text, window=window)
    return passes


def window_of(rows: np.ma.MaskedArray, cols: np.ma.MaskedArray, path: Path) -> tuple[int, int] | None:
    """Global (row, col) of the window's first cell, from the EASE index of every located pixel."""
    i, j = np.nonzero(~np.ma.getmaskarray(rows) & ~np.ma.getmaskarray(cols))
    if i.size == 0:
        return None
    first_rows = rows.data[i, j].astype(int) - i
    first_cols = cols.data[i, j].astype(int) - j
    if (first_rows != first_rows[0]).any() or (first_cols != first_cols[0]).any():
        raise StepError(f"{path.name}: EASE_row_index / EASE_column_index do not step by one cell "
                        "per array position, so the file is not a plain window of the 9 km grid")
    return int(first_rows[0]), int(first_cols[0])


def find_template(files: list[tuple[dt.date, Path]], study: dict) -> Template:
    """Window, shape and data types from the first file that has located pixels."""
    for _, path in files:
        for raw in read_raw_file(path, study).values():
            if raw.window is not None:
                template = Template(window=raw.window, shape=raw.data[study["smap"]["targets"][0]].shape)
                for name, values in raw.data.items():
                    template.dtypes[name] = values.dtype
                    template.fills[name] = np.nan if values.dtype.kind == "f" else values.fill_value
                    template.units[name] = raw.units[name]
                return template
    raise StepError("No raw file has a single located pixel (EASE_row_index), so the grid window is unknown")


# ---------------------------------------------------------------- one year

def build_year(year: int, start: np.datetime64, end: np.datetime64, files_by_date: dict,
               inventory: pd.DataFrame, lattice_rows: np.ndarray, lattice_cols: np.ndarray,
               template: Template, cfg: Config, out_dir: Path) -> None:
    study = cfg.study
    passes = study["smap"]["passes"]
    first = max(start, np.datetime64(f"{year}-01-01", "D"))
    last = min(end, np.datetime64(f"{year}-12-31", "D"))
    dates = np.arange(first, last + ONE_DAY, dtype="datetime64[D]")
    shape = (len(dates), len(passes), len(lattice_rows), len(lattice_cols))

    cube = {name: np.full(shape, template.fills[name], dtype=template.dtypes[name])
            for name in cube_variables(study)}
    obs_time_local = np.full(shape, np.datetime64("NaT", "ms"))
    utc_offset = np.full(shape, NO_OFFSET, dtype=np.int16)
    source_offset = np.full(shape, NO_SOURCE, dtype=np.int8)

    # Local dates first..last can take pixels from the UTC files first-1..last+1.
    report = []
    for file_date in np.arange(first - ONE_DAY, last + 2 * ONE_DAY, dtype="datetime64[D]"):
        path = files_by_date.get(file_date.astype(object))
        if path is None:
            continue
        raw = read_raw_file(path, study)
        row = {"utc_file_date": str(file_date), "file_name": path.name}
        for k, pass_name in enumerate(passes):
            counts = place_pass(raw[pass_name], pass_name, k, file_date, path, dates, start, end,
                                lattice_rows, lattice_cols, template, study,
                                cube, obs_time_local, utc_offset, source_offset)
            for target in study["smap"]["targets"]:
                expected = inventory.loc[file_date.astype(object), f"{pass_name}_n_{target}"]
                if counts[f"n_{target}"] != expected:
                    raise StepError(f"{path.name} {pass_name}: {counts[f'n_{target}']} {target} values here, "
                                    f"{expected} in the inventory. Rerun step 00, then this step.")
            row.update({f"{pass_name}_{key}": value for key, value in counts.items()})
        report.append(row)

    needs = {pass_name: needed_file_offsets(np.unique(source_offset[:, k][source_offset[:, k] != NO_SOURCE]))
             for k, pass_name in enumerate(passes)}
    status = np.stack([file_status(dates, needs[p], files_by_date) for p in passes], axis=1)
    dataset = to_dataset(dates, passes, lattice_rows, lattice_cols, cube, obs_time_local,
                         utc_offset, source_offset, status, needs, template, study, cfg)
    write_netcdf(dataset, out_dir / cube_file_name(study, year), template)

    files = pd.DataFrame(report)
    files.to_csv(out_dir / f"files_{year}.csv", index=False)
    summary = build_summary(year, dates, passes, files, status, needs, cube, template, files_by_date,
                            lattice_rows, lattice_cols, study)
    (out_dir / f"summary_{year}.txt").write_text(summary)
    print(summary)


def place_pass(raw: RawPass, pass_name: str, k: int, file_date: np.datetime64, path: Path,
               dates: np.ndarray, start: np.datetime64, end: np.datetime64,
               lattice_rows: np.ndarray, lattice_cols: np.ndarray, template: Template, study: dict,
               cube: dict, obs_time_local: np.ndarray, utc_offset: np.ndarray,
               source_offset: np.ndarray) -> dict[str, int]:
    """Put the observed pixels of one pass of one UTC file on their local dates. Returns counts."""
    label = f"{path.name} {pass_name.upper()}"
    targets = study["smap"]["targets"]
    if raw.window is not None and raw.window != template.window:
        raise StepError(f"{label}: grid window starts at {raw.window}, other files at {template.window}")
    if raw.data[targets[0]].shape != template.shape:
        raise StepError(f"{label}: grid shape {raw.data[targets[0]].shape}, other files {template.shape}")

    utc = parse_utc(raw.time_text)
    local_time, offset, local_date = to_local(utc, study["time_zone"])
    observed = ~np.isnat(utc)
    has_value = {target: ~np.ma.getmaskarray(raw.data[target]) for target in targets}

    for target, present in has_value.items():
        if (present & ~observed).any():
            raise StepError(f"{label}: {int((present & ~observed).sum())} pixels have {target} "
                            "but no readable observation time")
    off_date = observed & ~np.isin(local_date, [file_date - ONE_DAY, file_date, file_date + ONE_DAY])
    if off_date.any():
        example = local_time[off_date][0]
        raise StepError(f"{label}: {int(off_date.sum())} pixels fall more than one day from the file's "
                        f"date (for example observed {example} local time). Check time_zone in study.yaml.")

    # Raw window position -> lattice position.
    row0, col0 = template.window
    y_index = row0 + np.arange(template.shape[0]) - lattice_rows[0]
    x_index = col0 + np.arange(template.shape[1]) - lattice_cols[0]
    in_lattice = ((y_index >= 0) & (y_index < len(lattice_rows)))[:, None] \
        & ((x_index >= 0) & (x_index < len(lattice_cols)))[None, :]

    in_year = (local_date >= dates[0]) & (local_date <= dates[-1])
    where = {
        "placed": observed & in_lattice & in_year,
        "outside_lattice": observed & ~in_lattice,
        "before_start": observed & in_lattice & (local_date < start),
        "after_end": observed & in_lattice & (local_date > end),
    }
    where["other_year"] = observed & in_lattice & ~in_year & ~where["before_start"] & ~where["after_end"]

    i, j = np.nonzero(where["placed"])
    d = ((local_date[i, j] - dates[0]) // ONE_DAY).astype(int)
    y, x = y_index[i], x_index[j]
    if (~np.isnat(obs_time_local[d, k, y, x])).any():
        raise StepError(f"{label}: some pixels land on a cell, date and pass that already hold a retrieval")
    for name, values in raw.data.items():
        cube[name][d, k, y, x] = values.filled(template.fills[name])[i, j]
    obs_time_local[d, k, y, x] = local_time[i, j]
    utc_offset[d, k, y, x] = offset[i, j]
    source_offset[d, k, y, x] = ((file_date - local_date[i, j]) // ONE_DAY).astype(np.int8)

    counts = {"n_observed": int(observed.sum())}
    counts.update({f"n_{name}": int(mask.sum()) for name, mask in where.items()})
    counts["n_local_date_before_file"] = int((observed & in_lattice & (local_date == file_date - ONE_DAY)).sum())
    counts["n_local_date_after_file"] = int((observed & in_lattice & (local_date == file_date + ONE_DAY)).sum())
    for target, present in has_value.items():
        counts[f"n_{target}"] = int(present.sum())
        counts[f"n_{target}_placed"] = int((present & where["placed"]).sum())
    counts["n_time_ms_unreadable"] = count_unreadable_ms(raw.time_text)
    return counts


# ---------------------------------------------------------------- writing

def to_dataset(dates, passes, lattice_rows, lattice_cols, cube, obs_time_local, utc_offset,
               source_offset, status, needs, template, study, cfg) -> xr.Dataset:
    dims = ("date", "pass", "y", "x")
    data_vars = {}
    for name, values in cube.items():
        attrs = {
            "long_name": f"{name} from SPL3SMP_E, copied unchanged",
            "source_variable": f"{name} (AM group) / {name}_pm (PM group)",
            "grid_mapping": "crs",
        }
        if template.units.get(name):
            attrs["units"] = template.units[name]
        data_vars[name] = (dims, values, attrs)
    data_vars["obs_time_local"] = (dims, obs_time_local, {
        "long_name": f"observation time of the pixel, local clock time ({study['time_zone']})",
        "comment": "UTC = obs_time_local - utc_offset_minutes. Where SMAP wrote *** for the "
                   "milliseconds, the time is stored with .000 (at most 1 s early).",
        "grid_mapping": "crs",
    })
    data_vars["utc_offset_minutes"] = (dims, utc_offset, {
        "long_name": "local time minus UTC, minutes (Iowa: -360 CST, -300 CDT); missing where no observation",
        "grid_mapping": "crs",
    })
    data_vars["source_file_offset"] = (dims, source_offset, {
        "long_name": "UTC date of the raw file minus local date, days (-1 previous date, 0 same date, "
                     "1 next date); missing where no observation",
        "grid_mapping": "crs",
    })
    data_vars["source_status"] = (("date", "pass"), status, {
        "long_name": "whether the raw UTC files this local date and pass needs exist",
        "flag_values": np.arange(len(FILE_STATUS_MEANINGS), dtype=np.int8),
        "flag_meanings": " ".join(FILE_STATUS_MEANINGS),
        "comment": "files needed, as days from the local date, read from this year's data: "
                   + "; ".join(f"{p}: {needs[p]}" for p in passes),
    })
    data_vars["crs"] = ((), np.int8(0), CRS.from_epsg(grid.EPSG).to_cf())

    coords = {
        "date": ("date", dates.astype("datetime64[ns]"), {"long_name": f"local calendar date ({study['time_zone']})"}),
        "pass": ("pass", np.array(passes)),
        "y": ("y", grid.row_to_y(lattice_rows), {"units": "m", "standard_name": "projection_y_coordinate"}),
        "x": ("x", grid.col_to_x(lattice_cols), {"units": "m", "standard_name": "projection_x_coordinate"}),
        "ease_row": ("y", lattice_rows.astype(np.int16), {"long_name": "row on the global 9 km EASE-Grid 2.0"}),
        "ease_col": ("x", lattice_cols.astype(np.int16), {"long_name": "column on the global 9 km EASE-Grid 2.0"}),
        "lat": ("y", grid.row_to_lat(lattice_rows), {"units": "degrees_north", "long_name": "latitude of cell centres"}),
        "lon": ("x", grid.col_to_lon(lattice_cols), {"units": "degrees_east", "long_name": "longitude of cell centres"}),
    }
    attrs = {
        "title": f"SMAP {study['smap']['product']} brightness temperature, flags and retrieval fields "
                 f"over {study['area']['name']}, arranged by local calendar date",
        "targets": " ".join(study["smap"]["targets"]),
        "product": f"{study['smap']['product']} {study['smap']['crid']}",
        "time_zone": study["time_zone"],
        "local_date_rule": "each pixel is placed on the local date of its own tb_time_utc",
        "lattice": f"{study['lattice']} {study['area']['bbox_lonlat']}",
        "created_by": "scripts/01_build_smap_cube.py",
        "git_commit": git_commit(),
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "raw_folder": str(cfg.raw_smap),
    }
    return xr.Dataset(data_vars=data_vars, coords=coords, attrs=attrs)


def write_netcdf(dataset: xr.Dataset, path: Path, template: Template) -> None:
    """Write compressed (lossless) NetCDF. It goes to a temporary name first, so a
    crash never leaves a half-written file under the real name."""
    encoding = {}
    for name, variable in dataset.data_vars.items():
        if name == "crs":
            continue
        enc = {"zlib": True, "complevel": 4}
        if name == "obs_time_local":
            enc.update({"units": "milliseconds since 1970-01-01 00:00:00", "dtype": "int64",
                        "_FillValue": np.iinfo(np.int64).min})
        elif variable.dtype.kind == "f":
            enc["_FillValue"] = np.float32(np.nan)
        elif name == "utc_offset_minutes":
            enc["_FillValue"] = NO_OFFSET
        elif name == "source_file_offset":
            enc["_FillValue"] = NO_SOURCE
        elif name == "source_status":
            enc["_FillValue"] = None
        else:
            enc["_FillValue"] = variable.dtype.type(template.fills[name])   # 65534 for the flags
        encoding[name] = enc
    encoding["date"] = {"units": "days since 2015-01-01", "dtype": "int32"}
    temporary = path.with_suffix(".nc.part")
    dataset.to_netcdf(temporary, engine="netcdf4", encoding=encoding)
    temporary.replace(path)


def build_summary(year, dates, passes, files, status, needs, cube, template, files_by_date,
                  lattice_rows, lattice_cols, study) -> str:
    lines = []
    add = lines.append
    offsets = sorted({o for p in passes for o in needs[p]})
    needed = np.arange(dates[0] + min(offsets) * ONE_DAY, dates[-1] + (max(offsets) + 1) * ONE_DAY,
                       dtype="datetime64[D]")
    missing_files = [d.astype(object) for d in needed if d.astype(object) not in files_by_date]
    file_words = {-1: "previous date", 0: "same date", 1: "next date"}

    add(f"SMAP cube, {study['area']['name']}, year {year}")
    add(f"Local dates: {dates[0]} to {dates[-1]} ({len(dates)} days), time zone {study['time_zone']}")
    add(f"Lattice: {len(lattice_rows)} rows x {len(lattice_cols)} columns "
        f"(global rows {lattice_rows[0]}-{lattice_rows[-1]}, columns {lattice_cols[0]}-{lattice_cols[-1]})")
    add(f"UTC files needed: {len(needed)} ({needed[0]} to {needed[-1]}); read: {len(files)}; "
        f"missing: {len(missing_files)}")
    for text in date_ranges(missing_files):
        add(f"   {text}")
    add("")

    add("UTC files each pass needs (read from this year's data)")
    for p in passes:
        add(f"   {p.upper()}: file of the " + " and ".join(file_words[o] for o in needs[p]))
    add("")

    add("Source status of each local date and pass")
    for code, meaning in enumerate(FILE_STATUS_MEANINGS):
        per_pass = "   ".join(f"{p.upper()} {int((status[:, k] == code).sum())}" for k, p in enumerate(passes))
        add(f"   {meaning:<32} {per_pass}")
    add("")

    if files.empty:
        add("No raw file was read for this year.")
        return "\n".join(lines) + "\n"

    add("Pixels with an observation time, by where they went (counted per raw file read)")
    for name in DESTINATIONS:
        per_pass = "   ".join(f"{p.upper()} {int(files[f'{p}_n_{name}'].sum())}" for p in passes)
        add(f"   {name:<18} {per_pass}")
    add("   (other_year: held by the neighbouring year's cube; before_start / after_end: left out)")
    add("")

    add("Pixels in the lattice whose local date differs from their UTC file's date")
    for p in passes:
        n_in = int(files[f"{p}_n_observed"].sum() - files[f"{p}_n_outside_lattice"].sum())
        for key, words in (("before", "local date is the day before the file's date"),
                           ("after", "local date is the day after the file's date")):
            n = int(files[f"{p}_n_local_date_{key}_file"].sum())
            share = 100 * n / n_in if n_in else 0
            add(f"   {p.upper()}, {words}: {n} of {n_in} ({share:.1f}%)")
    add("")

    add('Observation times with "***" in place of the milliseconds (read as .000)')
    add("   " + "   ".join(f"{p.upper()} {int(files[f'{p}_n_time_ms_unreadable'].sum())}" for p in passes))
    add("")

    add("Values of the targets")
    for target in study["smap"]["targets"]:
        for p in passes:
            add(f"   {target} {p.upper()}: {int(files[f'{p}_n_{target}'].sum())} in the files read, "
                f"{int(files[f'{p}_n_{target}_placed'].sum())} placed in this cube")
    add("   Each file's counts matched the inventory (step 00).")
    add("")

    add("Value ranges in the cube (no bounds applied)")
    for name, values in cube.items():
        present = values[~np.isnan(values)] if values.dtype.kind == "f" else values[values != template.fills[name]]
        if present.size == 0:
            add(f"   {name}: no values")
        elif values.dtype.kind == "f":
            add(f"   {name}: {present.min():.4f} to {present.max():.4f}")
        else:
            add(f"   {name}: {len(np.unique(present))} distinct values, {present.min()} to {present.max()}")
    add("")
    return "\n".join(lines)


if __name__ == "__main__":
    try:
        main()
    except StepError as error:
        raise SystemExit(f"\nStopped: {error}")
