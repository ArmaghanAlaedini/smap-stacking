#!/usr/bin/env python3
"""
00_inventory_raw.py

Check the raw SMAP files before anything is built from them. Nothing is
changed in the raw folder; the script only reads.

Which files: the UTC dates from the day before period.start to the day after
period.end (study.yaml). A local date can take pixels from the UTC file of the
date before or after it, so those two extra days are checked too. Files of
other dates in the folder are counted but not opened.

Questions it answers (written to summary.txt)
    1. Which needed UTC dates have a file, which have none, and does any date
       have more than one file?
    2. Do all files come from the CRID set in study.yaml?
    3. Does every file open, and do all variables of a pass lie on the same
       grid, of the same shape in all files?
    4. Is every variable listed in study.yaml present in every file?
    5. Do latitude and longitude exist on every grid cell, or only on the cells
       with a value of the first target (smap.targets)?
    6. For each number variable: how many cells have a value, what are the
       smallest and largest values, and how many fall outside the valid range
       written in the file?
It also stores a SHA-256 checksum of each file, so a later run can show it
read exactly the same raw data.

Counting rule: a value counts as present unless it equals the variable's fill
value (-9999 for numbers, 65534 for flags). Values outside the valid range are
counted in question 6 but not removed.

Inputs
    raw_smap folder (config/paths.yaml)
    config/study.yaml: period, smap.crid, smap.passes, smap.targets, smap.variables

Outputs, in <data_root>/00_inventory/
    raw_files.csv             one row per raw file (columns explained in FILE_COLUMNS)
    dates.csv                 one row per needed UTC date, with its status
    value_ranges.csv          question 6: one row per number variable and pass
    variables_first_file.txt  every group and variable of the first file
    summary.txt               answers to the six questions
    run_info.txt, study_used.yaml   how the script was run

Run
    python scripts/00_inventory_raw.py              every file the period needs
    python scripts/00_inventory_raw.py --limit 5    first 5 of them, as a quick test
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
from pathlib import Path

import netCDF4
import numpy as np
import pandas as pd

from smapstack.config import Config, load_config, period, write_run_info
from smapstack.reporting import date_ranges
from smapstack.smap_raw import group_name, parse_file_name, read_values, variable_name

STEP = "00_inventory"
ONE_DAY = dt.timedelta(days=1)

# Columns of raw_files.csv. The per-pass columns are repeated for am and pm.
FILE_COLUMNS = [
    "file_name",    # raw file name
    "date",         # UTC date from the file name
    "crid",         # processing release from the file name
    "counter",      # NSIDC reprocessing counter from the file name
    "size_bytes",
    "sha256",       # checksum of the file
    "error",        # empty when the file opened and read correctly
]
PASS_COLUMNS = [
    "rows", "cols",   # grid shape of the targets in this pass
    "n_latlon",       # cells with a valid latitude and longitude
    "missing_vars",   # variables of study.yaml not found in this pass, separated by ";"
]
# After these, one column "n_<variable>" per variable on the grid: the cells
# with a value, e.g. am_n_tb_h_corrected. tb_time_utc is text and has none.


def main() -> None:
    args = parse_args()
    cfg = load_config()
    out_dir = cfg.output_dir(STEP)
    write_run_info(cfg, out_dir)

    first, last = needed_utc_dates(cfg)
    all_paths = sorted(cfg.raw_smap.glob("*.nc4"))
    if not all_paths:
        raise SystemExit(f"No .nc4 files in {cfg.raw_smap}")
    unmatched_names = [path.name for path in all_paths if parse_file_name(path) is None]
    named = [path for path in all_paths if parse_file_name(path) is not None]
    paths = [path for path in named if first <= parse_file_name(path).date <= last]
    n_other_dates = len(named) - len(paths)
    if args.limit is not None:
        paths = paths[: args.limit]
    if not paths:
        raise SystemExit(f"No SPL3SMP_E file in {cfg.raw_smap} has a date from {first} to {last}")

    smap = cfg.study["smap"]
    passes, variables, targets = smap["passes"], smap["variables"], smap["targets"]

    ranges = ValueRanges()
    rows = []
    for number, path in enumerate(paths, start=1):
        rows.append(inspect_file(path, passes, variables, targets, ranges))
        if number % 250 == 0 or number == len(paths):
            print(f"checked {number} of {len(paths)} files")

    files = build_file_table(rows, passes, variables)
    dates = build_date_table(files, cfg)
    value_ranges = ranges.table(passes, variables)

    files.to_csv(out_dir / "raw_files.csv", index=False, float_format="%.6g")
    dates.to_csv(out_dir / "dates.csv", index=False)
    value_ranges.to_csv(out_dir / "value_ranges.csv", index=False, float_format="%.6g")
    readable = files.loc[files["error"] == "", "file_name"]
    if not readable.empty:
        first_file = cfg.raw_smap / readable.iloc[0]
        (out_dir / "variables_first_file.txt").write_text(describe_structure(first_file))

    summary = build_summary(files, dates, value_ranges, unmatched_names, n_other_dates, cfg, args.limit)
    (out_dir / "summary.txt").write_text(summary)
    print()
    print(summary)
    print(f"Outputs written to {out_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check the raw SMAP files.")
    parser.add_argument("--limit", type=int, default=None,
                        help="check only the first N files, for a quick test")
    return parser.parse_args()


def needed_utc_dates(cfg: Config) -> tuple[dt.date, dt.date]:
    """First and last UTC file date the period needs: one day beyond each end."""
    start, end = period(cfg.study)
    return start - ONE_DAY, end + ONE_DAY


# ---------------------------------------------------------------- one file

def inspect_file(path: Path, passes: list[str], variables: list[str], targets: list[str],
                 ranges: ValueRanges) -> dict | None:
    """One row of raw_files.csv, or None when the name is not an SPL3SMP_E name.

    A file that cannot be opened or read still gets a row, with the reason in
    "error", so one bad file does not stop the inventory.
    """
    name = parse_file_name(path)
    if name is None:
        return None

    row = {
        "file_name": path.name,
        "date": name.date,
        "crid": name.crid,
        "counter": name.counter,
        "size_bytes": path.stat().st_size,
        "sha256": sha256_of(path),
        "error": "",
    }
    try:
        with netCDF4.Dataset(path, mode="r") as dataset:
            for pass_name in passes:
                row.update(inspect_pass(dataset, pass_name, variables, targets, ranges))
    except Exception as error:  # record any read failure and move on to the next file
        row["error"] = f"{type(error).__name__}: {error}"
    return row


def inspect_pass(dataset: netCDF4.Dataset, pass_name: str, variables: list[str],
                 targets: list[str], ranges: ValueRanges) -> dict:
    """Per-pass columns of raw_files.csv, already prefixed with "am_" or "pm_".

    Also adds this pass's values to ranges (question 6).
    """
    group = dataset.groups.get(group_name(pass_name))
    if group is None:
        return {f"{pass_name}_missing_vars": f"no group {group_name(pass_name)}"}

    def get(base_name: str) -> netCDF4.Variable | None:
        return group.variables.get(variable_name(base_name, pass_name))

    found = {name: get(name) for name in variables}
    result = {
        "missing_vars": ";".join(name for name, var in found.items() if var is None),
    }

    # The grid is the shape of the first target; every other variable must lie on it.
    grid = next((found[name] for name in targets if found[name] is not None), None)
    if grid is not None:
        if grid.ndim != 2:
            raise ValueError(f"{grid.name} has shape {grid.shape}, expected 2 dimensions")
        result["rows"], result["cols"] = grid.shape
        off_grid = [var.name for var in found.values()
                    if var is not None and var.shape[:2] != grid.shape]
        if off_grid:
            raise ValueError(f"{', '.join(off_grid)} not on the {grid.shape[0]} x {grid.shape[1]} "
                             f"grid of {grid.name}")

    for name, var in found.items():
        if var is None or var.ndim != 2 or var.dtype is str or var.dtype.kind in "SUO":
            continue                 # tb_time_utc is text; step 01 reads it
        values = read_values(var)
        result[f"n_{name}"] = values.count()
        ranges.add(pass_name, name, var, values)

    latitude, longitude = get("latitude"), get("longitude")
    if latitude is not None and longitude is not None:
        has_both = ~np.ma.getmaskarray(read_values(latitude)) & ~np.ma.getmaskarray(read_values(longitude))
        result["n_latlon"] = int(has_both.sum())

    return {f"{pass_name}_{key}": value for key, value in result.items()}


def sha256_of(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def describe_structure(path: Path) -> str:
    """Every group and variable of one file: dimensions, type, units and fill value."""
    lines = [f"File: {path.name}", ""]
    with netCDF4.Dataset(path, mode="r") as dataset:
        for group in walk_groups(dataset):
            lines.append(f"[{group.path}]")
            for var_name, var in group.variables.items():
                dims = ", ".join(f"{d}={n}" for d, n in zip(var.dimensions, var.shape))
                dtype = "string" if var.dtype is str else var.dtype.name
                units = getattr(var, "units", "")
                fill = getattr(var, "_FillValue", "")
                lines.append(f"  {var_name:<40} ({dims})  {dtype}  units={units}  fill={fill}")
            lines.append("")
    return "\n".join(lines)


def walk_groups(group: netCDF4.Group):
    """The group itself, then every group inside it, at any depth."""
    yield group
    for child in group.groups.values():
        yield from walk_groups(child)


class ValueRanges:
    """Question 6: running count, minimum and maximum of each number variable
    over all files, and how many values fall outside the valid range written
    in the file (attributes valid_min and valid_max). Flags and grid indices
    are whole numbers and are only counted per file, in raw_files.csv.
    """

    def __init__(self) -> None:
        self._rows: dict[tuple[str, str], dict] = {}

    def add(self, pass_name: str, name: str, variable: netCDF4.Variable,
            values: np.ma.MaskedArray) -> None:
        if values.dtype.kind != "f":
            return
        row = self._rows.setdefault((pass_name, name), {
            "pass": pass_name,
            "variable": name,
            "units": getattr(variable, "units", ""),
            "files_with_values": 0,
            "values": 0,                                    # cells with a value, all files together
            "min": np.inf,
            "max": -np.inf,
            "valid_min": float(getattr(variable, "valid_min", np.nan)),
            "valid_max": float(getattr(variable, "valid_max", np.nan)),
            "below_valid_min": 0,
            "above_valid_max": 0,
        })
        n_values = int(values.count())
        if n_values == 0:
            return
        row["files_with_values"] += 1
        row["values"] += n_values
        row["min"] = min(row["min"], float(values.min()))
        row["max"] = max(row["max"], float(values.max()))
        if not np.isnan(row["valid_min"]):
            row["below_valid_min"] += int((values < row["valid_min"]).sum())
        if not np.isnan(row["valid_max"]):
            row["above_valid_max"] += int((values > row["valid_max"]).sum())

    def table(self, passes: list[str], variables: list[str]) -> pd.DataFrame:
        """One row per number variable and pass, in the order of study.yaml."""
        rows = [self._rows[(p, v)] for p in passes for v in variables if (p, v) in self._rows]
        table = pd.DataFrame(rows)
        if not table.empty:
            table[["min", "max"]] = table[["min", "max"]].replace([np.inf, -np.inf], np.nan)
        return table


# ---------------------------------------------------------------- all files

def build_file_table(rows: list[dict], passes: list[str], variables: list[str]) -> pd.DataFrame:
    """raw_files.csv: the file columns, then for each pass its columns and counts."""
    present = set().union(*rows)
    columns = list(FILE_COLUMNS)
    for p in passes:
        columns += [f"{p}_{c}" for c in PASS_COLUMNS]
        columns += [f"{p}_n_{v}" for v in variables if f"{p}_n_{v}" in present]
    files = pd.DataFrame(rows).reindex(columns=columns)
    for column in columns:
        if column.endswith(("_rows", "_cols")) or "_n_" in column:
            files[column] = files[column].astype("Int64")   # integers that allow empty cells
    return files


def build_date_table(files: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """One row per needed UTC date: how many files it has, and its status."""
    first, last = needed_utc_dates(cfg)
    start, end = period(cfg.study)

    days = pd.date_range(first, last, freq="D").date
    files_per_day = files["date"].value_counts()

    table = pd.DataFrame({"date": days})
    table["n_files"] = table["date"].map(files_per_day).fillna(0).astype(int)
    table["status"] = np.select(
        [table["n_files"] == 0, table["n_files"] == 1], ["missing", "found"], default="duplicate"
    )
    table["in_period"] = (table["date"] >= start) & (table["date"] <= end)
    return table


def build_summary(files: pd.DataFrame, dates: pd.DataFrame, value_ranges: pd.DataFrame,
                  unmatched_names: list[str], n_other_dates: int, cfg: Config,
                  limit: int | None) -> str:
    """Plain-text answers to the six questions in the docstring."""
    smap = cfg.study["smap"]
    start, end = period(cfg.study)
    first, last = needed_utc_dates(cfg)
    lines = []
    add = lines.append

    add("Raw SMAP inventory")
    add(f"Folder:            {cfg.raw_smap}")
    add(f"Study period:      {start} to {end} (local dates)")
    add(f"UTC files needed:  {first} to {last} ({len(dates)} days; one day beyond each end of the period)")
    if limit is not None:
        add(f"TEST RUN on the first {limit} files: the date counts below are not meaningful.")
    add("")

    add("1. Dates")
    add(f"   files checked:                    {len(files)} ({files['size_bytes'].sum() / 1e9:.2f} GB)")
    add(f"   files of other dates, not opened: {n_other_dates}")
    add(f"   .nc4 files with another name:     {len(unmatched_names)}")
    for file_name in unmatched_names:
        add(f"      {file_name}")
    add(f"   dates with one file:              {int((dates['status'] == 'found').sum())}")
    missing = dates.loc[dates["status"] == "missing", "date"]
    add(f"   dates with no file:               {len(missing)}")
    for text in date_ranges(list(missing)):
        add(f"      {text}")
    duplicated = dates.loc[dates["status"] == "duplicate", "date"]
    add(f"   dates with more than one file:    {len(duplicated)}")
    for day in duplicated:
        names = files.loc[files["date"] == day, "file_name"]
        add(f"      {day}: {', '.join(names)}")
    add("")

    add("2. Product release (CRID)")
    for crid, count in files["crid"].value_counts().items():
        note = "" if crid == smap["crid"] else "   <-- differs from study.yaml"
        add(f"   {crid}: {count} files{note}")
    add("")

    add("3. Opening and grid shape")
    failed = files[files["error"] != ""]
    add(f"   files that failed to open or read: {len(failed)}")
    for _, row in failed.iterrows():
        add(f"      {row['file_name']}: {row['error']}")
    for pass_name in smap["passes"]:
        shapes = files[[f"{pass_name}_rows", f"{pass_name}_cols"]].dropna()
        for (n_rows, n_cols), count in shapes.value_counts().items():
            add(f"   {pass_name.upper()} grid {n_rows} x {n_cols}: {count} files")
    add("")

    add("4. Variables listed in study.yaml")
    for pass_name in smap["passes"]:
        missing_vars = files[f"{pass_name}_missing_vars"].fillna("")
        problems = missing_vars[missing_vars != ""]
        if problems.empty:
            add(f"   {pass_name.upper()}: all present in every file")
        for text, count in problems.value_counts().items():
            add(f"   {pass_name.upper()}: missing {text} in {count} files")
    add("")

    add("5. Latitude and longitude")
    first_target = smap["targets"][0]
    for p in smap["passes"]:
        count = f"{p}_n_{first_target}"
        if count not in files:
            add(f"   {p.upper()}: {first_target} was not found, so this was not checked")
            continue
        readable = files.dropna(subset=[f"{p}_rows", count, f"{p}_n_latlon"])
        n_cells = readable[f"{p}_rows"] * readable[f"{p}_cols"]
        on_all_cells = int((readable[f"{p}_n_latlon"] == n_cells).sum())
        on_target_cells = int((readable[f"{p}_n_latlon"] == readable[count]).sum())
        add(f"   {p.upper()}: on every cell in {on_all_cells} of {len(readable)} files, "
            f"only on the cells with {first_target} in {on_target_cells} of {len(readable)} files")
    add("")

    add("6. Values of the number variables, over all files")
    add("   Valid range as written in the files. Values outside it are kept, only counted.")
    for p in smap["passes"]:
        add(f"   {p.upper()}")
        add(f"      {'variable':<28} {'cells with a value':>18} {'min':>10} {'max':>10}"
            f"   {'valid range':<18} {'outside':>8}")
        rows = value_ranges[value_ranges["pass"] == p] if not value_ranges.empty else value_ranges
        for _, row in rows.iterrows():
            valid = f"{row['valid_min']:g} to {row['valid_max']:g}"
            if np.isnan(row["valid_min"]) and np.isnan(row["valid_max"]):
                valid = "not in the file"
            outside = int(row["below_valid_min"] + row["above_valid_max"])
            add(f"      {row['variable']:<28} {int(row['values']):>18,} {row['min']:>10.4g} "
                f"{row['max']:>10.4g}   {valid:<18} {outside:>8,}")
    add("")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
