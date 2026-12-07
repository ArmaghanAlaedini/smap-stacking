#!/usr/bin/env python3
"""
00_inventory_raw.py

Check the raw SMAP files before anything is built from them. Nothing is
changed in the raw folder; the script only reads.

Questions it answers (written to summary.txt)
    1. Which dates of the extraction period have a file, which have none, and
       does any date have more than one file?
    2. Do all files come from the CRID set in study.yaml?
    3. Does every file open, and is the AM and PM grid the same shape in all files?
    4. Is every variable listed in study.yaml present in every file?
    5. Do latitude and longitude exist on every grid cell, or only on the cells
       where SMAP retrieved soil moisture?
It also stores a SHA-256 checksum of each file, so a later run can show it
read exactly the same raw data.

Inputs
    raw_smap folder (config/paths.yaml)
    config/study.yaml: extract_period, study_period, smap.crid, smap.passes, smap.variables

Outputs, in <data_root>/00_inventory/
    raw_files.csv             one row per raw file (columns explained in FILE_COLUMNS)
    dates.csv                 one row per date of the extraction period, with its status
    variables_first_file.txt  every group and variable of the first file
    summary.txt               answers to the five questions
    run_info.txt, study_used.yaml   how the script was run

Run
    python scripts/00_inventory_raw.py              all files
    python scripts/00_inventory_raw.py --limit 5    first 5 files, as a quick test
"""

from __future__ import annotations

import argparse
import hashlib
from datetime import date
from pathlib import Path

import netCDF4
import numpy as np
import pandas as pd

from smapstack.config import Config, load_config, write_run_info
from smapstack.smap_raw import group_name, parse_file_name, variable_name

STEP = "00_inventory"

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
    "rows", "cols",   # grid shape of soil moisture in this pass
    "n_sm",           # cells with a soil moisture value
    "sm_min", "sm_max",
    "n_latlon",       # cells with a valid latitude and longitude
    "missing_vars",   # variables of study.yaml not found in this pass, separated by ";"
]
COUNT_COLUMNS = ["rows", "cols", "n_sm", "n_latlon"]   # whole numbers, may be empty


def main() -> None:
    args = parse_args()
    cfg = load_config()
    out_dir = cfg.output_dir(STEP)
    write_run_info(cfg, out_dir)

    paths = sorted(cfg.raw_smap.glob("*.nc4"))
    if args.limit is not None:
        paths = paths[: args.limit]
    if not paths:
        raise SystemExit(f"No .nc4 files in {cfg.raw_smap}")

    passes = cfg.study["smap"]["passes"]
    variables = cfg.study["smap"]["variables"]

    rows = []
    unmatched_names = []
    for number, path in enumerate(paths, start=1):
        row = inspect_file(path, passes, variables)
        if row is None:
            unmatched_names.append(path.name)
        else:
            rows.append(row)
        if number % 250 == 0 or number == len(paths):
            print(f"checked {number} of {len(paths)} files")

    if not rows:
        raise SystemExit(f"No file in {cfg.raw_smap} has an SPL3SMP_E name")

    columns = FILE_COLUMNS + [f"{p}_{c}" for p in passes for c in PASS_COLUMNS]
    files = pd.DataFrame(rows).reindex(columns=columns)
    for p in passes:
        for c in COUNT_COLUMNS:
            files[f"{p}_{c}"] = files[f"{p}_{c}"].astype("Int64")   # integers that allow empty cells
    dates = build_date_table(files, cfg)

    files.to_csv(out_dir / "raw_files.csv", index=False, float_format="%.6g")
    dates.to_csv(out_dir / "dates.csv", index=False)
    readable = files.loc[files["error"] == "", "file_name"]
    if not readable.empty:
        first_file = cfg.raw_smap / readable.iloc[0]
        (out_dir / "variables_first_file.txt").write_text(describe_structure(first_file))

    summary = build_summary(files, dates, unmatched_names, cfg, args.limit)
    (out_dir / "summary.txt").write_text(summary)
    print()
    print(summary)
    print(f"Outputs written to {out_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check the raw SMAP files.")
    parser.add_argument("--limit", type=int, default=None,
                        help="check only the first N files, for a quick test")
    return parser.parse_args()


# ---------------------------------------------------------------- one file

def inspect_file(path: Path, passes: list[str], variables: list[str]) -> dict | None:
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
                row.update(inspect_pass(dataset, pass_name, variables))
    except Exception as error:  # record any read failure and move on to the next file
        row["error"] = f"{type(error).__name__}: {error}"
    return row


def inspect_pass(dataset: netCDF4.Dataset, pass_name: str, variables: list[str]) -> dict:
    """Per-pass columns of raw_files.csv, already prefixed with "am_" or "pm_"."""
    group = dataset.groups.get(group_name(pass_name))
    if group is None:
        return {f"{pass_name}_missing_vars": f"no group {group_name(pass_name)}"}

    def get(base_name: str) -> netCDF4.Variable | None:
        return group.variables.get(variable_name(base_name, pass_name))

    result = {
        "missing_vars": ";".join(v for v in variables if get(v) is None),
    }

    soil_moisture = get("soil_moisture")
    if soil_moisture is not None:
        if soil_moisture.ndim != 2:
            raise ValueError(f"{soil_moisture.name} has shape {soil_moisture.shape}, expected 2 dimensions")
        values = valid_values(soil_moisture)
        result["rows"], result["cols"] = soil_moisture.shape
        result["n_sm"] = values.count()
        result["sm_min"] = values.min() if values.count() else np.nan
        result["sm_max"] = values.max() if values.count() else np.nan

    latitude, longitude = get("latitude"), get("longitude")
    if latitude is not None and longitude is not None:
        lat = np.ma.masked_outside(valid_values(latitude), -90, 90)
        lon = np.ma.masked_outside(valid_values(longitude), -180, 180)
        has_both = ~np.ma.getmaskarray(lat) & ~np.ma.getmaskarray(lon)
        result["n_latlon"] = int(has_both.sum())

    return {f"{pass_name}_{key}": value for key, value in result.items()}


def valid_values(variable: netCDF4.Variable) -> np.ma.MaskedArray:
    """All values of a variable, with fill values and NaN masked.

    netCDF4 masks the values equal to the variable's _FillValue attribute (and
    outside valid_min/valid_max) by itself; masked_invalid also masks NaN.
    """
    return np.ma.masked_invalid(variable[:])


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


# ---------------------------------------------------------------- all files

def build_date_table(files: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """One row per day of the extraction period: how many files it has, and its status."""
    extract = cfg.study["extract_period"]
    study = cfg.study["study_period"]

    days = pd.date_range(extract["start"], extract["end"], freq="D").date
    files_per_day = files["date"].value_counts()

    table = pd.DataFrame({"date": days})
    table["n_files"] = table["date"].map(files_per_day).fillna(0).astype(int)
    table["status"] = np.select(
        [table["n_files"] == 0, table["n_files"] == 1], ["missing", "found"], default="duplicate"
    )
    table["in_study_period"] = (table["date"] >= study["start"]) & (table["date"] <= study["end"])
    return table


def build_summary(files: pd.DataFrame, dates: pd.DataFrame, unmatched_names: list[str],
                  cfg: Config, limit: int | None) -> str:
    """Plain-text answers to the five questions in the docstring."""
    smap = cfg.study["smap"]
    extract = cfg.study["extract_period"]
    lines = []
    add = lines.append

    add("Raw SMAP inventory")
    add(f"Folder:            {cfg.raw_smap}")
    add(f"Extraction period: {extract['start']} to {extract['end']} ({len(dates)} days)")
    if limit is not None:
        add(f"TEST RUN on the first {limit} files: the date counts below are not meaningful.")
    add("")

    add("1. Dates")
    in_period = (files["date"] >= extract["start"]) & (files["date"] <= extract["end"])
    add(f"   files with an SPL3SMP_E name:     {len(files)} ({files['size_bytes'].sum() / 1e9:.2f} GB)")
    add(f"   .nc4 files with another name:     {len(unmatched_names)}")
    for file_name in unmatched_names:
        add(f"      {file_name}")
    add(f"   files outside the period:         {int((~in_period).sum())}")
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
    for pass_name in smap["passes"]:
        p = pass_name
        readable = files.dropna(subset=[f"{p}_rows", f"{p}_n_sm", f"{p}_n_latlon"])
        n_cells = readable[f"{p}_rows"] * readable[f"{p}_cols"]
        on_all_cells = int((readable[f"{p}_n_latlon"] == n_cells).sum())
        on_sm_cells = int((readable[f"{p}_n_latlon"] == readable[f"{p}_n_sm"]).sum())
        add(f"   {p.upper()}: on every cell in {on_all_cells} of {len(readable)} files, "
            f"only on the cells with soil moisture in {on_sm_cells} of {len(readable)} files")
        add(f"   {p.upper()}: soil moisture ranges from {files[f'{p}_sm_min'].min():.4f} "
            f"to {files[f'{p}_sm_max'].max():.4f} m3/m3 over all files")
    add("")
    return "\n".join(lines)


def date_ranges(days: list[date]) -> list[str]:
    """Group consecutive dates into readable ranges, e.g. "2019-06-20 to 2019-07-22 (33 days)"."""
    ranges = []
    for day in sorted(days):
        if ranges and (day - ranges[-1][1]).days == 1:
            ranges[-1][1] = day
        else:
            ranges.append([day, day])
    texts = []
    for start, end in ranges:
        length = (end - start).days + 1
        texts.append(str(start) if length == 1 else f"{start} to {end} ({length} days)")
    return texts


if __name__ == "__main__":
    main()
