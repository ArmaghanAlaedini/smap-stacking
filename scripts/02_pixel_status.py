#!/usr/bin/env python3
"""
02_pixel_status.py

Give every pixel of the step 01 cube, on every local date and pass, one status:
    0 use        the SMAP value is used as it is
    1 fill       no SMAP value is used and the models fill the pixel: every pixel
                 with no value that day, and the flagged pixels whose rule says fill
    2 no_fill    flagged; no SMAP value is used and the pixel stays without a value
and record which rule decided it. The rules are in config/study.yaml
(flag_rules, ignored_surface_bits); the logic is in src/smapstack/pixel_status.py.

The cube is not changed. Its soil moisture values (flagged ones included), both
flag numbers and the surface temperature stay there for later analysis.

Stops if a pixel carries a surface_flag bit that no rule covers, or if an
observed pixel has no flag numbers.

Inputs
    <data_root>/01_smap_cube/smap_<area>_<year>.nc
    config/study.yaml: flag_rules, ignored_surface_bits

Outputs, in <data_root>/02_pixel_status/
    status_<year>.nc     status and rule (date, pass, y, x), same grid as the cube
    counts_<year>.csv    number of pixels per month, pass, status and rule
    summary_<year>.txt   the same counts in plain text
    run_info.txt, study_used.yaml

Using the result later (cube and status share the grid):
    import xarray as xr
    cube = xr.open_dataset(".../01_smap_cube/smap_iowa_2018.nc")       # area iowa
    labels = xr.open_dataset(".../02_pixel_status/status_2018.nc")
    data = cube.assign(status=labels["status"], rule=labels["rule"])
    rain_code = labels["rule"].attrs["flag_meanings"].split().index("rain_at_overpass")
    rain_pixels = data.where(data["rule"] == rain_code)   # their SMAP values and flags, all dates

Run
    python scripts/02_pixel_status.py                  every year of the period
    python scripts/02_pixel_status.py --years 2018     one year (or several)
"""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from smapstack.config import Config, cube_file_name, git_commit, load_config, period_years, write_run_info
from smapstack.pixel_status import STATUS_MEANINGS, assign_status, rules_from_settings

STEP = "02_pixel_status"
CUBE_STEP = "01_smap_cube"
COORDS = ["date", "pass", "y", "x", "ease_row", "ease_col", "lat", "lon"]


class StepError(Exception):
    """Something this step needs is missing or wrong; the message says what."""


def main() -> None:
    args = parse_args()
    cfg = load_config()
    if "flag_rules" not in cfg.study:
        raise StepError("study.yaml has no flag_rules block")
    rules = rules_from_settings(cfg.study["flag_rules"])
    ignored = list(cfg.study.get("ignored_surface_bits", []))

    out_dir = cfg.output_dir(STEP)
    write_run_info(cfg, out_dir)

    years = args.years or period_years(cfg.study)
    for year in years:
        cube_file = cfg.data_root / CUBE_STEP / cube_file_name(cfg.study, year)
        if not cube_file.is_file():
            raise StepError(f"{cube_file} not found. Run scripts/01_build_smap_cube.py --years {year} first.")
        print(f"labelling {year}")
        label_year(year, cube_file, rules, ignored, cfg, out_dir)
    print(f"Outputs written to {out_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Give every pixel of the SMAP cube a status.")
    parser.add_argument("--years", type=int, nargs="+", default=None,
                        help="years to label (default: every year of the period in study.yaml)")
    return parser.parse_args()


def label_year(year: int, cube_file: Path, rules, ignored: list[int], cfg: Config, out_dir: Path) -> None:
    with xr.open_dataset(cube_file) as cube:
        cube = cube.load()

    observed = ~np.isnat(cube["obs_time_local"].values)
    has_sm = ~np.isnan(cube["soil_moisture"].values)
    qual = cube["retrieval_qual_flag"].values           # NaN where the cube has no flag
    surface = cube["surface_flag"].values
    no_flags = observed & (np.isnan(qual) | np.isnan(surface))
    if no_flags.any():
        raise StepError(f"{cube_file.name}: {int(no_flags.sum())} observed pixels have no flag numbers")

    try:
        status, rule = assign_status(observed, has_sm, np.nan_to_num(qual).astype(np.uint16),
                                     np.nan_to_num(surface).astype(np.uint16), rules, ignored)
    except ValueError as error:
        raise StepError(f"{cube_file.name}: {error}") from error

    dataset = to_dataset(cube, status, rule, rules, ignored, cube_file, cfg)
    write_netcdf(dataset, out_dir / f"status_{year}.nc")

    counts = count_pixels(cube, status, rule, rules)
    counts.to_csv(out_dir / f"counts_{year}.csv", index=False)
    summary = build_summary(year, counts, rules, cfg.study['area']['name'])
    (out_dir / f"summary_{year}.txt").write_text(summary)
    print(summary)


def to_dataset(cube: xr.Dataset, status, rule, rules, ignored, cube_file: Path, cfg: Config) -> xr.Dataset:
    dims = ("date", "pass", "y", "x")
    rule_names = [r.name for r in rules]
    data_vars = {
        "status": (dims, status, {
            "long_name": "what the models do with the pixel",
            "flag_values": np.arange(len(STATUS_MEANINGS), dtype=np.int8),
            "flag_meanings": " ".join(STATUS_MEANINGS),
            "grid_mapping": "crs",
        }),
        "rule": (dims, rule, {
            "long_name": "rule that decided the status (strictest match; see the cube's surface_flag for every condition)",
            "flag_values": np.arange(len(rule_names), dtype=np.int8),
            "flag_meanings": " ".join(rule_names),
            "grid_mapping": "crs",
        }),
        "crs": cube["crs"],
    }
    coords = {name: cube[name] for name in COORDS}
    rules_text = "; ".join(f"{r.name}: {r.status}" + (f" (surface bits {list(r.surface_bits)})" if r.surface_bits else "")
                           for r in rules)
    attrs = {
        "title": "Status of every SMAP pixel: use, fill or no_fill",
        "rules": rules_text,
        "ignored_surface_bits": str(ignored),
        "source_cube": str(cube_file),
        "created_by": "scripts/02_pixel_status.py",
        "git_commit": git_commit(),
        "created": dt.datetime.now().isoformat(timespec="seconds"),
    }
    return xr.Dataset(data_vars=data_vars, coords=coords, attrs=attrs)


def write_netcdf(dataset: xr.Dataset, path: Path) -> None:
    """Compressed (lossless), written under a temporary name first so a crash leaves no half file."""
    encoding = {name: {"zlib": True, "complevel": 4, "_FillValue": None} for name in ("status", "rule")}
    encoding["date"] = {"units": "days since 2015-01-01", "dtype": "int32"}
    temporary = path.with_suffix(".nc.part")
    dataset.to_netcdf(temporary, engine="netcdf4", encoding=encoding)
    temporary.replace(path)


def count_pixels(cube: xr.Dataset, status, rule, rules) -> pd.DataFrame:
    """Number of pixels per month, pass, status and rule."""
    shape = status.shape
    month = pd.DatetimeIndex(cube["date"].values).month.to_numpy()
    passes = cube["pass"].values
    table = pd.DataFrame({
        "month": np.broadcast_to(month[:, None, None, None], shape).ravel(),
        "pass": np.broadcast_to(passes[None, :, None, None], shape).ravel(),
        "status": np.array(STATUS_MEANINGS)[status.ravel()],
        "rule": np.array([r.name for r in rules])[rule.ravel()],
    })
    return table.value_counts().rename("n_pixels").reset_index().sort_values(["month", "pass", "status", "rule"])


def build_summary(year: int, counts: pd.DataFrame, rules, area: str) -> str:
    lines = [f"Pixel status, {area}, year {year}", ""]
    add = lines.append

    add("By status (all dates)")
    by_status = counts.pivot_table(index="status", columns="pass", values="n_pixels", aggfunc="sum", fill_value=0)
    add(indent(by_status.reindex(STATUS_MEANINGS, fill_value=0).to_string()))
    add("")

    add("By rule (all dates)")
    by_rule = counts.pivot_table(index="rule", columns="pass", values="n_pixels", aggfunc="sum", fill_value=0)
    order = [r.name for r in rules if r.name in by_rule.index]
    add(indent(by_rule.reindex(order).to_string()))
    add("")

    add("By month: pixels per status")
    by_month = counts.pivot_table(index="month", columns=["pass", "status"], values="n_pixels",
                                  aggfunc="sum", fill_value=0)
    add(indent(by_month.to_string()))
    add("")
    return "\n".join(lines)


def indent(text: str) -> str:
    return "\n".join("   " + line for line in text.splitlines())


if __name__ == "__main__":
    try:
        main()
    except StepError as error:
        raise SystemExit(f"\nStopped: {error}")
