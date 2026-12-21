#!/usr/bin/env python3
"""
02_pixel_status.py

Give every pixel of the step 01 cube, for each target (TB H and TB V), on every
local date and pass, one status:
    0 use        the SMAP value is used as it is
    1 fill       no SMAP value is used and the models fill the pixel: every pixel
                 with no value that day, and the flagged pixels whose rule says fill
    2 no_fill    flagged; no SMAP value is used and the pixel stays without a value
and record which rule decided it. The rules are in config/study.yaml
(target_flags, flag_rules, ignored_surface_bits, ignored_tb_bits); the logic is
in src/smapstack/pixel_status.py.

The cube is not changed. Its TB values (flagged ones included), all flag
numbers and the retrieval fields stay there for later analysis.

Stops if a pixel carries a surface or TB flag bit that no rule covers, or if
an observed pixel has no surface flag, or a TB value has no TB flag.

Besides the statuses, the summary counts what the rules were decided from:
how often each bit of the TB, surface and retrieval flags is set, where H and
V get different statuses, and how SMAP's own soil moisture looks where TB is
used (no value, or not of recommended quality).

Inputs
    <data_root>/01_smap_cube/smap_<area>_<year>.nc
    config/study.yaml: smap.targets, target_flags, flag_rules, ignored_surface_bits, ignored_tb_bits

Outputs, in <data_root>/02_pixel_status/
    status_<year>.nc     status and rule (target, date, pass, y, x), same grid as the cube
    counts_<year>.csv    number of pixels per target, month, pass, status and rule
    bits_<year>.csv      how often each flag bit is set, per pass
    summary_<year>.txt   the counts in plain text
    run_info.txt, study_used.yaml

Using the result later (cube and status share the grid):
    import xarray as xr
    cube = xr.open_dataset(".../01_smap_cube/smap_iowa_2018.nc")       # area iowa
    labels = xr.open_dataset(".../02_pixel_status/status_2018.nc")
    h = labels.sel(target="tb_h_corrected")
    data = cube.assign(status=h["status"], rule=h["rule"])
    rain_code = h["rule"].attrs["flag_meanings"].split().index("rain_at_overpass")
    rain_pixels = data.where(data["rule"] == rain_code)   # their TB, flags and fields, all dates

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
from smapstack.pixel_status import (RETRIEVAL_BITS, STATUS_CODES, STATUS_MEANINGS, SURFACE_BITS,
                                    TB_QUAL_BITS, assign_status, has_bit, rules_from_settings)

STEP = "02_pixel_status"
CUBE_STEP = "01_smap_cube"
COORDS = ["date", "pass", "y", "x", "ease_row", "ease_col", "lat", "lon"]
NOT_RECOMMENDED_BIT = 0     # retrieval_qual_flag bit 0: SMAP soil moisture not of recommended quality
WATER_TB = 1                # grid_surface_status 1: the cell's TB was corrected as water, not land


class StepError(Exception):
    """Something this step needs is missing or wrong; the message says what."""


def main() -> None:
    args = parse_args()
    cfg = load_config()
    settings = read_settings(cfg.study)

    out_dir = cfg.output_dir(STEP)
    write_run_info(cfg, out_dir)

    years = args.years or period_years(cfg.study)
    for year in years:
        cube_file = cfg.data_root / CUBE_STEP / cube_file_name(cfg.study, year)
        if not cube_file.is_file():
            raise StepError(f"{cube_file} not found. Run scripts/01_build_smap_cube.py --years {year} first.")
        print(f"labelling {year}")
        label_year(year, cube_file, settings, cfg, out_dir)
    print(f"Outputs written to {out_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Give every pixel of the SMAP cube a status per target.")
    parser.add_argument("--years", type=int, nargs="+", default=None,
                        help="years to label (default: every year of the period in study.yaml)")
    return parser.parse_args()


def read_settings(study: dict) -> dict:
    """The step 02 settings of study.yaml, checked."""
    for key in ("target_flags", "flag_rules"):
        if key not in study:
            raise StepError(f"study.yaml has no {key} block")
    targets = study["smap"]["targets"]
    flags = study["target_flags"]
    no_flag = [t for t in targets if t not in flags]
    if no_flag:
        raise StepError(f"target_flags in study.yaml gives no TB quality flag for {no_flag}")
    not_read = [flags[t] for t in targets if flags[t] not in study["smap"]["variables"]]
    if not_read:
        raise StepError(f"the TB quality flags {not_read} must be listed in smap.variables")
    try:
        rules = rules_from_settings(study["flag_rules"])
    except ValueError as error:
        raise StepError(f"study.yaml: {error}") from error
    return {
        "targets": targets,
        "flags": {t: flags[t] for t in targets},
        "rules": rules,
        "ignored_surface_bits": list(study.get("ignored_surface_bits", [])),
        "ignored_tb_bits": list(study.get("ignored_tb_bits", [])),
    }


def label_year(year: int, cube_file: Path, settings: dict, cfg: Config, out_dir: Path) -> None:
    targets, flags, rules = settings["targets"], settings["flags"], settings["rules"]
    needed = (["obs_time_local", "surface_flag", "retrieval_qual_flag", "soil_moisture", "grid_surface_status"]
              + targets + [flags[t] for t in targets])
    with xr.open_dataset(cube_file) as opened:
        cube = opened[needed].load()          # only what this step reads

    observed = ~np.isnat(cube["obs_time_local"].values)
    surface = cube["surface_flag"].values               # NaN where the cube has no flag
    if (observed & np.isnan(surface)).any():
        raise StepError(f"{cube_file.name}: {int((observed & np.isnan(surface)).sum())} observed pixels "
                        "have no surface_flag")

    status, rule = {}, {}
    for target in targets:
        has_tb = ~np.isnan(cube[target].values)
        tb_flag = cube[flags[target]].values
        if (has_tb & np.isnan(tb_flag)).any():
            raise StepError(f"{cube_file.name}: {int((has_tb & np.isnan(tb_flag)).sum())} pixels have "
                            f"{target} but no {flags[target]}")
        try:
            status[target], rule[target] = assign_status(
                observed, has_tb, np.nan_to_num(tb_flag).astype(np.uint16),
                np.nan_to_num(surface).astype(np.uint16), rules,
                settings["ignored_surface_bits"], settings["ignored_tb_bits"])
        except ValueError as error:
            raise StepError(f"{cube_file.name} {target}: {error}") from error

    dataset = to_dataset(cube_file, status, rule, settings, cfg)
    write_netcdf(dataset, out_dir / f"status_{year}.nc")

    counts = count_pixels(cube, status, rule, rules)
    counts.to_csv(out_dir / f"counts_{year}.csv", index=False)
    bits = count_bits(cube, observed, settings)
    bits.to_csv(out_dir / f"bits_{year}.csv", index=False)
    summary = build_summary(year, cube, observed, status, rule, counts, bits, settings, cfg.study)
    (out_dir / f"summary_{year}.txt").write_text(summary)
    print(summary)


# ---------------------------------------------------------------- writing

def to_dataset(cube_file: Path, status: dict, rule: dict, settings: dict, cfg: Config) -> xr.Dataset:
    targets, rules = settings["targets"], settings["rules"]
    with xr.open_dataset(cube_file) as cube:
        coords = {name: cube[name].load() for name in COORDS}
        crs = cube["crs"].load()
    coords["target"] = ("target", np.array(targets), {"long_name": "the TB map each status belongs to"})
    dims = ("target", "date", "pass", "y", "x")
    rule_names = [r.name for r in rules]
    data_vars = {
        "status": (dims, np.stack([status[t] for t in targets]), {
            "long_name": "what the models do with the pixel",
            "flag_values": np.arange(len(STATUS_MEANINGS), dtype=np.int8),
            "flag_meanings": " ".join(STATUS_MEANINGS),
            "grid_mapping": "crs",
        }),
        "rule": (dims, np.stack([rule[t] for t in targets]), {
            "long_name": "rule that decided the status (strictest match; see the cube's flags for every condition)",
            "flag_values": np.arange(len(rule_names), dtype=np.int8),
            "flag_meanings": " ".join(rule_names),
            "grid_mapping": "crs",
        }),
        "crs": crs,
    }

    def describe(r):
        bits = (f" (surface bits {list(r.surface_bits)})" if r.surface_bits
                else f" (TB bits {list(r.tb_bits)})" if r.tb_bits else "")
        return f"{r.name}: {r.status}{bits}"

    attrs = {
        "title": "Status of every SMAP pixel, per TB target: use, fill or no_fill",
        "target_flags": "; ".join(f"{t}: {settings['flags'][t]}" for t in targets),
        "rules": "; ".join(describe(r) for r in rules),
        "ignored_surface_bits": str(settings["ignored_surface_bits"]),
        "ignored_tb_bits": str(settings["ignored_tb_bits"]),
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


# ---------------------------------------------------------------- counting

def count_pixels(cube: xr.Dataset, status: dict, rule: dict, rules) -> pd.DataFrame:
    """Number of pixels per target, month, pass, status and rule."""
    month = pd.DatetimeIndex(cube["date"].values).month.to_numpy()
    passes = cube["pass"].values
    rule_names = np.array([r.name for r in rules])
    tables = []
    for target in status:
        shape = status[target].shape
        keys = pd.DataFrame({
            "month": np.broadcast_to(month[:, None, None, None], shape).ravel(),
            "pass": np.broadcast_to(np.arange(len(passes))[None, :, None, None], shape).ravel(),
            "status": status[target].ravel(),
            "rule": rule[target].ravel(),
        })
        table = keys.value_counts().rename("n_pixels").reset_index()
        table["pass"] = passes[table["pass"]]
        table["status"] = np.array(STATUS_MEANINGS)[table["status"]]
        table["rule"] = rule_names[table["rule"]]
        table.insert(0, "target", target)
        tables.append(table)
    return pd.concat(tables).sort_values(["target", "month", "pass", "status", "rule"])


def count_bits(cube: xr.Dataset, observed: np.ndarray, settings: dict) -> pd.DataFrame:
    """How often each bit of each flag is set, per pass.

    TB flags: among the pixels with that TB value; the column with_bit_0_off
    counts how often the bit is set while bit 0 still says the quality is
    acceptable. Surface and retrieval flags: among the observed pixels.
    """
    passes = cube["pass"].values
    rows = []
    flags = [(settings["flags"][t], t, TB_QUAL_BITS) for t in settings["targets"]]
    flags += [("surface_flag", None, SURFACE_BITS), ("retrieval_qual_flag", None, RETRIEVAL_BITS)]
    for flag, target, meanings in flags:
        values = cube[flag].values
        where = ~np.isnan(cube[target].values) if target else observed
        numbers = np.where(where, np.nan_to_num(values), 0).astype(np.uint16)
        bit0_off = ~has_bit(numbers, 0)
        for k, pass_name in enumerate(passes):
            for bit in range(16):
                on = has_bit(numbers[:, k], bit) & where[:, k]
                rows.append({
                    "flag": flag, "pass": pass_name, "bit": bit, "value": 2 ** bit,
                    "meaning": meanings.get(bit, "undefined"),
                    "pixels_counted": int(where[:, k].sum()),
                    "with_bit": int(on.sum()),
                    "with_bit_0_off": int((on & bit0_off[:, k]).sum()) if target else pd.NA,
                })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- summary

def build_summary(year, cube, observed, status, rule, counts, bits, settings, study) -> str:
    targets, rules = settings["targets"], settings["rules"]
    passes = list(cube["pass"].values)
    lines = [f"Pixel status, {study['area']['name']}, year {year}",
             "Targets and their TB quality flags: "
             + ", ".join(f"{t} ({settings['flags'][t]})" for t in targets), ""]
    add = lines.append

    add("1. By status (all dates)")
    by_status = counts.pivot_table(index=["target", "pass"], columns="status", values="n_pixels",
                                   aggfunc="sum", fill_value=0)
    add(indent(by_status.reindex(columns=STATUS_MEANINGS, fill_value=0).to_string()))
    add("")

    add("2. By rule (all dates)")
    by_rule = counts.pivot_table(index="rule", columns=["target", "pass"], values="n_pixels",
                                 aggfunc="sum", fill_value=0)
    order = [r.name for r in rules if r.name in by_rule.index]
    add(indent(by_rule.reindex(order).to_string()))
    add("")

    if len(targets) == 2:
        first, second = targets
        add(f"3. Pixels where {first} and {second} get different statuses")
        for k, p in enumerate(passes):
            a, b = status[first][:, k], status[second][:, k]
            differ = a != b
            add(f"   {p.upper()}: {int(differ.sum())} of {int(observed[:, k].sum())} observed pixels")
            for s1 in STATUS_MEANINGS:
                for s2 in STATUS_MEANINGS:
                    n = int((differ & (a == STATUS_CODES[s1]) & (b == STATUS_CODES[s2])).sum())
                    if n:
                        add(f"      {first} {s1}, {second} {s2}: {n}")
        add("")

    add("4. TB quality flag bits, among the pixels with that TB value")
    add("   with bit 0 off: the bit is set although bit 0 says the quality is acceptable")
    for target in targets:
        add(f"   {settings['flags'][target]} ({target})")
        add(bit_table(bits[bits["flag"] == settings["flags"][target]], passes, with_bit0=True))
    add("")

    add("5. surface_flag bits, among the observed pixels")
    add(bit_table(bits[bits["flag"] == "surface_flag"], passes, with_bit0=False))
    add("")

    add("6. SMAP's own soil moisture where TB is used (status use)")
    sm_missing = np.isnan(cube["soil_moisture"].values)
    qual = np.nan_to_num(cube["retrieval_qual_flag"].values).astype(np.uint16)
    not_recommended = ~sm_missing & has_bit(qual, NOT_RECOMMENDED_BIT)
    for target in targets:
        used = status[target] == STATUS_CODES["use"]
        for k, p in enumerate(passes):
            n_used = int(used[:, k].sum())
            add(f"   {target} {p.upper()}: {n_used} pixels used; SMAP soil moisture missing on "
                f"{int((used & sm_missing)[:, k].sum())}, not of recommended quality on "
                f"{int((used & not_recommended)[:, k].sum())}")
    add("")

    add("7. Cells whose TB was corrected as water (grid_surface_status 1)")
    water = cube["grid_surface_status"].values == WATER_TB
    for target in targets:
        kept = water & (status[target] != STATUS_CODES["no_fill"])
        add(f"   {target}: {int(water.sum())} pixels, of which {int(kept.sum())} are not no_fill")
    add("")

    add("8. By month: pixels per status")
    for target in targets:
        add(f"   {target}")
        by_month = counts[counts["target"] == target].pivot_table(
            index="month", columns=["pass", "status"], values="n_pixels", aggfunc="sum", fill_value=0)
        add(indent(by_month.to_string()))
    add("")
    return "\n".join(lines)


def bit_table(rows: pd.DataFrame, passes: list[str], with_bit0: bool) -> str:
    """One line per bit that is set somewhere."""
    lines = []
    header = f"      {'bit':>3} {'value':>6}  {'meaning':<38}"
    for p in passes:
        header += f" {p.upper() + ' pixels':>12}" + (f" {'bit 0 off':>10}" if with_bit0 else "")
    lines.append(header)
    any_set = rows.groupby("bit")["with_bit"].sum()
    for bit in any_set[any_set > 0].index:
        one = rows[rows["bit"] == bit].set_index("pass")
        line = f"      {bit:>3} {2 ** bit:>6}  {one['meaning'].iloc[0]:<38}"
        for p in passes:
            line += f" {int(one.loc[p, 'with_bit']):>12,}"
            if with_bit0:
                line += f" {int(one.loc[p, 'with_bit_0_off']):>10,}"
        lines.append(line)
    if len(lines) == 1:
        lines.append("      no bit set")
    return "\n".join(lines)


def indent(text: str) -> str:
    return "\n".join("   " + line for line in text.splitlines())


if __name__ == "__main__":
    try:
        main()
    except StepError as error:
        raise SystemExit(f"\nStopped: {error}")
