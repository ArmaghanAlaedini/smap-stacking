#!/usr/bin/env python3
"""
check_day_maps.py

Draw one local date of SMAP as maps, to check by eye that steps 01 and 02 put
every pixel on the right date and in the right place. One figure per target
(TB H, TB V). Not part of the pipeline; it only reads.

One row per overpass (AM, PM). Each row title gives the local clock time of the
overpass, its time zone name (for Iowa CDT or CST), the offset from UTC, and the
same moment in UTC.
    left map    brightness temperature used, K (one colour scale for every date,
                from study.yaml figures.tb_range)
    right map   what happens to each pixel, in five classes:
                observed, used
                observed, stored in the UTC file of another date (for Iowa: "observed
                in the evening, stored in the next UTC date's file")
                not observed, will be filled
                flagged, not used, will be filled
                flagged, not used, will not be filled
Under each map: the value range, and the pixel counts per class and reason.
One legend on the right explains all colours and the black dots.

The black dots are the reference points in study.yaml, to check placement.
SMAP flags describe the 36 km area around each 9 km cell (user guide p. 10),
so a flagged city covers a block of cells around it, not one cell on the dot.

Inputs   <data_root>/01_smap_cube/smap_<area>_<year>.nc, <data_root>/02_pixel_status/status_<year>.nc
Output   <data_root>/checks/check_<date>_<target>.png, e.g. check_2018-07-11_tb_h_corrected.png

Run
    python scripts/check_day_maps.py                    in the first year with a cube, the date with
                                                        the most pixels from another date's file
    python scripts/check_day_maps.py --year 2018        the same, in 2018
    python scripts/check_day_maps.py --date 2018-07-15  a date of your choice
"""

from __future__ import annotations

import argparse
import textwrap

import matplotlib

matplotlib.use("Agg")                      # draw to a file, no window needed
import matplotlib.patheffects as effects   # noqa: E402
import matplotlib.pyplot as plt            # noqa: E402
import numpy as np                         # noqa: E402
import pandas as pd                        # noqa: E402
import xarray as xr                        # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

from smapstack.config import cube_file_name, load_config, period_years  # noqa: E402
from smapstack.local_time import offset_text  # noqa: E402

TEXT = "#333333"
NBSP = "\u00a0"                             # a space where a line may not break

# The five classes of the right map: code, colour, legend text, text of the counts (agreed 2026-12-13).
# Class 4 is worded from the data by moved_words(); for Iowa it reads
# "observed in the evening, stored in the next UTC date's file".
CLASSES = [
    (0, "#2563c9", "observed, used", "observed, used"),
    (4, "#eb5e28", "observed{when}, stored in the\n{which} UTC date's file", "observed{when}, {which} UTC date's file"),
    (1, "#C0C0C0", "not observed, will be filled", "not observed, will be filled"),
    (2, "#696969", "flagged, not used, will be filled", "flagged, will be filled"),
    (3, "#2A3439", "flagged, not used, will not be filled", "flagged, will not be filled"),
]
CLASS_COLOURS = [colour for _, colour in sorted((code, colour) for code, colour, _, _ in CLASSES)]

# How the rules of step 02 are named on the figure
RULE_TEXT = {
    "usable": "usable TB",
    "dense_vegetation": "dense vegetation flag",
    "no_pass": "no overpass",
    "no_tb": "overpass but no TB",
    "tb_unusable": "TB quality not acceptable",
    "rain_at_overpass": "rain at overpass",
    "urban": "urban",
    "open_water": "open water",
    "coast": "coast",
    "frozen_or_snow": "frozen ground or snow",
}


def main() -> None:
    args = parse_args()
    cfg = load_config()
    year = int(args.date[:4]) if args.date else (args.year or first_year_with_cube(cfg))
    cube = xr.open_dataset(cfg.data_root / "01_smap_cube" / cube_file_name(cfg.study, year))
    labels = xr.open_dataset(cfg.data_root / "02_pixel_status" / f"status_{year}.nc")
    rule_names = labels["rule"].attrs["flag_meanings"].split()

    date = np.datetime64(args.date) if args.date else busiest_moved_date(cube)
    date_text = str(date)[:10]
    texts = {"when": "", "which": "another"} | moved_words(cube)

    out_dir = cfg.output_dir("checks")
    for target in labels["target"].values:
        one_target = labels.sel(target=target)
        day = cube.assign(status=one_target["status"], rule=one_target["rule"]).sel(date=date)
        path = out_dir / f"check_{date_text}_{target}.png"
        draw(day, str(target), date_text, rule_names, texts, cfg.study, path)
        print(f"Figure written to {path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Maps of one local date of SMAP, for checking.")
    parser.add_argument("--date", default=None, help="local date, YYYY-MM-DD")
    parser.add_argument("--year", type=int, default=None,
                        help="year to search when no --date is given (default: the first year with a cube)")
    return parser.parse_args()


def first_year_with_cube(cfg) -> int:
    for year in period_years(cfg.study):
        if (cfg.data_root / "01_smap_cube" / cube_file_name(cfg.study, year)).is_file():
            return year
    raise SystemExit("No step 01 cube found for the period in study.yaml. Run steps 01 and 02 first.")


def busiest_moved_date(data: xr.Dataset) -> np.datetime64:
    """Date with the most pixels taken from the UTC file of another date."""
    offset = data["source_file_offset"]
    moved = ((offset != 0) & offset.notnull()).sum(dim=("pass", "y", "x"))
    return data["date"].values[int(np.argmax(moved.values))]


def moved_words(data: xr.Dataset) -> dict[str, str]:
    """Words for class 4, from which passes and files the moved pixels of the year have."""
    offset = data["source_file_offset"]
    moved = (offset != 0) & offset.notnull()
    passes = [str(p) for p in data["pass"].values if bool(moved.sel(**{"pass": p}).any())]
    signs = set(np.unique(offset.values[moved.values]).astype(int))
    if not passes:
        return {}
    when = {("pm",): " in the evening", ("am",): " in the morning"}.get(tuple(passes), "")
    which = {frozenset({1}): "next", frozenset({-1}): "previous"}.get(frozenset(signs), "previous or next")
    return {"when": when, "which": which}


def time_label(one: xr.Dataset, time_zone: str, date_text: str) -> str:
    """Local and UTC times of one overpass, e.g.
    'observed 19:00 to 19:14 CDT (UTC-5), which is 00:00 UTC on 2018-07-12 to 00:14 UTC on 2018-07-12'."""
    local = one["obs_time_local"].values
    offset = one["utc_offset_minutes"].values
    seen = ~np.isnat(local)
    if not seen.any():
        return "no overpass"
    local = pd.to_datetime(local[seen])
    utc = local - pd.to_timedelta(offset[seen], unit="m")
    zone = utc.min().tz_localize("UTC").tz_convert(time_zone).tzname()
    utc_name = offset_text(offset[seen][0])

    def utc_text(moment):
        day = str(moment.date())
        return f"{moment:%H:%M} UTC" + ("" if day == date_text else f" on {day}")

    if local.min() == local.max():
        return f"observed at {local.min():%H:%M} {zone} ({utc_name}), which is {utc_text(utc.min())}"
    return (f"observed {local.min():%H:%M} to {local.max():%H:%M} {zone} ({utc_name}), "
            f"which is {utc_text(utc.min())} to {utc_text(utc.max())}")


def target_label(target: str) -> str:
    """Short name of a target on the figure, e.g. tb_h_corrected -> TB H."""
    return {"tb_h_corrected": "TB H", "tb_v_corrected": "TB V"}.get(target, target)


def classify(one: xr.Dataset, rule_names: list[str]) -> np.ndarray:
    """Class code of every pixel (see CLASSES)."""
    status, rule = one["status"].values, one["rule"].values
    not_observed = np.isin(rule, [rule_names.index("no_pass"), rule_names.index("no_tb")])
    offset = one["source_file_offset"].values
    other_file = (offset != 0) & ~np.isnan(offset)
    return np.select(
        [(status == 0) & other_file, status == 0, not_observed, status == 1, status == 2],
        [4, 0, 1, 2, 3])


def count_lines(code: np.ndarray, rule: np.ndarray, rule_names: list[str], texts: dict) -> str:
    """One line per class present: total, then the count of each reason."""
    lines = []
    for c, _, _, short in CLASSES:
        mask = code == c
        if not mask.any():
            continue
        names, counts = np.unique(np.array(rule_names)[rule[mask]], return_counts=True)
        reasons = ", ".join(f"{RULE_TEXT.get(n, n.replace('_', ' '))} {k:,}".replace(" ", NBSP)
                            for n, k in zip(names, counts))
        lines.append(textwrap.fill(f"{short.format(**texts)}: {int(mask.sum()):,} ({reasons})", width=95,
                                   subsequent_indent="    "))
    return "\n".join(lines)


def value_line(tb: np.ndarray, label: str, tb_min: float, tb_max: float) -> str:
    if not np.isfinite(tb).any():
        return f"no {label} used"
    text = (f"{label} used, K: lowest {np.nanmin(tb):.1f}, median {np.nanmedian(tb):.1f}, "
            f"highest {np.nanmax(tb):.1f}")
    below, above = int((tb < tb_min).sum()), int((tb > tb_max).sum())
    if below:
        text += f"\n{below:,} values below {tb_min} K (shown in the bottom colour)"
    if above:
        text += f"\n{above:,} values above {tb_max} K (shown in the top colour)"
    return text


def draw(day: xr.Dataset, target: str, date_text: str, rule_names: list[str], texts: dict,
         study: dict, path) -> None:
    lon, lat = day["lon"].values, day["lat"].values
    aspect = 1 / np.cos(np.deg2rad(lat.mean()))          # so a 9 km cell looks square
    tb_min, tb_max = study["figures"]["tb_range"]
    time_zone = study["time_zone"]
    label = target_label(target)

    tb_cmap = plt.get_cmap("viridis").copy()            # purple = low TB (wet), yellow = high (dry)
    tb_cmap.set_bad("white")
    class_cmap = ListedColormap(CLASS_COLOURS)
    class_norm = BoundaryNorm(np.arange(-0.5, len(CLASS_COLOURS)), len(CLASS_COLOURS))

    fig = plt.figure(figsize=(18, 14))
    grid = fig.add_gridspec(6, 3, width_ratios=[1, 1, 0.62], height_ratios=[0.08, 1, 0.3, 0.08, 1, 0.3],
                            left=0.04, right=0.99, top=0.93, bottom=0.02, hspace=0.22, wspace=0.12)
    fig.suptitle(f"SMAP brightness temperature {label} ({target}) over {study['area']['name'].title()}, "
                 f"local date {date_text}", color=TEXT, fontsize=16, y=0.985)

    for r, pass_name in enumerate(day["pass"].values):
        one = day.sel(**{"pass": pass_name})
        code = classify(one, rule_names)
        tb = np.where(np.isin(code, [0, 4]), one[target].values, np.nan)

        heading = fig.add_subplot(grid[3 * r, 0:2])
        heading.axis("off")
        name = "Morning overpass (AM)" if pass_name == "am" else "Evening overpass (PM)"
        heading.text(0, 0.3, f"{name}, {time_label(one, time_zone, date_text)}",
                     color=TEXT, fontsize=13, weight="bold", va="center")

        maps = [fig.add_subplot(grid[3 * r + 1, c]) for c in range(2)]
        mesh = maps[0].pcolormesh(lon, lat, np.ma.masked_invalid(tb), cmap=tb_cmap,
                                  vmin=tb_min, vmax=tb_max, shading="nearest")
        maps[1].pcolormesh(lon, lat, code, cmap=class_cmap, norm=class_norm, shading="nearest")
        maps[0].set_title(f"{label} used", color=TEXT, fontsize=11.5)
        maps[1].set_title("What happens to each pixel", color=TEXT, fontsize=11.5)
        for ax in maps:
            ax.set_aspect(aspect)
            ax.set_xlabel("longitude", color=TEXT, fontsize=9)
            ax.set_ylabel("latitude", color=TEXT, fontsize=9)
            ax.tick_params(colors=TEXT, labelsize=8)
            for side in ax.spines.values():
                side.set_color("#999999")
            mark_points(ax, study.get("reference_points", []))

        notes = [fig.add_subplot(grid[3 * r + 2, c]) for c in range(2)]
        for ax in notes:
            ax.axis("off")
        notes[0].text(0.0, 0.95, value_line(tb, label, tb_min, tb_max), color=TEXT, fontsize=9, va="top",
                      transform=notes[0].transAxes)
        notes[1].text(0.0, 0.95, count_lines(code, one["rule"].values, rule_names, texts),
                      color=TEXT, fontsize=8.5, va="top", linespacing=1.5, transform=notes[1].transAxes)

    draw_legend(fig, grid[:, 2], mesh, label, tb_min, tb_max, texts)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def draw_legend(fig, cell, mesh, label: str, tb_min: float, tb_max: float, texts: dict) -> None:
    """One legend for the whole figure: colour bar, the five classes, the black dots."""
    parts = cell.subgridspec(3, 1, height_ratios=[1.15, 0.55, 1.2], hspace=0.08)

    top = fig.add_subplot(parts[0])
    top.axis("off")
    at = top.transAxes
    top.text(0.05, 0.98, f"{label} used (K)", color=TEXT, fontsize=12, weight="bold",
             va="top", transform=at)
    bar_ax = top.inset_axes([0.07, 0.22, 0.09, 0.66])
    bar = fig.colorbar(mesh, cax=bar_ax, orientation="vertical", extend="both",
                       ticks=np.arange(tb_min, tb_max + 1e-9, 25))
    bar.ax.tick_params(colors=TEXT, labelsize=9)
    bar.outline.set_edgecolor("#999999")
    top.text(0.27, 0.86, "yellow: high TB, dry soil", color=TEXT, fontsize=9.5, va="center", transform=at)
    top.text(0.27, 0.24, "purple: low TB,\nwet soil or water", color=TEXT, fontsize=9.5, va="center",
             transform=at)
    top.add_patch(Rectangle((0.07, 0.04), 0.09, 0.08, transform=at, facecolor="white", edgecolor="#999999"))
    top.text(0.20, 0.08, "white: no value used\n(the right map shows why)", color=TEXT, fontsize=9.5,
             va="center", transform=at)

    middle = fig.add_subplot(parts[1])
    middle.axis("off")
    middle.text(0.05, 0.98, "What happens to each pixel", color=TEXT, fontsize=12, weight="bold", va="top",
                transform=middle.transAxes)
    middle.legend(handles=[Patch(facecolor=colour, edgecolor="#999999", label=label.format(**texts))
                           for _, colour, label, _ in CLASSES],
                  loc="upper left", bbox_to_anchor=(0.03, 0.9), frameon=False, fontsize=9.5,
                  handlelength=2.2, handleheight=1.4, labelspacing=1.0, labelcolor=TEXT)

    bottom = fig.add_subplot(parts[2])
    bottom.axis("off")
    at = bottom.transAxes
    bottom.plot([0.075], [0.95], "o", ms=5, color="black", mec="white", mew=0.9, transform=at)
    bottom.text(0.12, 0.95, "Reference points", color=TEXT, fontsize=12, weight="bold", va="center",
                transform=at)
    bottom.text(0.05, 0.86, textwrap.fill(
        "Cities and the centre of the South Fork sites, from study.yaml, to check that the grid sits in "
        "the right place. SMAP flags describe the 36 km around each 9 km cell, so a flagged city or lake "
        "covers a block of cells around its dot.", width=50), color=TEXT, fontsize=9.5, va="top",
        linespacing=1.4, transform=at)


def mark_points(ax, points: list[dict]) -> None:
    halo = [effects.withStroke(linewidth=2.2, foreground="white")]
    for point in points:
        ax.plot(point["lon"], point["lat"], "o", ms=4, color="black", mec="white", mew=0.9)
        ax.annotate(point["name"], (point["lon"], point["lat"]), xytext=(4, 3), textcoords="offset points",
                    fontsize=7.5, color="black", path_effects=halo)


if __name__ == "__main__":
    main()
