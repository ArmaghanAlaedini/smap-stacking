# smap-stacking

Gap filling of SMAP Enhanced L3 soil moisture (SPL3SMP_E, 9 km EASE-Grid 2.0)
with a gated stacking of machine learning and geostatistical models. The study
area of this repository is Iowa, but nothing in the code is tied to it.

The pipeline is being rebuilt one step at a time. Each step is a numbered
script in `scripts/` that writes to a folder with the same number.

## Setup

```bash
conda env create -f environment.yml
conda activate smapstack
pip install -e .
cp config/paths.example.yaml config/paths.yaml   # then edit the paths for this machine
```

## Settings

`config/study.yaml` holds every science choice and is the only file to change
for another study. The main ones:

| Setting | What it sets |
|---|---|
| `area` | name (used in file names) and bounding box of the study area |
| `time_zone` | time zone of the area; pixels go on the local date of their own observation time |
| `period` | first and last local date of the study; every step works on these dates only |
| `flag_rules` | which SMAP flags are used, filled or left without a value |

`config/paths.yaml` says where the data are on this machine and is not committed.

## Pipeline

| Step | Script | Output folder | What it does |
|---|---|---|---|
| 00 | `scripts/00_inventory_raw.py` | `00_inventory/` | checks the raw SMAP files |
| 01 | `scripts/01_build_smap_cube.py` | `01_smap_cube/` | one NetCDF cube per year, by local calendar date |
| 02 | `scripts/02_pixel_status.py` | `02_pixel_status/` | status of every pixel (use, fill, no_fill) and the rule that decided it |

## Checks

`scripts/check_day_maps.py` draws one date of the cube and its pixel status as
maps (soil moisture used, and what happens to each pixel) to check by eye. It
writes to `<data_root>/checks/` and changes nothing.

## Tests

```bash
pytest
```

The tests check the EASE-Grid 2.0 lattice against the old lattice and the
South Fork cell, the UTC to local time conversion (both daylight-saving switch
dates in Iowa, zones east of Greenwich and off the whole hour), which UTC files
a local date needs, and the pixel status rules.

## Data

Raw files are NASA SMAP SPL3SMP_E version 6 (CRID R19240) from NSIDC, subset
to the box -97 to -89 longitude, 40 to 44 latitude. No data are stored in this
repository.
