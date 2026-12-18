# smap-stacking

Gap filling of SMAP Enhanced L3 soil moisture (SPL3SMP_E, 9 km EASE-Grid 2.0)
over Iowa with a gated stacking of machine learning and geostatistical models.

The pipeline is being rebuilt one step at a time. Each step is a numbered
script in `scripts/` that writes to a folder with the same number.

## Setup

```bash
conda env create -f environment.yml
conda activate smapstack
pip install -e .
cp config/paths.example.yaml config/paths.yaml   # then edit the paths for this machine
```

## Pipeline

| Step | Script | Output folder | What it does |
|---|---|---|---|
| 00 | `scripts/00_inventory_raw.py` | `00_inventory/` | checks the raw SMAP files |
| 01 | `scripts/01_build_smap_cube.py` | `01_smap_cube/` | one NetCDF cube per year, by Iowa calendar date |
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
South Fork cell, and the UTC to Iowa time conversion on both daylight-saving
switch dates.

## Data

Raw files are NASA SMAP SPL3SMP_E version 6 (CRID R19240) from NSIDC, subset
to the box -97 to -89 longitude, 40 to 44 latitude. No data are stored in this
repository.
