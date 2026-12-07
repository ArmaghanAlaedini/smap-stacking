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

## Data

Raw files are NASA SMAP SPL3SMP_E version 6 (CRID R19240) from NSIDC, subset
to the box -97 to -89 longitude, 40 to 44 latitude. No data are stored in this
repository.
