"""Load the study settings and the machine paths, and record how a step was run.

config/study.yaml   science choices, the same on every machine (committed)
config/paths.yaml   where the data are on this machine (not committed)

Every script starts with  cfg = load_config()  and reads what it needs from cfg.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import yaml

# This file is src/smapstack/config.py, so the repository is two folders up.
REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "config"


@dataclass(frozen=True)
class Config:
    """Settings of one run. frozen=True means a script cannot change them by accident."""

    study: dict[str, Any]   # contents of study.yaml
    study_file: Path        # where study.yaml was read from
    data_root: Path         # folder that holds the raw data and every step's outputs
    raw_smap: Path          # folder with the raw SPL3SMP_E files

    def output_dir(self, step: str) -> Path:
        """Folder for the outputs of one step, e.g. output_dir("00_inventory"). Created if missing."""
        path = self.data_root / step
        path.mkdir(parents=True, exist_ok=True)
        return path


def load_config(
    study_file: Path = CONFIG_DIR / "study.yaml",
    paths_file: Path = CONFIG_DIR / "paths.yaml",
) -> Config:
    """Read study.yaml and paths.yaml and return them as one Config."""
    if not paths_file.is_file():
        raise FileNotFoundError(
            f"{paths_file} not found. Copy config/paths.example.yaml to "
            "config/paths.yaml and set the paths for this machine."
        )
    study = _read_yaml(study_file)
    check_study(study, study_file)
    paths = _read_yaml(paths_file)

    data_root = Path(paths["data_root"]).expanduser()
    raw_smap = _resolve(paths["raw_smap"], base=data_root)
    return Config(study=study, study_file=study_file, data_root=data_root, raw_smap=raw_smap)


def check_study(study: dict[str, Any], study_file: Path) -> None:
    """Stop early, with a clear message, on settings every step relies on."""
    name = str(study.get("area", {}).get("name", ""))
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError(f"{study_file}: area.name {name!r} must use only letters, digits, _ or -")
    try:
        ZoneInfo(str(study.get("time_zone")))
    except (ZoneInfoNotFoundError, ValueError):
        raise ValueError(f"{study_file}: time_zone {study.get('time_zone')!r} is not a known time zone "
                         "name (examples: America/Chicago, Europe/Berlin, Asia/Kolkata)") from None
    for old in ("extract_period", "study_period"):
        if old in study:
            raise ValueError(f"{study_file}: {old} was replaced by period (one start and end for every step)")
    start, end = study.get("period", {}).get("start"), study.get("period", {}).get("end")
    if not (isinstance(start, date) and isinstance(end, date)) or end < start:
        raise ValueError(f"{study_file}: period needs start and end dates (YYYY-MM-DD), start before end")
    smap = study.get("smap", {})
    if "cube_variables" in smap:
        raise ValueError(f"{study_file}: smap.cube_variables was removed; step 01 now copies every variable "
                         "in smap.variables except tb_time_utc, EASE_row_index and EASE_column_index")
    targets, variables = smap.get("targets") or [], smap.get("variables") or []
    if not targets:
        raise ValueError(f"{study_file}: smap.targets must name at least one variable to fill")
    not_read = [name for name in targets if name not in variables]
    if not_read:
        raise ValueError(f"{study_file}: smap.targets {not_read} must also be listed in smap.variables")


def period(study: dict[str, Any]) -> tuple[date, date]:
    """First and last local date of the study."""
    return study["period"]["start"], study["period"]["end"]


def period_years(study: dict[str, Any]) -> list[int]:
    """Every calendar year the period touches."""
    start, end = period(study)
    return list(range(start.year, end.year + 1))


def cube_file_name(study: dict[str, Any], year: int) -> str:
    """Name of the step 01 cube of one year, e.g. smap_iowa_2018.nc."""
    return f"smap_{study['area']['name']}_{year}.nc"


def write_run_info(cfg: Config, out_dir: Path) -> None:
    """Save, next to a step's outputs, how the step was run.

    run_info.txt      start time, command, git commit, Python version, data folders
    study_used.yaml   exact copy of the study settings the step ran with
    """
    lines = [
        f"started:    {datetime.now().isoformat(timespec='seconds')}",
        f"command:    {' '.join(sys.argv)}",
        f"git commit: {git_commit()}",
        f"python:     {sys.version.split()[0]}",
        f"data_root:  {cfg.data_root}",
        f"raw_smap:   {cfg.raw_smap}",
    ]
    (out_dir / "run_info.txt").write_text("\n".join(lines) + "\n")
    shutil.copyfile(cfg.study_file, out_dir / "study_used.yaml")


def git_commit() -> str:
    """Short hash of the current commit, noting uncommitted changes."""
    try:
        commit = _git("rev-parse", "--short", "HEAD")
        changes = _git("status", "--porcelain")
    except (OSError, subprocess.CalledProcessError):
        return "unknown (not a git repository, or no commit yet)"
    return f"{commit} plus uncommitted changes" if changes else commit


def _git(*args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(REPO_ROOT), *args],
        capture_output=True, text=True, check=True,
    )
    return result.stdout.strip()


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open() as handle:
        return yaml.safe_load(handle)


def _resolve(path_text: str, base: Path) -> Path:
    """Expand "~" and read a relative path relative to base."""
    path = Path(path_text).expanduser()
    return path if path.is_absolute() else base / path
