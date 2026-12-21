"""Tests for the checks on study.yaml (smapstack.config.check_study)."""

import datetime as dt
from pathlib import Path

import pytest

from smapstack.config import check_study

STUDY_FILE = Path("study.yaml")


def valid_study() -> dict:
    """The smallest study settings that pass every check."""
    return {
        "area": {"name": "iowa"},
        "time_zone": "America/Chicago",
        "period": {"start": dt.date(2015, 3, 31), "end": dt.date(2021, 12, 31)},
        "smap": {
            "targets": ["tb_h_corrected", "tb_v_corrected"],
            "variables": ["tb_h_corrected", "tb_v_corrected", "tb_time_utc"],
        },
    }


def test_valid_study_passes():
    check_study(valid_study(), STUDY_FILE)


def test_targets_are_required():
    study = valid_study()
    study["smap"]["targets"] = []
    with pytest.raises(ValueError, match="smap.targets must name"):
        check_study(study, STUDY_FILE)


def test_every_target_must_be_read():
    study = valid_study()
    study["smap"]["targets"] = ["tb_h_corrected", "soil_moisture"]
    with pytest.raises(ValueError, match=r"\['soil_moisture'\] must also be listed"):
        check_study(study, STUDY_FILE)


def test_end_before_start_is_refused():
    study = valid_study()
    study["period"]["end"] = dt.date(2014, 1, 1)
    with pytest.raises(ValueError, match="start before end"):
        check_study(study, STUDY_FILE)


def test_old_cube_variables_is_refused():
    study = valid_study()
    study["smap"]["cube_variables"] = ["soil_moisture"]
    with pytest.raises(ValueError, match="cube_variables was removed"):
        check_study(study, STUDY_FILE)
