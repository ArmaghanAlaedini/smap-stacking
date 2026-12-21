"""Checks of the pixel status rules for one TB target, one case per agreed rule.

Run from the repository folder:  pytest
"""

import numpy as np
import pytest

from smapstack.pixel_status import assign_status, rules_from_settings

FLAG_RULES = {
    "urban": {"surface_bits": [3], "status": "no_fill"},
    "open_water": {"surface_bits": [0, 1], "status": "no_fill"},
    "coast": {"surface_bits": [2], "status": "no_fill"},
    "frozen_or_snow": {"surface_bits": [5, 8], "status": "no_fill"},
    "rain_at_overpass": {"surface_bits": [4], "status": "fill"},
    "tb_unusable": {"tb_bits": [0, 1, 3, 12, 15], "status": "fill"},
    "dense_vegetation": {"surface_bits": [10], "status": "use"},
}
IGNORED_SURFACE = [7]
IGNORED_TB = [2, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14]
RULES = rules_from_settings(FLAG_RULES)
NAMES = [rule.name for rule in RULES]


def label(observed, has_tb, tb_flag, surface):
    status, rule = assign_status(np.array([observed]), np.array([has_tb]),
                                 np.array([tb_flag], dtype=np.uint16), np.array([surface], dtype=np.uint16),
                                 RULES, IGNORED_SURFACE, IGNORED_TB)
    return int(status[0]), NAMES[rule[0]]


def test_good_tb_is_use():
    assert label(True, True, 0, 0) == (0, "usable")


def test_tb_warnings_are_still_use():
    assert label(True, True, 8192, 0) == (0, "usable")            # water correction performed
    assert label(True, True, 4 + 16384, 0) == (0, "usable")       # RFI detected and corrected, TA filter


def test_unusable_tb_is_fill():
    for bits in (1, 2, 8, 4096, 32768, 1 + 4):
        assert label(True, True, bits, 0) == (1, "tb_unusable")


def test_no_pass_is_fill():
    assert label(False, False, 65534, 65534) == (1, "no_pass")


def test_no_tb_is_fill():
    assert label(True, False, 65534, 0) == (1, "no_tb")


def test_dense_vegetation_is_use():
    assert label(True, True, 0, 1024) == (0, "dense_vegetation")


def test_dense_vegetation_with_unusable_tb_is_fill():
    assert label(True, True, 1, 1024) == (1, "tb_unusable")


def test_rain_is_fill():
    assert label(True, True, 0, 16) == (1, "rain_at_overpass")
    assert label(True, True, 0, 1024 + 16) == (1, "rain_at_overpass")


def test_urban_water_coast_frozen_are_no_fill():
    assert label(True, True, 0, 8) == (2, "urban")
    assert label(True, True, 0, 1 + 2) == (2, "open_water")
    assert label(True, True, 0, 4) == (2, "coast")
    assert label(True, True, 0, 256) == (2, "frozen_or_snow")
    assert label(True, True, 0, 32) == (2, "frozen_or_snow")


def test_place_beats_measurement():
    assert label(True, True, 1, 8) == (2, "urban")                # urban and unusable TB
    assert label(True, False, 65534, 256) == (2, "frozen_or_snow")   # frozen, no TB value


def test_urban_beats_rain():
    assert label(True, True, 0, 8 + 16) == (2, "urban")


def test_radiometer_freeze_thaw_bit_is_ignored():
    assert label(True, True, 0, 128) == (0, "usable")


def test_tb_flag_is_not_read_without_tb():
    assert label(True, False, 65534, 0) == (1, "no_tb")           # 65534 sets many bits, but there is no TB


def test_surface_bit_without_a_rule_stops():
    with pytest.raises(ValueError, match="surface_flag bits with no rule: bit 9"):
        label(True, True, 0, 512)                                 # mountainous terrain


def test_tb_bit_without_a_rule_stops():
    rules = rules_from_settings(FLAG_RULES)
    with pytest.raises(ValueError, match="TB quality flag bits with no rule: bit 4"):
        assign_status(np.array([True]), np.array([True]), np.array([16], dtype=np.uint16),
                      np.array([0], dtype=np.uint16), rules, IGNORED_SURFACE, [2])


def test_a_rule_needs_one_kind_of_bits():
    with pytest.raises(ValueError, match="either surface_bits or tb_bits"):
        rules_from_settings({"both": {"surface_bits": [3], "tb_bits": [0], "status": "fill"}})
    with pytest.raises(ValueError, match="either surface_bits or tb_bits"):
        rules_from_settings({"none": {"status": "fill"}})
