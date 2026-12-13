"""Checks of the pixel status rules, one case per row of the agreed table.

Run from the repository folder:  pytest
"""

import numpy as np
import pytest

from smapstack.pixel_status import assign_status, rules_from_settings

FLAG_RULES = {
    "urban": {"surface_bits": [3], "status": "empty"},
    "open_water": {"surface_bits": [0, 1], "status": "empty"},
    "coast": {"surface_bits": [2], "status": "empty"},
    "frozen_or_snow": {"surface_bits": [5, 8], "status": "empty"},
    "rain_at_overpass": {"surface_bits": [4], "status": "fill"},
    "dense_vegetation": {"surface_bits": [10], "status": "observed"},
}
IGNORED = [7]
RULES = rules_from_settings(FLAG_RULES)
NAMES = [rule.name for rule in RULES]


def label(observed, has_sm, qual, surface):
    status, rule = assign_status(np.array([observed]), np.array([has_sm]), np.array([qual], dtype=np.uint16),
                                 np.array([surface], dtype=np.uint16), RULES, IGNORED)
    return int(status[0]), NAMES[rule[0]]


def test_recommended_is_observed():
    assert label(True, True, 0, 0) == (0, "recommended")
    assert label(True, True, 8, 0) == (0, "recommended")          # 8: freeze/thaw retrieval failed only


def test_no_pass_is_fill():
    assert label(False, False, 65534, 65534) == (1, "no_pass")


def test_dense_vegetation_is_observed():
    assert label(True, True, 1, 1024) == (0, "dense_vegetation")


def test_rain_is_fill():
    assert label(True, True, 1, 16) == (1, "rain_at_overpass")


def test_dense_vegetation_and_rain_is_fill():
    assert label(True, True, 1, 1024 + 16) == (1, "rain_at_overpass")


def test_urban_water_coast_frozen_are_empty():
    assert label(True, True, 1, 8) == (2, "urban")
    assert label(True, True, 1, 1 + 2) == (2, "open_water")
    assert label(True, True, 0, 4) == (2, "coast")
    assert label(True, True, 1, 256) == (2, "frozen_or_snow")
    assert label(True, True, 1, 32) == (2, "frozen_or_snow")


def test_urban_beats_rain():
    assert label(True, True, 1, 8 + 16) == (2, "urban")


def test_skipped_retrievals():
    assert label(True, False, 7, 0) == (1, "no_retrieval")
    assert label(True, False, 15, 128 + 8) == (2, "urban")        # the skipped urban pixel in the deck
    assert label(True, False, 7, 16) == (1, "rain_at_overpass")
    assert label(True, False, 7, 1024) == (1, "no_retrieval")     # no value, so it cannot be observed


def test_not_recommended_without_a_listed_reason_is_fill():
    assert label(True, True, 1, 0) == (1, "not_recommended_other")
    assert label(True, True, 1, 128) == (1, "not_recommended_other")


def test_radiometer_freeze_thaw_bit_is_ignored():
    assert label(True, True, 0, 128) == (0, "recommended")


def test_bit_without_a_rule_stops():
    with pytest.raises(ValueError, match="bit 9"):
        label(True, True, 1, 512)                                 # mountainous terrain
