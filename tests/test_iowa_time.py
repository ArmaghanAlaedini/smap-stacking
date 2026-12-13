"""Checks of the UTC -> Iowa conversion, including both daylight-saving switches.

Run from the repository folder:  pytest
"""

import numpy as np

from smapstack.iowa_time import count_unreadable_ms, parse_utc, to_local

TZ = "America/Chicago"


def convert(text):
    utc = parse_utc(np.array([text]))
    local, offset, date = to_local(utc, TZ)
    return str(local[0]), int(offset[0]), str(date[0])


def test_summer_pm_after_utc_midnight_is_previous_iowa_evening():
    # 00:05 UTC on 15 July = 19:05 CDT on 14 July
    assert convert("2022-07-15T00:05:00.000Z") == ("2022-07-14T19:05:00.000", -5, "2022-07-14")


def test_winter_pm_after_utc_midnight_is_previous_iowa_evening():
    # 00:05 UTC on 15 January = 18:05 CST on 14 January
    assert convert("2022-01-15T00:05:00.000Z") == ("2022-01-14T18:05:00.000", -6, "2022-01-14")


def test_pm_before_utc_midnight_stays_on_the_same_date():
    assert convert("2022-07-14T23:40:00.000Z") == ("2022-07-14T18:40:00.000", -5, "2022-07-14")


def test_am_stays_on_the_file_date():
    assert convert("2018-07-01T12:34:00.000Z") == ("2018-07-01T07:34:00.000", -5, "2018-07-01")
    assert convert("2018-01-01T12:34:00.000Z") == ("2018-01-01T06:34:00.000", -6, "2018-01-01")


def test_spring_switch_day():
    # Daylight saving began 2018-03-11 at 02:00 local time.
    assert convert("2018-03-11T12:30:00.000Z") == ("2018-03-11T07:30:00.000", -5, "2018-03-11")
    assert convert("2018-03-10T12:30:00.000Z") == ("2018-03-10T06:30:00.000", -6, "2018-03-10")
    assert convert("2018-03-12T00:05:00.000Z") == ("2018-03-11T19:05:00.000", -5, "2018-03-11")


def test_autumn_switch_day():
    # Daylight saving ended 2018-11-04 at 02:00 local time.
    assert convert("2018-11-04T12:30:00.000Z") == ("2018-11-04T06:30:00.000", -6, "2018-11-04")
    assert convert("2018-11-03T12:30:00.000Z") == ("2018-11-03T07:30:00.000", -5, "2018-11-03")
    assert convert("2018-11-05T00:05:00.000Z") == ("2018-11-04T18:05:00.000", -6, "2018-11-04")


def test_text_that_is_not_a_time_gives_missing():
    utc = parse_utc(np.array(["", "N/A", "-9999"]))
    local, offset, date = to_local(utc, TZ)
    assert np.isnat(utc).all() and np.isnat(local).all() and np.isnat(date).all()
    assert (offset == 0).all()


def test_unreadable_milliseconds_read_as_zero():
    # Found in SMAP_L3_SM_P_E_20180702 AM, array position (15, 36)
    assert convert("2018-07-02T12:24:53.***Z") == ("2018-07-02T07:24:53.000", -5, "2018-07-02")
    # just before UTC midnight: rounding down keeps the pixel on the right date
    assert convert("2018-07-02T23:59:59.***Z")[2] == "2018-07-02"
    assert count_unreadable_ms(np.array(["2018-07-02T12:24:53.***Z", "2018-07-02T12:24:54.343Z"])) == 1
