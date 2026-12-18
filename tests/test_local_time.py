"""Checks of the UTC -> local time conversion: both daylight-saving switches in
Iowa, time zones east of Greenwich and off the whole hour, and which UTC files a
local date needs.

Run from the repository folder:  pytest
"""

import datetime as dt

import numpy as np

from smapstack.local_time import (NO_OFFSET, count_unreadable_ms, file_status, needed_file_offsets,
                                  offset_text, parse_utc, to_local)

TZ = "America/Chicago"


def convert(text, time_zone=TZ):
    utc = parse_utc(np.array([text]))
    local, offset, date = to_local(utc, time_zone)
    return str(local[0]), int(offset[0]), str(date[0])


def test_summer_pm_after_utc_midnight_is_previous_iowa_evening():
    # 00:05 UTC on 15 July = 19:05 CDT on 14 July
    assert convert("2022-07-15T00:05:00.000Z") == ("2022-07-14T19:05:00.000", -300, "2022-07-14")


def test_winter_pm_after_utc_midnight_is_previous_iowa_evening():
    # 00:05 UTC on 15 January = 18:05 CST on 14 January
    assert convert("2022-01-15T00:05:00.000Z") == ("2022-01-14T18:05:00.000", -360, "2022-01-14")


def test_pm_before_utc_midnight_stays_on_the_same_date():
    assert convert("2022-07-14T23:40:00.000Z") == ("2022-07-14T18:40:00.000", -300, "2022-07-14")


def test_am_stays_on_the_file_date():
    assert convert("2018-07-01T12:34:00.000Z") == ("2018-07-01T07:34:00.000", -300, "2018-07-01")
    assert convert("2018-01-01T12:34:00.000Z") == ("2018-01-01T06:34:00.000", -360, "2018-01-01")


def test_spring_switch_day():
    # Daylight saving began 2018-03-11 at 02:00 local time.
    assert convert("2018-03-11T12:30:00.000Z") == ("2018-03-11T07:30:00.000", -300, "2018-03-11")
    assert convert("2018-03-10T12:30:00.000Z") == ("2018-03-10T06:30:00.000", -360, "2018-03-10")
    assert convert("2018-03-12T00:05:00.000Z") == ("2018-03-11T19:05:00.000", -300, "2018-03-11")


def test_autumn_switch_day():
    # Daylight saving ended 2018-11-04 at 02:00 local time.
    assert convert("2018-11-04T12:30:00.000Z") == ("2018-11-04T06:30:00.000", -360, "2018-11-04")
    assert convert("2018-11-03T12:30:00.000Z") == ("2018-11-03T07:30:00.000", -300, "2018-11-03")
    assert convert("2018-11-05T00:05:00.000Z") == ("2018-11-04T18:05:00.000", -360, "2018-11-04")


def test_east_of_greenwich_moves_to_the_next_local_date():
    # 22:30 UTC on 14 July = 07:30 JST on 15 July
    assert convert("2022-07-14T22:30:00.000Z", "Asia/Tokyo") == ("2022-07-15T07:30:00.000", 540, "2022-07-15")


def test_offset_off_the_whole_hour():
    assert convert("2022-07-14T20:00:00.000Z", "Asia/Kolkata") == ("2022-07-15T01:30:00.000", 330, "2022-07-15")
    assert offset_text(330) == "UTC+5:30" and offset_text(-300) == "UTC-5" and offset_text(0) == "UTC+0"


def test_utc_zone_is_not_confused_with_no_observation():
    assert convert("2022-01-14T18:00:00.000Z", "Europe/London")[1] == 0
    assert NO_OFFSET != 0


def test_text_that_is_not_a_time_gives_missing():
    utc = parse_utc(np.array(["", "N/A", "-9999"]))
    local, offset, date = to_local(utc, TZ)
    assert np.isnat(utc).all() and np.isnat(local).all() and np.isnat(date).all()
    assert (offset == NO_OFFSET).all()


def test_unreadable_milliseconds_read_as_zero():
    # Found in SMAP_L3_SM_P_E_20180702 AM, array position (15, 36)
    assert convert("2018-07-02T12:24:53.***Z") == ("2018-07-02T07:24:53.000", -300, "2018-07-02")
    # just before UTC midnight: rounding down keeps the pixel on the right date
    assert convert("2018-07-02T23:59:59.***Z")[2] == "2018-07-02"
    assert count_unreadable_ms(np.array(["2018-07-02T12:24:53.***Z", "2018-07-02T12:24:54.343Z"])) == 1


def test_needed_files_come_from_the_data():
    assert needed_file_offsets([0, 0, 1, 0]) == [0, 1]       # Iowa evening
    assert needed_file_offsets([-1, 0]) == [-1, 0]           # a pass east of Greenwich
    assert needed_file_offsets([]) == [0]                    # no observation at all


def test_file_status_of_an_iowa_evening():
    dates = np.array(["2018-07-10", "2018-07-11", "2018-07-12", "2018-07-13"], dtype="datetime64[D]")
    available = {dt.date(2018, 7, 10), dt.date(2018, 7, 11), dt.date(2018, 7, 13)}
    # evening of D needs files D and D+1: 10 has 10 and 11; 11 lacks 12; 12 lacks 12; 13 lacks 14
    assert file_status(dates, [0, 1], available).tolist() == [0, 1, 1, 1]
    # morning of D needs file D only
    assert file_status(dates, [0], available).tolist() == [0, 0, 2, 0]
