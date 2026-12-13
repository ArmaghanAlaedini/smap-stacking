"""Small helpers for the plain-text summaries that the steps write."""

from __future__ import annotations

import datetime as dt


def date_ranges(days: list[dt.date]) -> list[str]:
    """Group consecutive dates into readable ranges, e.g. "2019-06-20 to 2019-07-22 (33 days)"."""
    ranges = []
    for day in sorted(days):
        if ranges and (day - ranges[-1][1]).days == 1:
            ranges[-1][1] = day
        else:
            ranges.append([day, day])
    texts = []
    for start, end in ranges:
        length = (end - start).days + 1
        texts.append(str(start) if length == 1 else f"{start} to {end} ({length} days)")
    return texts
