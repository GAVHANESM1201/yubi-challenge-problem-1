from datetime import date, timedelta
from enum import Enum
import calendar


class DayCountConvention(str, Enum):
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ISDA = "ACT/ACT_ISDA"
    THIRTY_360_US = "30/360_US"
    THIRTY_E_360 = "30E/360"


class BusinessDayConvention(str, Enum):
    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"


def is_weekend(d: date) -> bool:
    return d.weekday() >= 5


def adjust_business_day(
    d: date,
    convention: BusinessDayConvention,
    holidays: frozenset[date] = frozenset(),
) -> date:
    if convention == BusinessDayConvention.UNADJUSTED:
        return d

    def is_holiday_or_weekend(dt: date) -> bool:
        return is_weekend(dt) or (dt in holidays)

    if not is_holiday_or_weekend(d):
        return d

    if convention == BusinessDayConvention.FOLLOWING:
        curr = d
        while is_holiday_or_weekend(curr):
            curr += timedelta(days=1)
        return curr

    if convention == BusinessDayConvention.PRECEDING:
        curr = d
        while is_holiday_or_weekend(curr):
            curr -= timedelta(days=1)
        return curr

    if convention == BusinessDayConvention.MODIFIED_FOLLOWING:
        curr = d
        while is_holiday_or_weekend(curr):
            curr += timedelta(days=1)
        if curr.month != d.month:
            curr = d
            while is_holiday_or_weekend(curr):
                curr -= timedelta(days=1)
        return curr

    raise ValueError(f"Unsupported business day convention: {convention}")


def year_fraction(start: date, end: date, convention: DayCountConvention) -> float:
    if end < start:
        raise ValueError(f"End date {end} precedes start date {start}")
    if start == end:
        return 0.0

    if convention == DayCountConvention.ACT_360:
        return (end - start).days / 360.0

    if convention == DayCountConvention.ACT_365F:
        return (end - start).days / 365.0

    if convention == DayCountConvention.ACT_ACT_ISDA:
        if start.year == end.year:
            denom = 366.0 if calendar.isleap(start.year) else 365.0
            return (end - start).days / denom
        total = 0.0
        curr = start
        while curr.year < end.year:
            next_jan1 = date(curr.year + 1, 1, 1)
            denom = 366.0 if calendar.isleap(curr.year) else 365.0
            total += (next_jan1 - curr).days / denom
            curr = next_jan1
        denom_end = 366.0 if calendar.isleap(end.year) else 365.0
        total += (end - curr).days / denom_end
        return total

    if convention == DayCountConvention.THIRTY_360_US:
        d1, m1, y1 = start.day, start.month, start.year
        d2, m2, y2 = end.day, end.month, end.year
        if d1 == 31:
            d1 = 30
        if d2 == 31 and d1 >= 30:
            d2 = 30
        return ((360 * (y2 - y1)) + (30 * (m2 - m1)) + (d2 - d1)) / 360.0

    if convention == DayCountConvention.THIRTY_E_360:
        d1 = min(start.day, 30)
        d2 = min(end.day, 30)
        return ((360 * (end.year - start.year)) + (30 * (end.month - start.month)) + (d2 - d1)) / 360.0

    raise ValueError(f"Unsupported day count convention: {convention}")
