from datetime import date
import numpy as np
from hypothesis import given, strategies as st, settings

from conventions import (
    DayCountConvention,
    BusinessDayConvention,
    year_fraction,
    adjust_business_day,
)
from schedule import BondTermSheet
from pricer import price_bond_from_yield, price_bond_from_clean_price


def test_invariant_clean_dirty_accrued_parity():
    bond = BondTermSheet(
        isin="TEST_PARITY",
        face_value=100.0,
        coupon_rate=0.06,
        frequency=2,
        issue_date=date(2025, 1, 1),
        maturity_date=date(2030, 1, 1),
        day_count=DayCountConvention.ACT_365F,
    )
    res = price_bond_from_yield(bond, date(2026, 4, 15), ytm=0.065)
    assert np.isclose(res.dirty_price, res.clean_price + res.accrued_interest, atol=1e-12)


def test_invariant_par_bond_pricing():
    bond = BondTermSheet(
        isin="TEST_PAR",
        face_value=100.0,
        coupon_rate=0.08,
        frequency=2,
        issue_date=date(2025, 1, 1),
        maturity_date=date(2030, 1, 1),
        day_count=DayCountConvention.THIRTY_360_US,
        bdc=BusinessDayConvention.UNADJUSTED,
    )
    res = price_bond_from_yield(bond, date(2026, 1, 1), ytm=0.08)
    assert np.isclose(res.accrued_interest, 0.0, atol=1e-12)
    assert np.isclose(res.clean_price, 100.0, atol=1e-11)
    assert np.isclose(res.dirty_price, 100.0, atol=1e-11)


def test_edge_leap_year_act_act_isda():
    yf_leap = year_fraction(date(2024, 1, 1), date(2025, 1, 1), DayCountConvention.ACT_ACT_ISDA)
    yf_non_leap = year_fraction(date(2025, 1, 1), date(2026, 1, 1), DayCountConvention.ACT_ACT_ISDA)
    assert np.isclose(yf_leap, 1.0, atol=1e-12)
    assert np.isclose(yf_non_leap, 1.0, atol=1e-12)


def test_edge_modified_following_month_boundary():
    rolled = adjust_business_day(date(2026, 1, 31), BusinessDayConvention.MODIFIED_FOLLOWING)
    assert rolled == date(2026, 1, 30)


def test_edge_negative_yield_convergence():
    bond = BondTermSheet(
        isin="TEST_NEG_YIELD",
        face_value=100.0,
        coupon_rate=0.01,
        frequency=1,
        issue_date=date(2025, 1, 1),
        maturity_date=date(2030, 1, 1),
    )
    res = price_bond_from_yield(bond, date(2026, 6, 1), ytm=-0.015)
    assert res.clean_price > 100.0
    inv = price_bond_from_clean_price(bond, date(2026, 6, 1), res.clean_price)
    assert np.isclose(inv.ytm, -0.015, atol=1e-11)


@settings(max_examples=150)
@given(
    coupon=st.floats(min_value=0.0, max_value=0.20),
    ytm=st.floats(min_value=-0.05, max_value=0.35),
    freq=st.sampled_from([1, 2, 4, 12]),
)
def test_property_monotonicity_convexity_and_bijection(coupon: float, ytm: float, freq: int):
    bond = BondTermSheet(
        isin="HYP_BOND",
        face_value=100.0,
        coupon_rate=coupon,
        frequency=freq,
        issue_date=date(2024, 1, 1),
        maturity_date=date(2031, 1, 1),
        day_count=DayCountConvention.ACT_365F,
    )
    settlement = date(2026, 7, 15)
    r1 = price_bond_from_yield(bond, settlement, ytm)
    r2 = price_bond_from_yield(bond, settlement, ytm + 0.001)

    assert r2.dirty_price < r1.dirty_price
    assert r1.convexity > 0.0

    rt = price_bond_from_clean_price(bond, settlement, r1.clean_price)
    assert np.isclose(rt.ytm, ytm, atol=1e-10)
