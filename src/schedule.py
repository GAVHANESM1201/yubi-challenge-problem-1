from dataclasses import dataclass, field
from datetime import date
import calendar
import numpy as np
from conventions import (
    DayCountConvention,
    BusinessDayConvention,
    adjust_business_day,
    year_fraction,
)


def _add_months(d: date, months: int) -> date:
    total_months = (d.year * 12 + (d.month - 1)) + months
    year = total_months // 12
    month = (total_months % 12) + 1
    max_day = calendar.monthrange(year, month)[1]
    return date(year, month, min(d.day, max_day))


@dataclass(frozen=True)
class BondTermSheet:
    isin: str
    face_value: float
    coupon_rate: float
    frequency: int
    issue_date: date
    maturity_date: date
    day_count: DayCountConvention = DayCountConvention.ACT_365F
    bdc: BusinessDayConvention = BusinessDayConvention.MODIFIED_FOLLOWING
    first_coupon_date: date | None = None
    penultimate_coupon_date: date | None = None
    amortization_schedule: tuple[float, ...] = ()
    holidays: frozenset[date] = field(default_factory=frozenset)

    def __post_init__(self):
        if self.face_value <= 0:
            raise ValueError("Face value must be strictly positive.")
        if self.maturity_date <= self.issue_date:
            raise ValueError("Maturity date must be strictly after issue date.")
        if self.frequency not in (0, 1, 2, 4, 12):
            raise ValueError("Frequency must be 0, 1, 2, 4, or 12.")
        if self.amortization_schedule and not np.isclose(sum(self.amortization_schedule), 1.0, atol=1e-9):
            raise ValueError("Amortization schedule fractions must sum to 1.0.")


@dataclass(frozen=True)
class CashFlowSchedule:
    accrual_starts: tuple[date, ...]
    accrual_ends: tuple[date, ...]
    payment_dates: tuple[date, ...]
    year_fractions: np.ndarray
    accrual_fractions: np.ndarray
    cash_flows: np.ndarray
    accrued_interest: float


def build_cash_flow_schedule(term: BondTermSheet, settlement_date: date) -> CashFlowSchedule:
    if settlement_date < term.issue_date or settlement_date >= term.maturity_date:
        raise ValueError("Settlement date must be within [issue_date, maturity_date).")

    if term.frequency == 0:
        pay_dt = adjust_business_day(term.maturity_date, term.bdc, term.holidays)
        t_i = year_fraction(settlement_date, pay_dt, term.day_count)
        return CashFlowSchedule(
            accrual_starts=(term.issue_date,),
            accrual_ends=(term.maturity_date,),
            payment_dates=(pay_dt,),
            year_fractions=np.array([t_i], dtype=np.float64),
            accrual_fractions=np.array([year_fraction(term.issue_date, term.maturity_date, term.day_count)], dtype=np.float64),
            cash_flows=np.array([term.face_value], dtype=np.float64),
            accrued_interest=0.0,
        )

    step_months = 12 // term.frequency

    unadjusted_dates = [term.maturity_date]
    anchor = term.penultimate_coupon_date if term.penultimate_coupon_date else term.maturity_date
    if anchor < term.maturity_date:
        unadjusted_dates.append(anchor)

    k = 1
    while True:
        prev_dt = _add_months(anchor, -k * step_months)
        if term.first_coupon_date and prev_dt <= term.first_coupon_date:
            unadjusted_dates.append(term.first_coupon_date)
            break
        if prev_dt <= term.issue_date:
            break
        unadjusted_dates.append(prev_dt)
        k += 1

    unadjusted_dates.append(term.issue_date)
    unadjusted_dates = sorted(set(unadjusted_dates))

    accrued_interest = 0.0
    outstanding_principal = term.face_value

    n_periods = len(unadjusted_dates) - 1
    if term.amortization_schedule:
        if len(term.amortization_schedule) != n_periods:
            raise ValueError(f"Amortization schedule length ({len(term.amortization_schedule)}) != periods ({n_periods}).")
        principal_redemptions = [term.face_value * w for w in term.amortization_schedule]
    else:
        principal_redemptions = [0.0] * (n_periods - 1) + [term.face_value]

    starts, ends, pay_dates = [], [], []
    t_list, alpha_list, cf_list = [], [], []

    for idx in range(n_periods):
        p_start = unadjusted_dates[idx]
        p_end = unadjusted_dates[idx + 1]
        p_pay = adjust_business_day(p_end, term.bdc, term.holidays)

        alpha = year_fraction(p_start, p_end, term.day_count)
        coupon_cf = outstanding_principal * term.coupon_rate * alpha
        total_cf = coupon_cf + principal_redemptions[idx]

        if p_start <= settlement_date < p_end:
            accrued_alpha = year_fraction(p_start, settlement_date, term.day_count)
            accrued_interest = outstanding_principal * term.coupon_rate * accrued_alpha

        if p_pay > settlement_date:
            starts.append(p_start)
            ends.append(p_end)
            pay_dates.append(p_pay)
            t_list.append(year_fraction(settlement_date, p_pay, term.day_count))
            alpha_list.append(alpha)
            cf_list.append(total_cf)

        outstanding_principal -= principal_redemptions[idx]

    return CashFlowSchedule(
        accrual_starts=tuple(starts),
        accrual_ends=tuple(ends),
        payment_dates=tuple(pay_dates),
        year_fractions=np.array(t_list, dtype=np.float64),
        accrual_fractions=np.array(alpha_list, dtype=np.float64),
        cash_flows=np.array(cf_list, dtype=np.float64),
        accrued_interest=accrued_interest,
    )
