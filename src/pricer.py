from dataclasses import dataclass
import numpy as np
from numba import njit
from schedule import BondTermSheet, build_cash_flow_schedule
from datetime import date


@dataclass(frozen=True)
class ValuationResult:
    isin: str
    dirty_price: float
    clean_price: float
    accrued_interest: float
    ytm: float
    macaulay_duration: float
    modified_duration: float
    dv01: float
    convexity: float
    price_elasticity_of_yield: float
    price_elasticity_of_demand: float


@njit(fastmath=False, cache=True)
def _dirty_price_periodic(cash_flows: np.ndarray, t: np.ndarray, ytm: float, freq: int) -> float:
    f = float(freq) if freq > 0 else 1.0
    base = 1.0 + ytm / f
    if base <= 1e-12:
        return np.inf
    pv = 0.0
    for i in range(cash_flows.shape[0]):
        pv += cash_flows[i] * (base ** (-f * t[i]))
    return pv


@njit(fastmath=False, cache=True)
def _dirty_price_and_derivatives(
    cash_flows: np.ndarray, t: np.ndarray, ytm: float, freq: int
) -> tuple[float, float, float, float]:
    f = float(freq) if freq > 0 else 1.0
    base = 1.0 + ytm / f
    pv = 0.0
    dp_dy = 0.0
    d2p_dy2 = 0.0
    mac_num = 0.0

    for i in range(cash_flows.shape[0]):
        ti = t[i]
        df = base ** (-f * ti)
        pv_i = cash_flows[i] * df
        pv += pv_i
        mac_num += ti * pv_i
        dp_dy += -ti * pv_i / base
        d2p_dy2 += ti * (ti + 1.0 / f) * pv_i / (base * base)

    return pv, dp_dy, d2p_dy2, mac_num


@njit(fastmath=False, cache=True)
def solve_ytm_numba(
    cash_flows: np.ndarray,
    t: np.ndarray,
    target_dirty_price: float,
    freq: int,
    tol: float = 1e-13,
    max_iter: int = 100,
) -> float:
    f = float(freq) if freq > 0 else 1.0
    low = -0.99 * f + 1e-6
    high = 5.0
    y = 0.05

    for _ in range(max_iter):
        pv, dp_dy, _, _ = _dirty_price_and_derivatives(cash_flows, t, y, freq)
        diff = pv - target_dirty_price
        if abs(diff) < tol:
            return y

        if diff > 0.0:
            low = max(low, y)
        else:
            high = min(high, y)

        if abs(dp_dy) > 1e-14:
            y_next = y - diff / dp_dy
            if low < y_next < high:
                y = y_next
                continue

        y = 0.5 * (low + high)

    return y


@njit(fastmath=False, cache=True)
def price_batch_numba(
    cash_flows_2d: np.ndarray,
    t_2d: np.ndarray,
    ytms: np.ndarray,
    freqs: np.ndarray,
) -> np.ndarray:
    n_bonds = cash_flows_2d.shape[0]
    n_cf = cash_flows_2d.shape[1]
    out_prices = np.empty(n_bonds, dtype=np.float64)

    for b in range(n_bonds):
        f = float(freqs[b]) if freqs[b] > 0 else 1.0
        base = 1.0 + ytms[b] / f
        pv = 0.0
        for i in range(n_cf):
            cf = cash_flows_2d[b, i]
            if cf != 0.0:
                pv += cf * (base ** (-f * t_2d[b, i]))
        out_prices[b] = pv

    return out_prices


def compute_price_elasticity_of_demand(
    clean_price: float,
    dirty_price: float,
    modified_duration: float,
    base_demand_qty: float,
    yield_sensitivity_beta: float = 12.5,
    price_shock_bps: float = 1.0,
) -> float:
    if clean_price <= 0.0 or modified_duration <= 0.0 or base_demand_qty <= 0.0:
        return 0.0
    rel_price_change = price_shock_bps / 10_000.0
    delta_p = clean_price * rel_price_change
    delta_y = -(delta_p / dirty_price) / modified_duration
    rel_qty_change = yield_sensitivity_beta * delta_y
    return rel_qty_change / rel_price_change


def price_bond_from_yield(
    term: BondTermSheet,
    settlement_date: date,
    ytm: float,
    base_demand_qty: float = 1_000_000.0,
    yield_sensitivity_beta: float = 12.5,
) -> ValuationResult:
    sched = build_cash_flow_schedule(term, settlement_date)
    dirty, dp_dy, d2p_dy2, mac_num = _dirty_price_and_derivatives(
        sched.cash_flows, sched.year_fractions, ytm, term.frequency
    )
    clean = dirty - sched.accrued_interest
    mac_dur = mac_num / dirty
    f = float(term.frequency) if term.frequency > 0 else 1.0
    mod_dur = mac_dur / (1.0 + ytm / f)
    dv01 = -dp_dy * 0.0001
    convexity = d2p_dy2 / dirty
    yield_elasticity = -mod_dur * ytm
    demand_elasticity = compute_price_elasticity_of_demand(
        clean_price=clean,
        dirty_price=dirty,
        modified_duration=mod_dur,
        base_demand_qty=base_demand_qty,
        yield_sensitivity_beta=yield_sensitivity_beta,
    )

    return ValuationResult(
        isin=term.isin,
        dirty_price=dirty,
        clean_price=clean,
        accrued_interest=sched.accrued_interest,
        ytm=ytm,
        macaulay_duration=mac_dur,
        modified_duration=mod_dur,
        dv01=dv01,
        convexity=convexity,
        price_elasticity_of_yield=yield_elasticity,
        price_elasticity_of_demand=demand_elasticity,
    )


def price_bond_from_clean_price(
    term: BondTermSheet,
    settlement_date: date,
    clean_price: float,
) -> ValuationResult:
    sched = build_cash_flow_schedule(term, settlement_date)
    target_dirty = clean_price + sched.accrued_interest
    ytm = solve_ytm_numba(sched.cash_flows, sched.year_fractions, target_dirty, term.frequency)
    return price_bond_from_yield(term, settlement_date, ytm)
