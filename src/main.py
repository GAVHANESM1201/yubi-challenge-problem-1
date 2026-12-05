from datetime import date
import time
import numpy as np
from conventions import DayCountConvention, BusinessDayConvention
from schedule import BondTermSheet
from pricer import (
    price_bond_from_yield,
    price_bond_from_clean_price,
    price_batch_numba,
)


def run_benchmark(n_bonds: int = 100_000) -> dict:
    rng = np.random.default_rng(42)
    max_cf = 20
    cf_2d = rng.uniform(2.5, 4.5, size=(n_bonds, max_cf))
    cf_2d[:, -1] += 100.0
    t_2d = np.tile(np.linspace(0.5, 10.0, max_cf), (n_bonds, 1))
    ytms = rng.uniform(0.03, 0.12, size=n_bonds)
    freqs = np.full(n_bonds, 2, dtype=np.int64)

    _ = price_batch_numba(cf_2d[:10], t_2d[:10], ytms[:10], freqs[:10])

    t0 = time.perf_counter()
    _ = price_batch_numba(cf_2d, t_2d, ytms, freqs)
    t1 = time.perf_counter()
    batch_elapsed = t1 - t0
    throughput = n_bonds / batch_elapsed

    latencies_us = np.empty(10_000, dtype=np.float64)
    for i in range(10_000):
        s = time.perf_counter_ns()
        _ = price_batch_numba(cf_2d[i : i + 1], t_2d[i : i + 1], ytms[i : i + 1], freqs[i : i + 1])
        e = time.perf_counter_ns()
        latencies_us[i] = (e - s) / 1_000.0

    return {
        "n_bonds": n_bonds,
        "batch_time_ms": batch_elapsed * 1000.0,
        "throughput_bonds_per_sec": throughput,
        "p50_us": float(np.percentile(latencies_us, 50)),
        "p99_us": float(np.percentile(latencies_us, 99)),
        "p99_9_us": float(np.percentile(latencies_us, 99.9)),
    }


def main():
    settlement = date(2026, 12, 7)

    portfolio = [
        BondTermSheet(
            isin="INE001A07SO1",
            face_value=100.0,
            coupon_rate=0.0785,
            frequency=2,
            issue_date=date(2024, 6, 15),
            maturity_date=date(2029, 6, 15),
            day_count=DayCountConvention.ACT_365F,
            bdc=BusinessDayConvention.MODIFIED_FOLLOWING,
        ),
        BondTermSheet(
            isin="US912828YV68",
            face_value=100.0,
            coupon_rate=0.0425,
            frequency=2,
            issue_date=date(2025, 1, 10),
            first_coupon_date=date(2025, 5, 15),
            maturity_date=date(2030, 5, 15),
            day_count=DayCountConvention.THIRTY_360_US,
            bdc=BusinessDayConvention.FOLLOWING,
        ),
        BondTermSheet(
            isin="INE020B08AM9",
            face_value=100.0,
            coupon_rate=0.0850,
            frequency=1,
            issue_date=date(2024, 12, 7),
            maturity_date=date(2028, 12, 7),
            day_count=DayCountConvention.ACT_ACT_ISDA,
            amortization_schedule=(0.20, 0.20, 0.30, 0.30),
        ),
    ]

    print("=== YUBI HIGH-PRECISION BOND PRICING ENGINE ===\n")
    market_yields = [0.0810, 0.0440, 0.0825]

    for bond, y in zip(portfolio, market_yields):
        res = price_bond_from_yield(bond, settlement, ytm=y)
        roundtrip = price_bond_from_clean_price(bond, settlement, clean_price=res.clean_price)
        ytm_err = abs(res.ytm - roundtrip.ytm)

        print(f"ISIN: {res.isin} | DayCount: {bond.day_count.value}")
        print(f"  Dirty Price : {res.dirty_price:.8f} | Clean Price : {res.clean_price:.8f}")
        print(f"  Accrued Int : {res.accrued_interest:.8f} | Input YTM   : {res.ytm*100:.4f}%")
        print(f"  Mod Duration: {res.modified_duration:.6f} yrs | DV01        : {res.dv01:.6f}")
        print(f"  Convexity   : {res.convexity:.6f}     | Demand Elast: {res.price_elasticity_of_demand:.4f}")
        print(f"  Round-Trip YTM Parity Error: {ytm_err:.2e}\n")

    stats = run_benchmark(100_000)
    print("=== EMPIRICAL THROUGHPUT & LATENCY BENCHMARKS ===")
    print(f"Portfolio Size : {stats['n_bonds']:,} instruments (20 cash flows each)")
    print(f"Batch Elapsed  : {stats['batch_time_ms']:.2f} ms")
    print(f"Throughput     : {stats['throughput_bonds_per_sec']:,.0f} bonds/sec")
    print(f"Latency p50    : {stats['p50_us']:.2f} us")
    print(f"Latency p99    : {stats['p99_us']:.2f} us")
    print(f"Latency p99.9  : {stats['p99_9_us']:.2f} us")


if __name__ == "__main__":
    main()
