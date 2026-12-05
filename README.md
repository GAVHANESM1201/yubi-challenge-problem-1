# Yubi High-Precision Bond Pricing Engine

Deterministic, Numba-compiled fixed-income valuation, risk analytics, and yield-inversion engine.

## Architecture
- `src/conventions.py`: ISDA day-count fractions (`ACT/360`, `ACT/365F`, `ACT/ACT_ISDA`, `30/360_US`, `30E/360`) and business-day roll conventions.
- `src/schedule.py`: Backward-anchored cash-flow generator supporting irregular front/back stubs, zero-coupon bonds, and amortizing schedules.
- `src/pricer.py`: LLVM-compiled (`@njit`) pricing kernels, safeguarded Newton-Raphson/Bisection YTM solver, analytical Greeks (Macaulay/Modified Duration, DV01, Convexity), and Price Elasticity of Demand.
- `tests/test_invariants.py`: Unit, edge-case, and Hypothesis property-based invariant verification suite.

## One-Command Execution
Run locally (requires Python 3.12+):
```bash
make run
```
Or execute inside a completely reproducible pinned container:
```bash
make docker-run
```
