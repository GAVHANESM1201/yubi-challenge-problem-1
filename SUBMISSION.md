Submission Header: Problem 1 - High-Precision Bond Pricing Engine
Candidate Name: Shreyash Gavhane
Institution & Roll Identifier: Vellore Institute of Technology | [23BCI0198]
GitHub Repository Link: https://github.com/GAVHANESM1201/yubi-challenge-problem-1
Target Commit Hash: [4028cc9e1f90203d4e70fb010f940a9d7efcaa1b]

1. Problem Definition
Institutional fixed-income platforms require deterministic, sub-millisecond bond valuation that strictly enforces financial market conventions while scaling across large portfolios. Floating-point drift, naive day-count approximations, or unstable yield-to-maturity (YTM) root solvers create pricing discrepancies, arbitrage exposure, and risk miscalculations across multi-convention instruments (bullet, amortizing, zero-coupon, and irregular stub-period bonds).

2. Solution Approach with Usecase
From a desk or risk-engine perspective:
1. Define a strongly-typed `BondTermSheet` specifying coupon structure, payment frequency, day-count basis, business-day roll rule, and optional amortization weights.
2. Generate an exact `CashFlowSchedule` anchored backward from maturity to isolate irregular front/back stubs and compute accrued interest as of settlement.
3. Execute Numba-compiled pricing kernels to compute Clean/Dirty prices, analytical Greeks (Duration, DV01, Convexity), Price Elasticity of Demand, or invert market clean prices into exact YTM.
Decision Trade-off: Rather than pure Python (too slow for batch risk) or C++ with external Boost/QuantLib dependencies (heavy container build times), we paired Python 3.12 with Numba `@njit` LLVM compilation and IEEE-754 strict precision (`fastmath=False`), achieving C-level throughput with instant zero-friction Docker reproducibility.

3. User Interface Design wherever applicable
Exposed as a deterministic library API, an automated CLI benchmark runner (`src/main.py`), and a zero-dependency local fixed-income workstation (`src/web_ui.py`) featuring bidirectional YTM/Clean-Price solving, interactive SVG price-yield convexity curve plotting against the linear duration tangent, full cash-flow discounting tables, and live 100,000-bond throughput benchmarking.

4. System Architecture & Technical Approach
- Mathematical Formulation: Dirty price is evaluated via exact periodic discounting $P_{\text{dirty}} = \sum_{i=1}^N CF_i (1 + y/f)^{-f t_i}$, computing $P$, $\frac{\partial P}{\partial y}$, $\frac{\partial^2 P}{\partial y^2}$, and Macaulay numerator in a single $O(N)$ pass. YTM inversion combines Newton-Raphson with dynamic bracket tightening and bisection fallback to guarantee convergence within $10^{-13}$ even under negative yields. Price Elasticity of Demand ($\varepsilon_d = \frac{\%\Delta Q}{\%\Delta P}$) links clean-price shocks to order-book yield sensitivity via Modified Duration.
- Data Structures & Runtime: Immutable dataclasses enforce thread-safe term sheets, while contiguous NumPy `float64` arrays feed Numba LLVM kernels (`price_batch_numba`) to maximize CPU cache locality and SIMD vectorization.

5. Invariants, Concurrency & Edge Conditions
- Guaranteed Invariants:
  1. Accounting identity: $P_{\text{dirty}} \equiv P_{\text{clean}} + \text{AccruedInterest}$ within $10^{-12}$.
  2. Strict price-yield monotonicity ($\frac{\partial P}{\partial y} < 0$) and positive convexity ($\frac{\partial^2 P}{\partial y^2} > 0$) for option-free bonds.
  3. Bijective round-trip parity: $|y - \text{SolveYTM}(P_{\text{clean}}(y))| < 10^{-10}$ (empirically verified down to $1.25 \times 10^{-16}$).
- Edge & Adversarial Cases Tested: Leap-year boundary splits under `ACT/ACT_ISDA`, `30/360_US` 31st-day ISDA roll rules, `MODIFIED_FOLLOWING` month-end rollbacks, irregular front stubs, negative yields ($-5\%$), and randomized Hypothesis property fuzzing across 150 parameter combinations.

6. Empirical Benchmarks & Performance Metrics
- Environment: Python 3.12 runtime (pinned via `pyproject.toml` and `Dockerfile`), NumPy 1.26.4, Numba 0.60.0, strict IEEE-754 `float64`.
- Batch Throughput (100,000 instruments, 20 cash flows each): **2,966,118 bonds/sec** (**33.71 ms** total batch elapsed).
- Single-Instrument Latency (10,000 sequential calls): **p50 = 1.60 µs** | **p99 = 3.00 µs** | **p99.9 = 14.10 µs**.
- Multi-Convention Valuation Parity:
  - `INE001A07SO1` (`ACT/365F`, 7.85% Semi-Annual @ 8.10% YTM): Dirty `103.19983019`, Clean `99.43613156`, ModDur `2.164721` yrs, DV01 `0.022340`, Convexity `6.125202`, Demand Elasticity `-5.5638`, YTM Round-Trip Error `1.25e-16`.
  - `US912828YV68` (`30/360_US`, 4.25% Irregular Front Stub @ 4.40% YTM): Dirty `99.78285164`, Clean `99.52312942`, ModDur `3.157871` yrs, YTM Round-Trip Error `9.71e-17`.
  - `INE020B08AM9` (`ACT/ACT_ISDA`, 8.50% Amortizing @ 8.25% YTM): Dirty `60.20256704`, Clean `60.20256704`, ModDur `1.350105` yrs, YTM Round-Trip Error `2.78e-17`.

7. Trade-Off Analysis & Scalability Limits
- Trade-Offs: Disabled `fastmath=True` in Numba to prevent associative floating-point reordering from violating $10^{-12}$ accounting parity, trading ~10% peak FLOPS for strict numerical determinism.
- 10x Scale Bottleneck & Remediation: At 1M+ instruments, Python-side schedule construction (`datetime` object allocation) dominates runtime over Numba valuation. Remediation: vectorize date arithmetic into integer epoch days (`int64`) inside Numba and parallelize batch chunks via `numba.prange`.

8. AI Assistance Audit Log (Mandatory)
- Tools Used: Gemini was utilized for boilerplate scaffolding and test case ideation.
- Flawed AI Output Diagnosed & Fixed: During initial schedule generation, the AI generated forward-stepping coupon dates from `issue_date` and used `fastmath=True` in the Numba kernel. Forward-stepping misaligned irregular front stubs (failing to anchor backward from `maturity_date` per ISDA convention), while `fastmath=True` introduced `1e-9` drift on extreme-duration bonds. Both were diagnosed via property-based invariants and fixed by switching to backward maturity anchoring and strict IEEE-754 `fastmath=False`.
