# Full-range complex Bessel implementation and qualification

Principal-sheet complex `J`, `Y`, `I`, and `K` are supported across all finite
binary64 `z = x + i y`, exact split order `α = ν + n` (`0 ≤ ν < 1`, nonnegative
native integer shift `n` up to `uint64` max `2^64 - 1`), and arbitrary
allocatable nonnegative sequence lengths `n_end`. Both CPU Numba (`@njit`)
and CUDA-MLIR 0.6.1 share the exact Python kernel definitions in
`src/numba_bessel/_kernels.py` with zero device-side dynamic allocation.

## API and status contract

- **Single-shift and sequence functions:**
  - CPU `bessel{j,y,i,k}(nu, z, n=0)` split `n` at the boundary into `int64`
    halves `(n_hi, n_lo)` via `_split_offset` and call `eval_one` directly
    without sequence allocation.
  - CPU `bessel{j,y,i,k}_all(nu, z, n_end)` validate `n_end`, allocate a
    1-D `complex128` array, and fill consecutive shifts `0…n_end-1` via `fill`.
    Negative/noninteger lengths return an empty array with `OUT_OF_DOMAIN`;
    lengths exceeding host address capacity raise `MemoryError`.
  - CUDA `bessel_cuda[grid, block](kind, nu, z, out, status, first=0)` splits
    the optional host `first` offset into `(f_hi, f_lo)` `int64` halves so a
    single device kernel specialization handles all `0 ≤ first ≤ 2^64 - 1`.
- **Status codes:**
  - `OK = 0`: finite (or exact-zero) representable output within budget.
  - `OUT_OF_DOMAIN = 1`: invalid family, `nu ∉ [0, 1)`, nonfinite `z`, negative
    or noninteger shift/length, or invalid CUDA `first`.
  - `NUMERICAL_FAILURE = 2`: complete nonzero underflow or unresolved evaluation.
  - `RANGE_ERROR = 3`: established componentwise Cartesian overflow.
  - `SINGULAR = 4`: pole at `z = 0` for `Y` or `K` with nonempty output.
- **Failure and cut-lip semantics:** Every failing row writes complex NaN
  (`nan+nanj`) in both real and imaginary components. Exact `z = 0` returns
  `1+0j` (`ν = 0, n = 0`) or `0j` (higher orders) for `J`/`I`, and `SINGULAR`
  for nonempty `Y`/`K`. On the negative real axis (`x < 0, y = ±0.0`), the
  sign bit of imaginary zero selects the upper (`+0.0`) or lower (`-0.0`) lip
  before rotation/reflection. On the positive real axis (`x > 0, y = 0.0`),
  representable outputs force `im = 0.0`.
- **Accuracy target:** Strict binary64 validation budget
  `2^-40 * max(|F|, |z F′| / (16 * max(1, |z|))) + 2^-1074` outside the original
  bounded shell, and `2^-40 * max(|F|, |z F′| / 16)` across all inputs in
  `test_main.py`. Neither runtime interval enclosures nor correctly rounded
  output are provided.

## Unified numerical architecture

Both `eval_one` (scalar) and `fill` (sequence) dispatch through a single shared
`eval_shift` routine in the canonical right half-plane `Re(w) ≥ 0` (rotating
`w = turn * qy - i * turn * qx` for `J`/`Y` and `w = qx + i * qy` for `I`/`K`,
reflecting `x < 0` with `I`/`K` cut continuation, and keeping integer shifts in
`n_hi * 2^32 + n_lo` plus quarter-turn `parity = (n_lo + shift) % 4` without
forming a rounded `α` before trig reductions):

1. **Origin (`r = 0`):** Handled analytically before taking any logarithm or
   reciprocal.
2. **Huge-radius O(1) Hankel shortcut (`rw ≥ 2^30` and `α^2 / rw < 2^-45`):**
   Evaluates the leading Hankel term (`terms=0`), using the untouched `wq.imag`
   coordinate in `math.cos`/`math.sin` so platform/libdevice Payne–Hanek
   reduction preserves oscillation phase across the full `binary64` exponent
   range.
3. **Large-order Olver uniform region (`n ≥ 28`, all finite `r > 0`, all angles):**
   - **Case 5A (`r > 2 α`):** Complex double-double (`cdd`) Debye transformation
     in `u = α / wq` with split `α η = wq + Δ` preserving untouched `wq.imag`
     phase precision plus reduced `dd_sincos_reduced(Im Δ)`, with scaled
     Stokes continuation across `Im(wq + Δ) > (π/2) α` when `-1e-9 ≤ s_hi < 40`.
   - **Case 5B (`r ≤ 2 α`):** Tiny-`r` (`r < 2^-60 α`) Stirling-Debye form at
     `t = 1`; otherwise double-double computation of `σ = δ(2-δ)` (degree-40
     regular series when `|σ| ≤ 0.15`) and `W_tp = α w_tp`:
     - **Olver Airy (`|W_tp| < 24`):** Evaluates branch-safe `ζ` (`cdd_cbrt`
       before squaring when `|σ| > 0.15`), degree-22 Taylor polynomials `_AB_TAYLOR`
       for `|ζ| ≤ 0.65` or direct `U_m` / `_AIRY_A` coefficients with exact
       `(2/3) ζ^(3/2) = w_tp` identity for `|ζ| > 0.65`, and self-contained
       scaled Airy (`k_integral_scaled` for `|arg Z| ≤ π/3, |Z| > 5.5`;
       double-double Maclaurin `airy_maclaurin_dd` otherwise, since
       `|Z| < 36^(2/3) < 10.9` on `|W_tp| < 24`).
     - **Olver Debye (`|W_tp| ≥ 24`):** Evaluates scaled Debye series (`debye_sums`)
       with branch-consistent `w_tp` phases for `Im(wq) ≥ Re(wq)` (including
       Stokes activation across `Im(w_tp) < 0`) and direct double-double `α η`
       with exact zero imaginary phase on the positive real axis.
4. **High-argument moderate-order Hankel (`ρ > 120, n ≤ 27`):** Conjugated
   first-quadrant scaled Hankel asymptotic series (`≤ 55` terms, exact split
   order factors) plus Stokes continuation for `Re(wq) < 40`.
5. **Intermediate region (`2.5 < ρ ≤ 120, n ≤ 27`):** `K` seeded via scaled
   integral quadrature (`k_integral_scaled` for `ρ ≤ 35`) or Hankel (`ρ > 35`)
   and advanced upward with binary-exponent rescaling; `I` computed via
   projective backward Miller recurrence normalized against the scaled
   Wronskian when `want_i` is set.
6. **Small-argument disk (`0 < r ≤ 2.5, n ≤ 27`):** Extended scaled Frobenius
   `i_series` (`48` terms, `dd_log` on normalized coordinates) with subnormal
   half-ulp axis tie preservation at `(ν = 0, j = 1, rw < 2^-1022)`, paired
   with cancellation-free `exp(-μ d)` derivative `k_seeds` (`r < 2^-500`
   mantissa separation) and scaled upward `K` recurrence.
7. **Componentwise range finalization (`finalize_scaled`):** Combines normalized
   `I`/`K` contributions in extended double-double `ln(2)` exponent scale before
   reconstructing Cartesian `complex128` via `math.ldexp`, returning `RANGE_ERROR`
   when components overflow `complex128` and `NUMERICAL_FAILURE` on complete
   nonzero underflow.

## Qualification summary

All gates were run after the final code edit against independent exact-dyadic
`python-flint 0.8.0` / `FLINT 3.3.1` value and derivative enclosures on CPU
Numba (`@njit(fastmath=False)`) and real GPU execution (RTX 4070 SUPER,
`numba-cuda-mlir 0.6.1`, with `NUMBA_BESSEL_REQUIRE_GPU=1` and NVIDIA driver
libraries on `LD_LIBRARY_PATH`):

- **Default release suite (`NUMBA_BESSEL_SWEEP=1 pytest -s tests`):** **51 passed**
  (0 failed, 0 skipped, wall time `180.72s`), covering the fixed/root/lip/cut
  corpora, `72 + 2048` stratified bounded-shell holdout rows per family on both
  backends, the full-range scalar/sequence fixtures (`first=-1`, `2^63-1`, cut
  lips, adjacent double range boundaries, mixed huge/subnormal coordinates,
  sequences through overflow), and FLINT oracle self-tests.
- **Strict full-range qualification gate (`pytest -s tests/full_range_gate.py`):**
  **46 passed** (0 failed, 0 skipped, wall time `180.11s`) across CPU and
  CUDA-MLIR on:
  - Native `int64` and `uint64` shifts up to `2^64 - 1` (`r = 2^200`).
  - Turning-angle stress cases including seeded wedge `n = 1024`.
  - All region seams (`r = 2.5`/`2.51`, `ρ = 119.9`/`120.1`, `n = 27`/`28`,
    `r ≈ 2 α`, `|W_tp| ≈ 24`), turning points `α`, `α ± α^(1/3)`, off-axis
    angles and cut lips at `n = 28, 30, 100, 1000, 5000`, and decidable huge
    `(n, z)` pairs (`J_1000(1e6)`, `J_{10^5}(1e7)`, `J_{10^9}(2^100)`,
    `J/Y_{2^53+1}(2^100)`). A standalone CPU pre-check over the 416 seam/turning
    cases measured 411/411 decidable passes with worst FLINT budget ratio `0.011`.
  - Range boundaries (`K_0(2^-1074)`, `K_0.9(2^-1074)`, `I_0.5(2^-1074)`,
    `K_2(1e-153)`, `K_2(1e-155)`, `Y_5000(1e-300)`, `J_1(2^-1074)`) plus
    explicit CPU and CUDA status contracts (`RANGE_ERROR = 3` at `K_{2^64-1}(100)`,
    `I_{2^64-1}(1e300)`; `NUMERICAL_FAILURE = 2` at `I_{2^64-1}(100)`).
  - Stratified 6-regime random sample across Regions 2, 3, 4, 5A, 5B-i, and
    5B-ii (seed `20261127`, `480` cases across all 4 families, quadrants, and cut
    lips; CPU pre-check measured `340` finite passes, `140` exact range exits,
    `0` undecided, worst FLINT budget ratio `0.037`), passing on both CPU and
    CUDA-MLIR.
  - Long 5000-column sequence (`besselj_all(0.3, 5000+0j, 5000)` on CPU and
    `bessel_cuda(..., first=0)` on CUDA-MLIR): all 5000 columns finite, max
    `|CPU - CUDA| < 1e-14`, FLINT-verified across regions `0…4999`.
  - Turning-point Wronskian checks (`|J_α Y_{α+1} - J_{α+1} Y_α + 2/(π z)|` and
    `|I_α K_{α+1} + I_{α+1} K_α - 1/z|` within `≤ 1e-13` relative; CPU observed
    `≤ 5.81e-15`) at `n = 10^5` and `J/Y` at `n = 2^53 + 1, z = 2^54` where
    Arb `MAX_PREC = 8192` is undecided, verified on both CPU and CUDA-MLIR.

This qualification provides empirical verification on the tested corpora and
direct Wronskian checks against exact-dyadic FLINT reference enclosures; it is
not a formal outward arithmetic certificate over every pair of binary64 inputs.
