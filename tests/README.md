# Independent Bessel release gate

From the project root:

```sh
uv run pytest -s tests
NUMBA_BESSEL_REQUIRE_GPU=1 NUMBA_BESSEL_SWEEP=1 \
  uv run --extra cuda pytest -s tests
```

The FLINT dependency is test-only and required even on CPU-only CI. Use a supported
CUDA 13 driver/toolchain and a real device for qualification; a skipped GPU suite
is not evidence of GPU accuracy. `NUMBA_BESSEL_REQUIRE_GPU=1` makes an unavailable
GPU lane fail. On NixOS the NVIDIA driver and CUDA runtime library directories
may need to be on `LD_LIBRARY_PATH`. Once CUDA reports a usable device,
compilation, transfer, and launch errors fail the run.
`NUMBA_BESSEL_SWEEP=1` adds 2048 deterministic stratified rows
from a separate seed per family on both backends.

Both CPU (`numba.njit`, NumPy, and CPU Array-API arrays) and CUDA GPU arrays
(PyTorch CUDA, CuPy, or any CUDA Array-API array) execute through the exact
same `{j,y,i,k}v(nu, z)`, `hankel{1,2}(nu, z)`, `{j,y,i,k,h1,h2}vp(nu, z)`, and
`*_all` entrypoints over real orders $|\nu| < 2^{53}$ and all finite binary64 $z$.

The tests use exact dyadic order and argument inputs and outward FLINT bounds
for the error and the derivative-aware budget in `docs/algorithm.md` §4. An
undecided comparison fails the gate. With `-s` the gate prints the oracle versions,
case counts, and synchronized GPU verification. This is empirical coverage, not a
uniform error proof.

## Opt-in extended full-range qualification gate

```sh
uv run pytest tests/full_range_gate.py
```

This file is not collected by the default CI sweep. It tests FLINT-certified
outputs, sequence recurrence parity, negative orders, region seams, turning points,
extreme range and underflow boundaries, a 6-regime stratified sweep, 5000-column
sequences across all six families, and high-order turning-point Wronskians across
both CPU Numba and CUDA-MLIR. Use `NUMBA_BESSEL_REQUIRE_GPU=1` with the driver
libraries available to require a real CUDA device run.
