(usage)=

# Usage

```python
from numba_bessel import OK, besselj, besselj_all

value, status = besselj(0.3, 1.5 + 0.2j, 2)  # J_(0.3 + 2)
values, status = besselj_all(0.3, 1.5 + 0.2j, 3)  # shifts 0, 1, 2
assert status == OK
```

All four families expose both single-shift and sequence functions: `besselj`, `bessely`, `besseli`, and `besselk` take `(nu, z, n=0)` and return `(complex128 value, status)` directly without intermediate sequence allocation. The `_all` variants take `(nu, z, n_end)` and return `(one-dimensional complex128 array, status)` for consecutive shifts `0…n_end-1`. Both forms can be called from CPU `numba.njit`.

- `OK = 0`: success.
- `OUT_OF_DOMAIN = 1`: invalid input, family, shift, or sequence length.
- `NUMERICAL_FAILURE = 2`: complete nonzero underflow or unresolved numerical evaluation.
- `RANGE_ERROR = 3`: established componentwise Cartesian overflow.
- `SINGULAR = 4`: pole at the origin (`Y` or `K` at `z = 0` with nonzero length).

On any failure (`status != OK`), scalar calls return complex NaN (`nan+nanj`) and valid-length sequence outputs write complex NaNs in both real and imaginary components across the entire row. Invalid CPU sequence lengths return an empty array; lengths exceeding native allocation capacity raise `MemoryError`. Always inspect `status`.

Inputs are real binary64 `nu` with `0 <= nu < 1`, finite complex binary64 `z`, nonnegative native integer shift `n` (`int64` / `uint64`, up to `2^64 - 1`), and nonnegative sequence length `n_end` (including `n_end == 0`). At `z = 0`, `J` and `I` return `1+0j` at order `0` and `0j` at positive orders; `Y` and `K` return `SINGULAR` unless `n_end == 0`. On the negative real axis use `complex(x, -0.0)` for the lower lip and `complex(x, +0.0)` for the upper lip. The implementation uses strict binary64 arithmetic (with double-double exponent/phase scaling; see [full-range architecture and qualification](full-range.md)), not runtime interval arithmetic or correctly rounded output.

## CUDA

Install `numba-bessel[cuda]` for the CUDA 13 MLIR backend (Linux or Windows, with a compatible NVIDIA driver). Launch the device kernel explicitly with optional uniform starting shift `first=0` (`0 <= first <= 2^64 - 1`):

<!-- skip: next -->
```python
from numba_cuda_mlir import cuda
from numba_bessel import J, bessel_cuda

# nu_dev: float64[B], z_dev: complex128[B], already on device
B = len(z_dev)
values_dev = cuda.device_array((B, 3), dtype="complex128")
status_dev = cuda.device_array(B, dtype="int32")
if B:
    bessel_cuda[(B + 127) // 128, 128](J, nu_dev, z_dev, values_dev, status_dev, first=0)
```

Use family constants `J`, `Y`, `I`, `K`. The columns of `values_dev` compute consecutive shifts `first + col` (`col = 0…width-1`), and each row has its own status (`OK`, `OUT_OF_DOMAIN`, `NUMERICAL_FAILURE`, `RANGE_ERROR`, or `SINGULAR`). Provide matching batch dimensions and the documented dtypes. Invalid column counts or invalid `first` report `OUT_OF_DOMAIN`; there is no CPU fallback. Import or launch errors from an unavailable CUDA toolchain are not numerical statuses.
