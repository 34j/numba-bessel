(usage)=

# Usage

```python
from numba_bessel import OK, besselj, besselj_all

value, status = besselj(0.3, 1.5 + 0.2j, 2)  # J_(0.3 + 2)
values, status = besselj_all(0.3, 1.5 + 0.2j, 3)  # shifts 0, 1, 2
assert status == OK
```

All four families follow the same signature: `besselj`, `bessely`, `besseli`, and `besselk` take `(nu, z, n=0)` and return `(complex128 value, status)`. The `_all` variants take `(nu, z, n_end)` and return `(one-dimensional complex128 array, status)` for shifts `0…n_end-1`. They can be called from CPU `numba.njit`.

- `OK = 0`: success.
- `OUT_OF_DOMAIN = 1`: invalid input, family, shift or sequence length.
- `NUMERICAL_FAILURE = 2`: unexpected nonfinite computed value.

On failure the scalar value is complex NaN; sequence output of valid length is filled with complex NaNs. Invalid CPU sequence lengths return an empty array. Always inspect status. Inputs are real binary64 `nu`, complex binary64 `z`, and integer shift or length. The domain is `0 <= nu < 1`, `0 <= n <= 8` (`1 <= n_end <= 9`), and `1/4 <= max(abs(z.real), abs(z.imag)) <= 5/2`, with finite coordinates. On the negative real axis use `complex(x, -0.0)` for the lower lip and `complex(x, +0.0)` for the upper lip. The design uses strict binary64, not runtime interval arithmetic or correctly rounded output.

## CUDA

Install `numba-bessel[cuda]` for the CUDA 13 MLIR backend (Linux or Windows, with a compatible NVIDIA driver). Launch the device kernel explicitly:

<!-- skip: next -->
```python
from numba_cuda_mlir import cuda
from numba_bessel import J, bessel_cuda

# nu_dev: float64[B], z_dev: complex128[B], already on device
B = len(z_dev)
values_dev = cuda.device_array((B, 3), dtype="complex128")
status_dev = cuda.device_array(B, dtype="int32")
if B:
    bessel_cuda[(B + 127) // 128, 128](J, nu_dev, z_dev, values_dev, status_dev)
```

Use family constants `J`, `Y`, `I`, `K`. The columns of `values_dev` give consecutive shifts beginning at zero, and each row has its own status. Provide matching batch dimensions and the documented dtypes. Invalid column counts report `OUT_OF_DOMAIN`; there is no CPU fallback. Import or launch errors from an unavailable CUDA toolchain are not numerical statuses.
