from importlib import import_module
from typing import Any, cast

import numpy as np

from ._kernels import _build

# The backend exports CUDA intrinsics dynamically, without type stubs.
cuda = cast("Any", import_module("numba_cuda_mlir.cuda"))
_, _fill = _build(cuda.jit(device=True, fastmath=False))


@cuda.jit(fastmath=False)
def _bessel_cuda(kind, nu, z, out, status, f_hi, f_lo) -> None:
    row = cuda.grid(1)
    if row < z.shape[0]:
        status[row] = _fill(kind, nu[row], z[row], f_hi, f_lo, out, row)


class _BatchKernel:
    def __getitem__(self, config):
        kernel = _bessel_cuda[config]

        def launch(kind, nu, z, out, status, first=0):
            # Split first into int64 halves so CUDA-MLIR compiles a single signature.
            if isinstance(first, (int, np.integer)) and not isinstance(first, bool):
                val = int(first)
                if 0 <= val < (1 << 64):
                    return kernel(
                        kind,
                        nu,
                        z,
                        out,
                        status,
                        np.int64(val >> 32),
                        np.int64(val & 0xFFFFFFFF),
                    )
            return kernel(kind, nu, z, out, status, np.int64(-1), np.int64(0))

        return launch


bessel_cuda = _BatchKernel()
