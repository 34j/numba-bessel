from importlib import import_module
from typing import Any, cast

from ._kernels import _build

# The backend exports CUDA intrinsics dynamically, without type stubs.
cuda = cast("Any", import_module("numba_cuda_mlir.cuda"))
_fill = _build(cuda.jit(device=True, fastmath=False))


@cuda.jit(fastmath=False)
def bessel_cuda(kind, nu, z, out, status) -> None:
    """Evaluate one Bessel sequence and status per CUDA batch row."""
    row = cuda.grid(1)
    if row < z.shape[0]:
        status[row] = _fill(kind, nu[row], z[row], 0, out, row)
