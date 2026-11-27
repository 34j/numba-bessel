import numpy as np
from numba import njit, types
from numba.extending import overload

from ._kernels import (
    OUT_OF_DOMAIN,
    I,
    J,
    K,
    Y,
    _build,
    _native_offset,
    _register_offset,
    _split_offset,
)

_register_offset(overload, types)

_eval, _fill = _build(njit(fastmath=False))
_MAX_LENGTH = np.iinfo(np.intp).max // np.dtype(np.complex128).itemsize


def _family(kind):
    @njit(fastmath=False)
    def scalar(nu, z, n=0):
        """Return a complex Bessel value and status at the given shift."""
        n_hi, n_lo = _split_offset(n)
        return _eval(kind, nu, z, n_hi, n_lo)

    @njit(fastmath=False)
    def sequence(nu, z, n_end):
        """Return a sequence of complex Bessel values and a status.

        Raises:
            MemoryError: The sequence cannot be allocated.

        """
        length = _native_offset(n_end)
        if length < 0:
            return np.empty(0, np.complex128), OUT_OF_DOMAIN
        if length > _MAX_LENGTH:
            raise MemoryError("Bessel sequence exceeds native allocation size")
        out = np.empty((1, int(length)), np.complex128)
        status = _fill(kind, nu, z, np.int64(0), np.int64(0), out, 0)
        return out[0], status

    return scalar, sequence


besselj, besselj_all = _family(J)
bessely, bessely_all = _family(Y)
besseli, besseli_all = _family(I)
besselk, besselk_all = _family(K)
