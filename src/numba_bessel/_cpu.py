import numpy as np
from numba import njit

from ._kernels import OUT_OF_DOMAIN, I, J, K, Y, _build

_fill = _build(njit(fastmath=False))


def _family(kind):
    @njit(fastmath=False)
    def scalar(nu, z, n=0):
        """Return a complex Bessel value and status at the given shift."""
        out = np.empty((1, 1), np.complex128)
        first = int(n) if 0 <= n <= 8 else -1
        if first != n:
            first = -1
        status = _fill(kind, nu, z, first, out, 0)
        return out[0, 0], status

    @njit(fastmath=False)
    def sequence(nu, z, n_end):
        """Return a sequence of complex Bessel values and a status."""
        if not (1 <= n_end <= 9) or int(n_end) != n_end:
            return np.empty(0, np.complex128), OUT_OF_DOMAIN
        out = np.empty((1, int(n_end)), np.complex128)
        status = _fill(kind, nu, z, 0, out, 0)
        return out[0], status

    return scalar, sequence


besselj, besselj_all = _family(J)
bessely, bessely_all = _family(Y)
besseli, besseli_all = _family(I)
besselk, besselk_all = _family(K)
