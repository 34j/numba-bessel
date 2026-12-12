import math
from importlib import import_module
from typing import Any, cast

import numpy as np
from numba_cuda_mlir.extending import (
    overload as cuda_overload,
)
from numba_cuda_mlir.extending import (
    refresh_registries,
    typing_registry,
)
from numba_cuda_mlir.numba_cuda import types as cuda_types

from ._constants import _NAN, _TILE, OK, OUT_OF_DOMAIN
from ._kernels import _build

cuda = cast("Any", import_module("numba_cuda_mlir.cuda"))

(
    _eval_cuda,
    _fill_cuda,
    _combine_deriv1_cuda_dev,
    _combine_deriv1_pair_cuda_dev,
    _eval_deriv1_cuda,
) = _build(cuda.jit(device=True, fastmath=False), cuda_libdevice=cuda.libdevice)


@cuda.jit(fastmath=False, cache=True)
def bessel_cuda(kind, nu, z, out, status) -> None:
    row = cuda.grid(1)
    if row < out.shape[0]:
        buf_i = cuda.local.array(_TILE, np.complex128)
        buf_sh = cuda.local.array(_TILE, np.float64)
        buf_sl = cuda.local.array(_TILE, np.float64)
        nu_i = nu[0] if nu.shape[0] == 1 else nu[row]
        z_i = z[0] if z.shape[0] == 1 else z[row]
        status[row] = _fill_cuda(kind, nu_i, z_i, out[row], buf_i, buf_sh, buf_sl)


@cuda.jit(fastmath=False, cache=True)
def shift_nu_cuda(src, dst, delta) -> None:
    row = cuda.grid(1)
    if row < dst.size:
        dst[row] = src[row] + delta


@cuda.jit(fastmath=False, cache=True)
def combine_deriv1_pair_cuda(kind, z, tmp_m, st_m, tmp_p, st_p, out, status) -> None:
    row = cuda.grid(1)
    if row < out.shape[0]:
        z_i = z[0] if z.shape[0] == 1 else z[row]
        val, st = _combine_deriv1_pair_cuda_dev(
            kind, tmp_m[row, 0], st_m[row], tmp_p[row, 0], st_p[row], z_i.real, z_i.imag
        )
        out[row, 0] = val
        status[row] = st


@cuda.jit(fastmath=False, cache=True)
def combine_deriv1_cuda(kind, z, tmp, out, status) -> None:
    row = cuda.grid(1)
    if row < out.shape[0]:
        if status[row] != OK:
            for col in range(out.shape[1]):
                out[row, col] = _NAN
            return
        z_i = z[0] if z.shape[0] == 1 else z[row]
        zx, zy = z_i.real, z_i.imag
        for col in range(out.shape[1]):
            val, st = _combine_deriv1_cuda_dev(kind, tmp[row, col], tmp[row, col + 2], zx, zy)
            if st != OK:
                status[row] = st
                for bad in range(out.shape[1]):
                    out[row, bad] = _NAN
                return
            out[row, col] = val


def _cuda_literal_bool(arg: Any) -> bool | None:
    if isinstance(arg, cuda_types.Omitted) or arg is False:
        return False
    if arg is True:
        return True
    if isinstance(arg, cuda_types.BooleanLiteral):
        return bool(arg.literal_value)
    return None


def _cuda_scalar_flags(nu_ty: Any, z_ty: Any) -> tuple[bool, bool, bool] | None:
    nu_valid = isinstance(
        nu_ty, (cuda_types.Boolean, cuda_types.Complex, cuda_types.Float, cuda_types.Integer)
    )
    z_valid = isinstance(
        z_ty, (cuda_types.Boolean, cuda_types.Complex, cuda_types.Float, cuda_types.Integer)
    )
    if not (nu_valid and z_valid):
        return None
    return (
        isinstance(nu_ty, (cuda_types.Boolean, cuda_types.Complex)),
        isinstance(z_ty, cuda_types.Boolean),
        isinstance(z_ty, cuda_types.Complex),
    )


_REGISTERED = False


def register_cuda() -> None:
    """Register numba-cuda-mlir device overloads for all Bessel functions."""
    global _REGISTERED  # noqa: PLW0603
    if _REGISTERED:
        return
    _REGISTERED = True

    from ._main import _DERIV_FAMILIES, _FAMILIES

    for kind, scalar_fn, sequence_fn in _FAMILIES:
        _register_cuda_family(kind, scalar_fn, sequence_fn)
    for kind, deriv_fn, _ in _DERIV_FAMILIES:
        _register_cuda_deriv(kind, deriv_fn)
    refresh_registries()


def _register_cuda_family(kind: int, scalar_fn: Any, sequence_fn: Any) -> None:
    @cuda_overload(scalar_fn, typing_registry=typing_registry, prefer_literal=True)
    def ov_scalar(nu, z, return_status=False):
        want_status = _cuda_literal_bool(return_status)
        if want_status is None:
            return None
        flags = _cuda_scalar_flags(nu, z)
        if flags is None:
            return None
        nu_bad, z_bad, z_cpx = flags

        if want_status:

            def impl_status(nu, z, return_status=False):  # noqa: ARG001
                nu64 = math.nan if nu_bad else np.float64(nu)
                z128 = (
                    _NAN if z_bad else (np.complex128(z) if z_cpx else complex(np.float64(z), 0.0))
                )
                return _eval_cuda(kind, nu64, z128)

            return impl_status

        def impl_value(nu, z, return_status=False):  # noqa: ARG001
            nu64 = math.nan if nu_bad else np.float64(nu)
            z128 = _NAN if z_bad else (np.complex128(z) if z_cpx else complex(np.float64(z), 0.0))
            value, _ = _eval_cuda(kind, nu64, z128)
            return value

        return impl_value

    @cuda_overload(sequence_fn, typing_registry=typing_registry)
    def ov_sequence(nu, z, out):
        if not (
            isinstance(out, cuda_types.Array)
            and out.ndim == 1
            and isinstance(out.dtype, cuda_types.Complex)
        ):
            return None
        flags = _cuda_scalar_flags(nu, z)
        if flags is None:
            return None
        nu_bad, z_bad, z_cpx = flags

        def impl_into(nu, z, out):
            nu64 = math.nan if nu_bad else np.float64(nu)
            z128 = _NAN if z_bad else (np.complex128(z) if z_cpx else complex(np.float64(z), 0.0))
            buf_i = cuda.local.array(_TILE, np.complex128)
            buf_sh = cuda.local.array(_TILE, np.float64)
            buf_sl = cuda.local.array(_TILE, np.float64)
            return _fill_cuda(kind, nu64, z128, out, buf_i, buf_sh, buf_sl)

        return impl_into


def _register_cuda_deriv(kind: int, scalar_fn: Any) -> None:
    @cuda_overload(scalar_fn, typing_registry=typing_registry, prefer_literal=True)
    def ov_deriv(nu, z, n=1, return_status=False):
        want_status = _cuda_literal_bool(return_status)
        if want_status is None:
            return None
        flags = _cuda_scalar_flags(nu, z)
        if flags is None:
            return None
        if isinstance(n, (bool, cuda_types.Boolean)) or not isinstance(
            n, (int, cuda_types.Omitted, cuda_types.Integer)
        ):
            return None
        nu_bad, z_bad, z_cpx = flags
        n_lit: int | None = None
        if isinstance(n, cuda_types.Omitted):
            n_lit = 1
        elif isinstance(n, cuda_types.IntegerLiteral):
            n_lit = int(n.literal_value)
        elif isinstance(n, int):
            n_lit = n

        if n_lit is not None and n_lit not in {0, 1}:
            if want_status:

                def impl_bad_st(nu, z, n=1, return_status=False):  # noqa: ARG001
                    return _NAN, OUT_OF_DOMAIN

                return impl_bad_st

            def impl_bad_val(nu, z, n=1, return_status=False):  # noqa: ARG001
                return _NAN

            return impl_bad_val

        if want_status:
            if n_lit == 0:

                def impl_st0(nu, z, n=1, return_status=False):  # noqa: ARG001
                    nu64 = math.nan if nu_bad else np.float64(nu)
                    z128 = (
                        _NAN
                        if z_bad
                        else (np.complex128(z) if z_cpx else complex(np.float64(z), 0.0))
                    )
                    return _eval_cuda(kind, nu64, z128)

                return impl_st0
            if n_lit == 1:

                def impl_st1(nu, z, n=1, return_status=False):  # noqa: ARG001
                    nu64 = math.nan if nu_bad else np.float64(nu)
                    z128 = (
                        _NAN
                        if z_bad
                        else (np.complex128(z) if z_cpx else complex(np.float64(z), 0.0))
                    )
                    return _eval_deriv1_cuda(kind, nu64, z128)

                return impl_st1

            def impl_status(nu, z, n=1, return_status=False):  # noqa: ARG001
                if n != 0 and n != 1:
                    return _NAN, OUT_OF_DOMAIN
                nu64 = math.nan if nu_bad else np.float64(nu)
                z128 = (
                    _NAN if z_bad else (np.complex128(z) if z_cpx else complex(np.float64(z), 0.0))
                )
                if n == 0:
                    return _eval_cuda(kind, nu64, z128)
                return _eval_deriv1_cuda(kind, nu64, z128)

            return impl_status

        if n_lit == 0:

            def impl_v0(nu, z, n=1, return_status=False):  # noqa: ARG001
                nu64 = math.nan if nu_bad else np.float64(nu)
                z128 = (
                    _NAN if z_bad else (np.complex128(z) if z_cpx else complex(np.float64(z), 0.0))
                )
                value, _ = _eval_cuda(kind, nu64, z128)
                return value

            return impl_v0
        if n_lit == 1:

            def impl_v1(nu, z, n=1, return_status=False):  # noqa: ARG001
                nu64 = math.nan if nu_bad else np.float64(nu)
                z128 = (
                    _NAN if z_bad else (np.complex128(z) if z_cpx else complex(np.float64(z), 0.0))
                )
                value, _ = _eval_deriv1_cuda(kind, nu64, z128)
                return value

            return impl_v1

        def impl_value(nu, z, n=1, return_status=False):  # noqa: ARG001
            if n != 0 and n != 1:
                return _NAN
            nu64 = math.nan if nu_bad else np.float64(nu)
            z128 = _NAN if z_bad else (np.complex128(z) if z_cpx else complex(np.float64(z), 0.0))
            if n == 0:
                value, _ = _eval_cuda(kind, nu64, z128)
                return value
            value, _ = _eval_deriv1_cuda(kind, nu64, z128)
            return value

        return impl_value


register_cuda()
