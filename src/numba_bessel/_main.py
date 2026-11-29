import math
from importlib import import_module
from typing import Any, cast

import numpy as np
from array_api_compat import array_namespace
from numba import njit, prange, types
from numba.extending import overload

from ._constants import (
    _CUDA_THREADS,
    _MAX_LENGTH,
    _NAN,
    _TILE,
    OUT_OF_DOMAIN,
    I,
    J,
    K,
    Y,
)
from ._kernels import _build, _native_offset, _register_offset

_register_offset(overload, types)

_eval_cpu, _fill_cpu = _build(njit(fastmath=False))


@njit(fastmath=False, parallel=True)
def _batch_cpu(kind, nu, z, out, status) -> None:
    tile = _TILE if out.shape[1] > 3 else 1
    for row in prange(out.shape[0]):
        buf_i = np.empty(tile, np.complex128)
        buf_sh = np.empty(tile, np.float64)
        buf_sl = np.empty(tile, np.float64)
        nu_i = nu[0] if nu.shape[0] == 1 else nu[row]
        z_i = z[0] if z.shape[0] == 1 else z[row]
        status[row] = _fill_cpu(kind, nu_i, z_i, out, row, buf_i, buf_sh, buf_sl)


_CUDA_CACHE: list[tuple[Any, Any]] = []


def _get_cuda() -> tuple[Any, Any]:
    if _CUDA_CACHE:
        return _CUDA_CACHE[0]

    cuda = cast("Any", import_module("numba_cuda_mlir.cuda"))
    _, fill_cuda = _build(cuda.jit(device=True, fastmath=False))

    @cuda.jit(fastmath=False)
    def _bessel_cuda(kind, nu, z, out, status) -> None:
        row = cuda.grid(1)
        if row < out.shape[0]:
            buf_i = cuda.local.array(_TILE, np.complex128)
            buf_sh = cuda.local.array(_TILE, np.float64)
            buf_sl = cuda.local.array(_TILE, np.float64)
            nu_i = nu[0] if nu.shape[0] == 1 else nu[row]
            z_i = z[0] if z.shape[0] == 1 else z[row]
            status[row] = fill_cuda(kind, nu_i, z_i, out, row, buf_i, buf_sh, buf_sl)

    _CUDA_CACHE.append((cuda, _bessel_cuda))
    return _CUDA_CACHE[0]


def _is_scalar(x: Any) -> bool:
    return isinstance(x, (bool, int, float, complex, np.generic))


def _scalar_nu(nu: Any) -> float:
    if isinstance(nu, (bool, np.bool_, complex, np.complexfloating)):
        return math.nan
    try:
        return float(nu)
    except OverflowError:
        return math.nan


def _scalar_z(z: Any) -> complex:
    if isinstance(z, (bool, np.bool_)):
        return _NAN
    if isinstance(z, (complex, np.complexfloating)):
        return complex(z)
    try:
        return complex(float(z), 0.0)
    except OverflowError:
        return _NAN


def _validate_length(n_end: Any) -> int:
    if isinstance(n_end, (bool, np.bool_)) or not isinstance(n_end, (int, np.integer)):
        return -1
    val = int(n_end)
    if val < 0:
        return -1
    if val > _MAX_LENGTH:
        raise MemoryError("Bessel sequence exceeds native allocation size")
    return val


def _is_cuda_backend(array_args: list[Any]) -> tuple[Any, bool]:
    devices = [getattr(a, "device", None) for a in array_args]
    cuda_flags = [
        hasattr(a, "__cuda_array_interface__")
        or (d is not None and ("cuda" in str(d).lower() or "gpu" in str(d).lower()))
        for d, a in zip(devices, array_args, strict=True)
    ]
    if any(cuda_flags) and not all(cuda_flags):
        raise ValueError("Cannot mix CPU and CUDA arrays")
    non_none = [d for d in devices if d is not None]
    if len({str(d) for d in non_none}) > 1:
        raise ValueError("Arrays must reside on the same device")
    return (non_none[0] if non_none else None), any(cuda_flags)


def _contiguous_cuda_1d(xp: Any, arr: Any, itemsize: int) -> Any:
    iface = getattr(arr, "__cuda_array_interface__", None)
    if iface is not None:
        strides = iface.get("strides")
        if strides is not None and strides not in {(itemsize,), ()}:
            return xp.asarray(arr, copy=True)
    return arr


def _to_float64_xp(xp: Any, arr: Any, device: Any) -> Any:
    flat = xp.reshape(arr, (-1,))
    if xp.isdtype(flat.dtype, ("bool", "complex floating")):
        return xp.full(flat.shape, math.nan, dtype=xp.float64, device=device)
    if flat.dtype != xp.float64:
        return xp.astype(flat, xp.float64)
    return flat


def _to_complex128_xp(xp: Any, arr: Any, device: Any) -> Any:
    flat = xp.reshape(arr, (-1,))
    if xp.isdtype(flat.dtype, "bool"):
        return xp.full(flat.shape, _NAN, dtype=xp.complex128, device=device)
    if flat.dtype != xp.complex128:
        return xp.astype(flat, xp.complex128)
    return flat


def _eval_array_api(
    kind: int,
    nu: Any,
    z: Any,
    width: int,
    *,
    squeeze_width: bool,
    return_status: bool,
) -> Any:
    raw_args = (nu, z)
    array_args = [a for a in raw_args if not _is_scalar(a)]
    xp = array_namespace(*array_args)
    device, is_cuda = _is_cuda_backend(array_args)

    bcast = list(xp.broadcast_arrays(*array_args))
    shape = bcast[0].shape
    b_iter = iter(bcast)

    if width < 0:
        out_empty = xp.empty((*shape, 0), dtype=xp.complex128, device=device)
        if not return_status:
            return out_empty
        return out_empty, xp.full(shape, OUT_OF_DOMAIN, dtype=xp.int32, device=device)

    batch_size = int(math.prod(shape))
    out_shape = shape if squeeze_width else (*shape, width)
    if batch_size == 0:
        out_empty = xp.empty(out_shape, dtype=xp.complex128, device=device)
        if not return_status:
            return out_empty
        return out_empty, xp.empty(shape, dtype=xp.int32, device=device)

    nu_b = None if _is_scalar(nu) else next(b_iter)
    z_b = None if _is_scalar(z) else next(b_iter)
    nu_1d = (
        xp.asarray([_scalar_nu(nu)], dtype=xp.float64, device=device)
        if nu_b is None
        else _to_float64_xp(xp, nu_b, device)
    )
    z_1d = (
        xp.asarray([_scalar_z(z)], dtype=xp.complex128, device=device)
        if z_b is None
        else _to_complex128_xp(xp, z_b, device)
    )

    if is_cuda:
        cuda, bessel_cuda = _get_cuda()
        out_xp = xp.empty((batch_size, width), dtype=xp.complex128, device=device)
        st_xp = xp.empty((batch_size,), dtype=xp.int32, device=device)
        d_nu = cuda.as_cuda_array(_contiguous_cuda_1d(xp, nu_1d, 8))
        d_z = cuda.as_cuda_array(_contiguous_cuda_1d(xp, z_1d, 16))
        blocks = (batch_size + _CUDA_THREADS - 1) // _CUDA_THREADS
        bessel_cuda[blocks, _CUDA_THREADS](
            np.int64(kind), d_nu, d_z, cuda.as_cuda_array(out_xp), cuda.as_cuda_array(st_xp)
        )
        cuda.synchronize()
    else:
        out_np = np.empty((batch_size, width), dtype=np.complex128)
        st_np = np.empty((batch_size,), dtype=np.int32)
        _batch_cpu(
            kind,
            np.asarray(nu_1d, dtype=np.float64),
            np.asarray(z_1d, dtype=np.complex128),
            out_np,
            st_np,
        )
        out_xp = xp.asarray(out_np, device=device)
        st_xp = xp.asarray(st_np, device=device)

    out = xp.reshape(out_xp, out_shape)
    if not return_status:
        return out
    return out, xp.reshape(st_xp, shape)


def _evaluate(
    kind: int,
    nu: Any,
    z: Any,
    width: int,
    *,
    squeeze_width: bool,
    return_status: bool,
) -> Any:
    if _is_scalar(nu) and _is_scalar(z):
        if squeeze_width:
            val, st = _eval_cpu(kind, _scalar_nu(nu), _scalar_z(z))
            value = complex(val)
            return (value, int(st)) if return_status else value
        if width < 0:
            out_empty = np.empty(0, dtype=np.complex128)
            return (out_empty, OUT_OF_DOMAIN) if return_status else out_empty
        out = np.empty((1, width), dtype=np.complex128)
        tile = _TILE if width > 3 else 1
        st = _fill_cpu(
            kind,
            _scalar_nu(nu),
            _scalar_z(z),
            out,
            0,
            np.empty(tile, np.complex128),
            np.empty(tile, np.float64),
            np.empty(tile, np.float64),
        )
        seq = out[0]
        return (seq, int(st)) if return_status else seq

    return _eval_array_api(
        kind,
        nu,
        z,
        width,
        squeeze_width=squeeze_width,
        return_status=return_status,
    )


def _njit_nu(nu):
    return nu


def _njit_z(z):
    return z


@overload(_njit_nu)
def _ov_njit_nu(nu):
    if isinstance(nu, (types.Boolean, types.Complex)):

        def impl(nu):  # noqa: ARG001 (unused in error return)
            return math.nan

        return impl
    if isinstance(nu, (types.Float, types.Integer)):

        def impl(nu):
            return float(nu)

        return impl
    return None


@overload(_njit_z)
def _ov_njit_z(z):
    if isinstance(z, types.Boolean):

        def impl(z):  # noqa: ARG001 (unused in error return)
            return _NAN

        return impl
    if isinstance(z, types.Complex):
        return lambda z: z
    if isinstance(z, (types.Float, types.Integer)):
        return lambda z: complex(float(z), 0.0)
    return None


def _literal_bool(arg: Any) -> bool | None:
    if isinstance(arg, types.Omitted) or arg is False:
        return False
    if arg is True:
        return True
    if isinstance(arg, types.BooleanLiteral):
        return bool(arg.literal_value)
    return None


def _register_family_overloads(kind: int, scalar_fn: Any, sequence_fn: Any) -> None:
    @overload(scalar_fn, prefer_literal=True)
    def ov_scalar(nu, z, return_status=False):  # noqa: FBT002
        want_status = _literal_bool(return_status)
        if want_status is None:
            return None
        scalar_types = (types.Boolean, types.Float, types.Integer, types.Complex)
        if not isinstance(nu, scalar_types) or not isinstance(z, scalar_types):
            return None

        if want_status:

            def impl_status(nu, z, return_status=False):  # noqa: ARG001, FBT002
                return _eval_cpu(kind, _njit_nu(nu), _njit_z(z))

            return impl_status

        def impl_value(nu, z, return_status=False):  # noqa: ARG001, FBT002
            value, _ = _eval_cpu(kind, _njit_nu(nu), _njit_z(z))
            return value

        return impl_value

    @overload(sequence_fn, prefer_literal=True)
    def ov_sequence(nu, z, n_end, return_status=False):  # noqa: ARG001, FBT002
        want_status = _literal_bool(return_status)
        if want_status is None:
            return None
        scalar_types = (types.Boolean, types.Float, types.Integer, types.Complex)
        if not isinstance(nu, scalar_types) or not isinstance(z, scalar_types):
            return None

        if want_status:

            def impl_status(nu, z, n_end, return_status=False):  # noqa: ARG001, FBT002
                length = _native_offset(n_end)
                if length < 0:
                    return np.empty(0, np.complex128), OUT_OF_DOMAIN
                if length > _MAX_LENGTH:
                    raise MemoryError("Bessel sequence exceeds native allocation size")
                out = np.empty((1, int(length)), np.complex128)
                tile = _TILE if length > 3 else 1
                buf_i = np.empty(tile, np.complex128)
                buf_sh = np.empty(tile, np.float64)
                buf_sl = np.empty(tile, np.float64)
                status = _fill_cpu(kind, _njit_nu(nu), _njit_z(z), out, 0, buf_i, buf_sh, buf_sl)
                return out[0], status

            return impl_status

        def impl_value(nu, z, n_end, return_status=False):  # noqa: ARG001, FBT002
            length = _native_offset(n_end)
            if length < 0:
                return np.empty(0, np.complex128)
            if length > _MAX_LENGTH:
                raise MemoryError("Bessel sequence exceeds native allocation size")
            out = np.empty((1, int(length)), np.complex128)
            tile = _TILE if length > 3 else 1
            buf_i = np.empty(tile, np.complex128)
            buf_sh = np.empty(tile, np.float64)
            buf_sl = np.empty(tile, np.float64)
            _fill_cpu(kind, _njit_nu(nu), _njit_z(z), out, 0, buf_i, buf_sh, buf_sl)
            return out[0]

        return impl_value


def _make_family(kind: int, symbol: str) -> tuple[Any, Any]:
    def scalar(nu: Any, z: Any, *, return_status: bool = False) -> Any:
        return _evaluate(
            kind,
            nu,
            z,
            1,
            squeeze_width=True,
            return_status=return_status,
        )

    def sequence(nu: Any, z: Any, n_end: Any, *, return_status: bool = False) -> Any:
        length = _validate_length(n_end)
        return _evaluate(
            kind,
            nu,
            z,
            length,
            squeeze_width=False,
            return_status=return_status,
        )

    scalar.__name__ = f"bessel{symbol.lower()}"
    scalar.__qualname__ = scalar.__name__
    scalar.__doc__ = f"Evaluate complex Bessel function {symbol}_nu(z) on CPU or CUDA."

    sequence.__name__ = f"bessel{symbol.lower()}_all"
    sequence.__qualname__ = sequence.__name__
    sequence.__doc__ = (
        f"Evaluate complex Bessel sequence {symbol}_(nu + k)(z) for k < n_end on CPU or CUDA.\n\n"
        "Raises:\n    MemoryError: The sequence exceeds host allocation limits.\n"
    )

    _register_family_overloads(kind, scalar, sequence)
    return scalar, sequence


besselj, besselj_all = _make_family(J, "J")
bessely, bessely_all = _make_family(Y, "Y")
besseli, besseli_all = _make_family(I, "I")
besselk, besselk_all = _make_family(K, "K")
