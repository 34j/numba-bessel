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
    H1,
    H2,
    NUMERICAL_FAILURE,
    OK,
    OUT_OF_DOMAIN,
    RANGE_ERROR,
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
    _, fill_cuda = _build(cuda.jit(device=True, fastmath=False), cuda_libdevice=cuda.libdevice)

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


_CUDA_DERIV_CACHE: list[tuple[Any, Any, Any]] = []


def _get_cuda_deriv() -> tuple[Any, Any, Any]:
    if _CUDA_DERIV_CACHE:
        return _CUDA_DERIV_CACHE[0]

    cuda = cast("Any", import_module("numba_cuda_mlir.cuda"))

    @cuda.jit(device=True, fastmath=False)
    def _combine_deriv1_device(kind, a, b, zx, zy):
        ha = 0.5 * a
        hb = 0.5 * b
        if kind == I:
            val = ha + hb
        elif kind == K:
            val = -ha - hb
        else:
            val = ha - hb
        vr, vi = val.real, val.imag
        if kind < H1 and zx > 0.0 and zy == 0.0:  # noqa: RUF069 (exact real-axis sign preservation)
            vi = 0.0
        if not (math.isfinite(vr) and math.isfinite(vi)):
            return _NAN, False
        return complex(vr, vi), True

    @cuda.jit(fastmath=False)
    def _shift_nu_cuda(src, dst, delta) -> None:
        row = cuda.grid(1)
        if row < dst.size:
            dst[row] = src[row] + delta

    @cuda.jit(fastmath=False)
    def _combine_deriv1_pair_cuda(kind, z, tmp_m, st_m, tmp_p, st_p, out, status) -> None:
        row = cuda.grid(1)
        if row < out.shape[0]:
            z_i = z[0] if z.shape[0] == 1 else z[row]
            zx, zy = z_i.real, z_i.imag
            small_z = max(abs(zx), abs(zy)) <= 2.5
            vm = tmp_m[row, 0]
            stm = st_m[row]
            vp = tmp_p[row, 0]
            stp = st_p[row]
            if (
                stm == OK
                and stp == NUMERICAL_FAILURE
                and small_z
                and max(abs(vm.real), abs(vm.imag)) >= 2.0**-900
            ):
                vp = 0.0j
                stp = OK
            elif (
                stp == OK
                and stm == NUMERICAL_FAILURE
                and small_z
                and max(abs(vp.real), abs(vp.imag)) >= 2.0**-900
            ):
                vm = 0.0j
                stm = OK
            if stm != OK:
                out[row, 0] = _NAN
                status[row] = stm
            elif stp != OK:
                out[row, 0] = _NAN
                status[row] = stp
            else:
                val, ok_val = _combine_deriv1_device(kind, vm, vp, zx, zy)
                out[row, 0] = val
                status[row] = OK if ok_val else RANGE_ERROR

    @cuda.jit(fastmath=False)
    def _combine_deriv1_cuda(kind, z, tmp, out, status) -> None:
        row = cuda.grid(1)
        if row < out.shape[0]:
            if status[row] != OK:
                for col in range(out.shape[1]):
                    out[row, col] = _NAN
                return
            z_i = z[0] if z.shape[0] == 1 else z[row]
            zx, zy = z_i.real, z_i.imag
            for col in range(out.shape[1]):
                val, ok_val = _combine_deriv1_device(kind, tmp[row, col], tmp[row, col + 2], zx, zy)
                if not ok_val:
                    status[row] = RANGE_ERROR
                    for bad in range(out.shape[1]):
                        out[row, bad] = _NAN
                    return
                out[row, col] = val

    _CUDA_DERIV_CACHE.append((_shift_nu_cuda, _combine_deriv1_pair_cuda, _combine_deriv1_cuda))
    return _CUDA_DERIV_CACHE[0]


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


def _make_family(kind: int, symbol: str, name: str | None = None) -> tuple[Any, Any]:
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

    base_name = f"{symbol.lower()}v" if name is None else name
    scalar.__name__ = base_name
    scalar.__qualname__ = scalar.__name__
    scalar.__doc__ = f"Evaluate complex Bessel function {symbol}_nu(z) on CPU or CUDA."

    sequence.__name__ = f"{base_name}_all"
    sequence.__qualname__ = sequence.__name__
    sequence.__doc__ = (
        f"Evaluate complex Bessel sequence {symbol}_(nu + k)(z) for k < n_end on CPU or CUDA.\n\n"
        "Raises:\n    MemoryError: The sequence exceeds host allocation limits.\n"
    )

    _register_family_overloads(kind, scalar, sequence)
    return scalar, sequence


jv, jv_all = _make_family(J, "J")
yv, yv_all = _make_family(Y, "Y")
iv, iv_all = _make_family(I, "I")
kv, kv_all = _make_family(K, "K")
hankel1, hankel1_all = _make_family(H1, "H^(1)", "hankel1")
hankel2, hankel2_all = _make_family(H2, "H^(2)", "hankel2")


@njit(fastmath=False)
def _combine_deriv1_val(kind, a, b, x, y):
    ha = 0.5 * a
    hb = 0.5 * b
    if kind == I:
        val = ha + hb
    elif kind == K:
        val = -ha - hb
    else:
        val = ha - hb
    if kind < H1 and x > 0.0 and y == 0.0:  # noqa: RUF069 (exact real-axis sign preservation)
        val = complex(val.real, 0.0)
    if not (math.isfinite(val.real) and math.isfinite(val.imag)):
        return _NAN, RANGE_ERROR
    return val, OK


@njit(fastmath=False)
def _eval_deriv1_cpu(kind, nu, z):
    vm, stm = _eval_cpu(kind, nu - 1.0, z)
    vp, stp = _eval_cpu(kind, nu + 1.0, z)
    small_z = max(abs(z.real), abs(z.imag)) <= 2.5
    if (
        stm == OK
        and stp == NUMERICAL_FAILURE
        and small_z
        and max(abs(vm.real), abs(vm.imag)) >= 2.0**-900
    ):
        vp = 0.0j
        stp = OK
    elif (
        stp == OK
        and stm == NUMERICAL_FAILURE
        and small_z
        and max(abs(vp.real), abs(vp.imag)) >= 2.0**-900
    ):
        vm = 0.0j
        stm = OK
    if stm != OK:
        return _NAN, stm
    if stp != OK:
        return _NAN, stp
    return _combine_deriv1_val(kind, vm, vp, z.real, z.imag)


@njit(fastmath=False)
def _fill_deriv1_cpu(kind, nu, z, out, row, tmp, buf_i, buf_sh, buf_sl):
    width = out.shape[1]
    if width == 0:
        return OK
    st = _fill_cpu(kind, nu - 1.0, z, tmp, 0, buf_i, buf_sh, buf_sl)
    if st != OK:
        if st == NUMERICAL_FAILURE and max(abs(z.real), abs(z.imag)) <= 2.5:
            for col in range(width):
                val, st_c = _eval_deriv1_cpu(kind, nu + float(col), z)
                if st_c != OK:
                    for bad in range(width):
                        out[row, bad] = _NAN
                    return st_c
                out[row, col] = val
            return OK
        for col in range(width):
            out[row, col] = _NAN
        return st
    zx, zy = z.real, z.imag
    for col in range(width):
        val, st_c = _combine_deriv1_val(kind, tmp[0, col], tmp[0, col + 2], zx, zy)
        if st_c != OK:
            for bad in range(width):
                out[row, bad] = _NAN
            return st_c
        out[row, col] = val
    return OK


@njit(fastmath=False, parallel=True)
def _batch_deriv1_cpu(kind, nu, z, out, status) -> None:
    tmp_w = out.shape[1] + 2
    tile = _TILE if tmp_w > 3 else 1
    for row in prange(out.shape[0]):
        tmp = np.empty((1, tmp_w), np.complex128)
        buf_i = np.empty(tile, np.complex128)
        buf_sh = np.empty(tile, np.float64)
        buf_sl = np.empty(tile, np.float64)
        nu_i = nu[0] if nu.shape[0] == 1 else nu[row]
        z_i = z[0] if z.shape[0] == 1 else z[row]
        status[row] = _fill_deriv1_cpu(kind, nu_i, z_i, out, row, tmp, buf_i, buf_sh, buf_sl)


def _validate_deriv(n: Any) -> int:
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)):
        msg = "Derivative order n must be an integer (0 or 1)"
        raise TypeError(msg)
    val = int(n)
    if val < 0:
        msg = "Derivative order n must be non-negative"
        raise ValueError(msg)
    if val > 1:
        msg = "Only derivatives up to order n=1 are currently supported"
        raise NotImplementedError(msg)
    return val


def _eval_deriv1_array_api(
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

    if width == 0:
        return _eval_array_api(
            kind,
            nu,
            z,
            0,
            squeeze_width=False,
            return_status=return_status,
        )

    if width > _MAX_LENGTH - 2:
        raise MemoryError("Bessel derivative sequence exceeds native allocation size")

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
        shift_nu_cuda, combine_deriv1_pair_cuda, combine_deriv1_cuda = _get_cuda_deriv()
        d_z = cuda.as_cuda_array(_contiguous_cuda_1d(xp, z_1d, 16))
        out_xp = xp.empty((batch_size, width), dtype=xp.complex128, device=device)
        st_xp = xp.empty((batch_size,), dtype=xp.int32, device=device)
        d_st = cuda.as_cuda_array(st_xp)
        blocks = (batch_size + _CUDA_THREADS - 1) // _CUDA_THREADS
        if nu_b is None:
            nu_m_1d = xp.asarray([_scalar_nu(nu) - 1.0], dtype=xp.float64, device=device)
            d_nu_m = cuda.as_cuda_array(_contiguous_cuda_1d(xp, nu_m_1d, 8))
        else:
            d_nu = cuda.as_cuda_array(_contiguous_cuda_1d(xp, nu_1d, 8))
            d_nu_m = cuda.device_array(d_nu.shape, dtype=np.float64)
            shift_nu_cuda[
                (d_nu.size + _CUDA_THREADS - 1) // _CUDA_THREADS,
                _CUDA_THREADS,
            ](d_nu, d_nu_m, -1.0)
        if squeeze_width:
            if nu_b is None:
                nu_p_1d = xp.asarray([_scalar_nu(nu) + 1.0], dtype=xp.float64, device=device)
                d_nu_p = cuda.as_cuda_array(_contiguous_cuda_1d(xp, nu_p_1d, 8))
            else:
                d_nu_p = cuda.device_array(d_nu.shape, dtype=np.float64)
                shift_nu_cuda[
                    (d_nu.size + _CUDA_THREADS - 1) // _CUDA_THREADS,
                    _CUDA_THREADS,
                ](d_nu, d_nu_p, 1.0)
            d_tmp_m = cuda.device_array((batch_size, 1), dtype=np.complex128)
            d_st_m = cuda.device_array((batch_size,), dtype=np.int32)
            d_tmp_p = cuda.device_array((batch_size, 1), dtype=np.complex128)
            d_st_p = cuda.device_array((batch_size,), dtype=np.int32)
            bessel_cuda[blocks, _CUDA_THREADS](np.int64(kind), d_nu_m, d_z, d_tmp_m, d_st_m)
            bessel_cuda[blocks, _CUDA_THREADS](np.int64(kind), d_nu_p, d_z, d_tmp_p, d_st_p)
            combine_deriv1_pair_cuda[blocks, _CUDA_THREADS](
                np.int64(kind),
                d_z,
                d_tmp_m,
                d_st_m,
                d_tmp_p,
                d_st_p,
                cuda.as_cuda_array(out_xp),
                d_st,
            )
        else:
            d_tmp = cuda.device_array((batch_size, width + 2), dtype=np.complex128)
            bessel_cuda[blocks, _CUDA_THREADS](
                np.int64(kind),
                d_nu_m,
                d_z,
                d_tmp,
                d_st,
            )
            combine_deriv1_cuda[blocks, _CUDA_THREADS](
                np.int64(kind),
                d_z,
                d_tmp,
                cuda.as_cuda_array(out_xp),
                d_st,
            )
        cuda.synchronize()
    else:
        out_np = np.empty((batch_size, width), dtype=np.complex128)
        st_np = np.empty((batch_size,), dtype=np.int32)
        _batch_deriv1_cpu(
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


def _evaluate_deriv(
    kind: int,
    nu: Any,
    z: Any,
    width: int,
    n: Any,
    *,
    squeeze_width: bool,
    return_status: bool,
) -> Any:
    order = _validate_deriv(n)
    if order == 0:
        return _evaluate(
            kind,
            nu,
            z,
            width,
            squeeze_width=squeeze_width,
            return_status=return_status,
        )
    if _is_scalar(nu) and _is_scalar(z):
        if squeeze_width:
            val, st = _eval_deriv1_cpu(kind, _scalar_nu(nu), _scalar_z(z))
            value = complex(val)
            return (value, int(st)) if return_status else value
        if width < 0:
            out_empty = np.empty(0, dtype=np.complex128)
            return (out_empty, OUT_OF_DOMAIN) if return_status else out_empty
        if width == 0:
            return _evaluate(
                kind,
                nu,
                z,
                0,
                squeeze_width=False,
                return_status=return_status,
            )
        if width > _MAX_LENGTH - 2:
            raise MemoryError("Bessel derivative sequence exceeds native allocation size")
        out = np.empty((1, width), dtype=np.complex128)
        tile = _TILE if width + 2 > 3 else 1
        st = _fill_deriv1_cpu(
            kind,
            _scalar_nu(nu),
            _scalar_z(z),
            out,
            0,
            np.empty((1, width + 2), np.complex128),
            np.empty(tile, np.complex128),
            np.empty(tile, np.float64),
            np.empty(tile, np.float64),
        )
        seq = out[0]
        return (seq, int(st)) if return_status else seq

    return _eval_deriv1_array_api(
        kind,
        nu,
        z,
        width,
        squeeze_width=squeeze_width,
        return_status=return_status,
    )


def _register_deriv_overloads(kind: int, scalar_fn: Any, sequence_fn: Any) -> None:
    @overload(scalar_fn, prefer_literal=True)
    def ov_scalar(nu, z, n=1, return_status=False):  # noqa: FBT002
        want_status = _literal_bool(return_status)
        if want_status is None:
            return None
        scalar_types = (types.Boolean, types.Float, types.Integer, types.Complex)
        if not isinstance(nu, scalar_types) or not isinstance(z, scalar_types):
            return None
        if isinstance(n, (bool, types.Boolean)) or not (
            isinstance(n, (int, types.Omitted, types.Integer))
        ):

            def impl_bad_n(nu, z, n=1, return_status=False):  # noqa: ARG001, FBT002
                raise TypeError("Derivative order n must be an integer (0 or 1)")

            return impl_bad_n

        if want_status:

            def impl_status(nu, z, n=1, return_status=False):  # noqa: ARG001, FBT002
                if n < 0:
                    raise ValueError("Derivative order n must be non-negative")
                if n > 1:
                    raise NotImplementedError(
                        "Only derivatives up to order n=1 are currently supported"
                    )
                if n == 0:
                    return _eval_cpu(kind, _njit_nu(nu), _njit_z(z))
                return _eval_deriv1_cpu(kind, _njit_nu(nu), _njit_z(z))

            return impl_status

        def impl_value(nu, z, n=1, return_status=False):  # noqa: ARG001, FBT002
            if n < 0:
                raise ValueError("Derivative order n must be non-negative")
            if n > 1:
                raise NotImplementedError(
                    "Only derivatives up to order n=1 are currently supported"
                )
            if n == 0:
                value, _ = _eval_cpu(kind, _njit_nu(nu), _njit_z(z))
                return value
            value, _ = _eval_deriv1_cpu(kind, _njit_nu(nu), _njit_z(z))
            return value

        return impl_value

    @overload(sequence_fn, prefer_literal=True)
    def ov_sequence(nu, z, n_end, n=1, return_status=False):  # noqa: ARG001, FBT002
        want_status = _literal_bool(return_status)
        if want_status is None:
            return None
        scalar_types = (types.Boolean, types.Float, types.Integer, types.Complex)
        if not isinstance(nu, scalar_types) or not isinstance(z, scalar_types):
            return None
        if isinstance(n, (bool, types.Boolean)) or not (
            isinstance(n, (int, types.Omitted, types.Integer))
        ):

            def impl_bad_n(nu, z, n_end, n=1, return_status=False):  # noqa: ARG001, FBT002
                raise TypeError("Derivative order n must be an integer (0 or 1)")

            return impl_bad_n

        if want_status:

            def impl_status(nu, z, n_end, n=1, return_status=False):  # noqa: ARG001, FBT002
                if n < 0:
                    raise ValueError("Derivative order n must be non-negative")
                if n > 1:
                    raise NotImplementedError(
                        "Only derivatives up to order n=1 are currently supported"
                    )
                length = _native_offset(n_end)
                if length < 0:
                    return np.empty(0, np.complex128), OUT_OF_DOMAIN
                if length == 0:
                    out0 = np.empty((1, 0), np.complex128)
                    st0 = _fill_cpu(
                        kind,
                        _njit_nu(nu),
                        _njit_z(z),
                        out0,
                        0,
                        np.empty(1, np.complex128),
                        np.empty(1, np.float64),
                        np.empty(1, np.float64),
                    )
                    return out0[0], st0
                if length > _MAX_LENGTH - (2 if n == 1 else 0):
                    raise MemoryError("Bessel derivative sequence exceeds native allocation size")
                out = np.empty((1, int(length)), np.complex128)
                extra = 2 if n == 1 else 0
                tile = _TILE if length + extra > 3 else 1
                buf_i = np.empty(tile, np.complex128)
                buf_sh = np.empty(tile, np.float64)
                buf_sl = np.empty(tile, np.float64)
                if n == 0:
                    status = _fill_cpu(
                        kind, _njit_nu(nu), _njit_z(z), out, 0, buf_i, buf_sh, buf_sl
                    )
                    return out[0], status
                tmp = np.empty((1, int(length) + 2), np.complex128)
                status = _fill_deriv1_cpu(
                    kind, _njit_nu(nu), _njit_z(z), out, 0, tmp, buf_i, buf_sh, buf_sl
                )
                return out[0], status

            return impl_status

        def impl_value(nu, z, n_end, n=1, return_status=False):  # noqa: ARG001, FBT002
            if n < 0:
                raise ValueError("Derivative order n must be non-negative")
            if n > 1:
                raise NotImplementedError(
                    "Only derivatives up to order n=1 are currently supported"
                )
            length = _native_offset(n_end)
            if length < 0:
                return np.empty(0, np.complex128)
            if length == 0:
                return np.empty(0, np.complex128)
            if length > _MAX_LENGTH - (2 if n == 1 else 0):
                raise MemoryError("Bessel derivative sequence exceeds native allocation size")
            out = np.empty((1, int(length)), np.complex128)
            extra = 2 if n == 1 else 0
            tile = _TILE if length + extra > 3 else 1
            buf_i = np.empty(tile, np.complex128)
            buf_sh = np.empty(tile, np.float64)
            buf_sl = np.empty(tile, np.float64)
            if n == 0:
                _fill_cpu(kind, _njit_nu(nu), _njit_z(z), out, 0, buf_i, buf_sh, buf_sl)
                return out[0]
            tmp = np.empty((1, int(length) + 2), np.complex128)
            _fill_deriv1_cpu(kind, _njit_nu(nu), _njit_z(z), out, 0, tmp, buf_i, buf_sh, buf_sl)
            return out[0]

        return impl_value


def _make_deriv_family(kind: int, prefix: str, symbol: str) -> tuple[Any, Any]:
    def scalar(nu: Any, z: Any, n: Any = 1, *, return_status: bool = False) -> Any:
        return _evaluate_deriv(
            kind,
            nu,
            z,
            1,
            n,
            squeeze_width=True,
            return_status=return_status,
        )

    def sequence(nu: Any, z: Any, n_end: Any, n: Any = 1, *, return_status: bool = False) -> Any:
        length = _validate_length(n_end)
        return _evaluate_deriv(
            kind,
            nu,
            z,
            length,
            n,
            squeeze_width=False,
            return_status=return_status,
        )

    scalar.__name__ = f"{prefix}vp"
    scalar.__qualname__ = scalar.__name__
    scalar.__doc__ = (
        f"Evaluate Bessel function derivative d^n/dz^n {symbol}_nu(z) (up to n=1) on CPU or CUDA."
    )

    sequence.__name__ = f"{prefix}vp_all"
    sequence.__qualname__ = sequence.__name__
    sequence.__doc__ = (
        f"Evaluate Bessel derivative sequence d^n/dz^n {symbol}_(nu + k)(z) (up to n=1) "
        "for k < n_end on CPU or CUDA.\n\n"
        "Raises:\n"
        "    MemoryError: The sequence exceeds host allocation limits.\n"
        "    NotImplementedError: Derivative order n exceeds 1.\n"
    )

    _register_deriv_overloads(kind, scalar, sequence)
    return scalar, sequence


jvp, jvp_all = _make_deriv_family(J, "j", "J")
yvp, yvp_all = _make_deriv_family(Y, "y", "Y")
ivp, ivp_all = _make_deriv_family(I, "i", "I")
kvp, kvp_all = _make_deriv_family(K, "k", "K")
h1vp, h1vp_all = _make_deriv_family(H1, "h1", "H^(1)")
h2vp, h2vp_all = _make_deriv_family(H2, "h2", "H^(2)")
