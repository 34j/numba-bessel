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
    OUT_OF_DOMAIN,
    I,
    J,
    K,
    Y,
)
from ._kernels import _build, _native_offset, _register_offset, _split_offset

_register_offset(overload, types)

_eval_cpu, _fill_cpu = _build(njit(fastmath=False))


@njit(fastmath=False, parallel=True)
def _batch_cpu(kind, nu, z, n_hi, n_lo, out, status) -> None:
    for row in prange(out.shape[0]):
        nu_i = nu[0] if nu.shape[0] == 1 else nu[row]
        z_i = z[0] if z.shape[0] == 1 else z[row]
        hi_i = n_hi[0] if n_hi.shape[0] == 1 else n_hi[row]
        lo_i = n_lo[0] if n_lo.shape[0] == 1 else n_lo[row]
        status[row] = _fill_cpu(kind, nu_i, z_i, hi_i, lo_i, out, row)


_CUDA_CACHE: list[tuple[Any, ...]] = []


def _get_cuda() -> tuple[Any, ...]:
    if _CUDA_CACHE:
        return _CUDA_CACHE[0]

    cuda = cast("Any", import_module("numba_cuda_mlir.cuda"))
    _, fill_cuda = _build(cuda.jit(device=True, fastmath=False))

    @cuda.jit(fastmath=False)
    def _bessel_cuda(kind, nu, z, n_hi, n_lo, out, status) -> None:
        row = cuda.grid(1)
        if row < out.shape[0]:
            nu_i = nu[0] if nu.shape[0] == 1 else nu[row]
            z_i = z[0] if z.shape[0] == 1 else z[row]
            hi_i = n_hi[0] if n_hi.shape[0] == 1 else n_hi[row]
            lo_i = n_lo[0] if n_lo.shape[0] == 1 else n_lo[row]
            status[row] = fill_cuda(kind, nu_i, z_i, hi_i, lo_i, out, row)

    @cuda.jit(fastmath=False)
    def _split_signed_cuda(arr, hi, lo) -> None:
        row = cuda.grid(1)
        if row < arr.shape[0]:
            val = np.int64(arr[row])
            if val < 0:
                hi[row] = np.int64(-1)
                lo[row] = np.int64(0)
            else:
                hi[row] = np.int64(val >> 32)
                lo[row] = np.int64(val & 0xFFFFFFFF)

    @cuda.jit(fastmath=False)
    def _split_unsigned_cuda(arr, hi, lo) -> None:
        row = cuda.grid(1)
        if row < arr.shape[0]:
            val = np.uint64(arr[row])
            hi[row] = np.int64(val >> np.uint64(32))
            lo[row] = np.int64(val & np.uint64(0xFFFFFFFF))

    @cuda.jit(fastmath=False)
    def _cast_float_cuda(src, dst) -> None:
        row = cuda.grid(1)
        if row < src.shape[0]:
            dst[row] = np.float64(src[row])

    @cuda.jit(fastmath=False)
    def _cast_real_complex_cuda(src, dst) -> None:
        row = cuda.grid(1)
        if row < src.shape[0]:
            dst[row] = complex(np.float64(src[row]), 0.0)

    @cuda.jit(fastmath=False)
    def _cast_complex_cuda(src, dst) -> None:
        row = cuda.grid(1)
        if row < src.shape[0]:
            dst[row] = complex(src[row].real, src[row].imag)

    @cuda.jit(fastmath=False)
    def _fill_float_cuda(dst, val) -> None:
        row = cuda.grid(1)
        if row < dst.shape[0]:
            dst[row] = val

    @cuda.jit(fastmath=False)
    def _fill_complex_cuda(dst, val) -> None:
        row = cuda.grid(1)
        if row < dst.shape[0]:
            dst[row] = val

    @cuda.jit(fastmath=False)
    def _fill_int_cuda(dst, val) -> None:
        row = cuda.grid(1)
        if row < dst.shape[0]:
            dst[row] = val

    _CUDA_CACHE.append((
        cuda,
        _bessel_cuda,
        _split_signed_cuda,
        _split_unsigned_cuda,
        _cast_float_cuda,
        _cast_real_complex_cuda,
        _cast_complex_cuda,
        _fill_float_cuda,
        _fill_complex_cuda,
        _fill_int_cuda,
    ))
    return _CUDA_CACHE[0]


def _grid(n_rows: int) -> tuple[int, int]:
    return (n_rows + _CUDA_THREADS - 1) // _CUDA_THREADS, _CUDA_THREADS


def _is_scalar(x: Any) -> bool:
    return isinstance(x, (bool, int, float, complex, np.generic))


def _scalar_nu(nu: Any) -> float:
    if isinstance(nu, (bool, np.bool_, complex, np.complexfloating)):
        return math.nan
    return float(nu)


def _scalar_z(z: Any) -> complex:
    if isinstance(z, (bool, np.bool_)):
        return _NAN
    if isinstance(z, (complex, np.complexfloating)):
        return complex(z)
    return complex(float(z), 0.0)


def _validate_length(n_end: Any) -> int:
    if isinstance(n_end, (bool, np.bool_)) or not isinstance(n_end, (int, np.integer)):
        return -1
    val = int(n_end)
    if val < 0:
        return -1
    if val > _MAX_LENGTH:
        raise MemoryError("Bessel sequence exceeds native allocation size")
    return val


def _has_cuda_interface(x: Any) -> bool:
    return hasattr(x, "__cuda_array_interface__")


def _is_cuda_device(device: Any) -> bool:
    if device is None:
        return False
    name = str(device).lower()
    return "cuda" in name or "gpu" in name


def _common_device(array_args: list[Any]) -> tuple[Any, bool]:
    devices = [getattr(a, "device", None) for a in array_args]
    cuda_flags = [
        _is_cuda_device(d) or _has_cuda_interface(a)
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


def _split_shift_xp(xp: Any, arr: Any, device: Any) -> tuple[Any, Any]:
    flat = xp.reshape(arr, (-1,))
    dtype = flat.dtype
    if xp.isdtype(dtype, ("bool", "real floating", "complex floating")):
        return (
            xp.full(flat.shape, -1, dtype=xp.int64, device=device),
            xp.zeros(flat.shape, dtype=xp.int64, device=device),
        )
    if xp.isdtype(dtype, "unsigned integer"):
        uint64_dtype = getattr(xp, "uint64", None)
        if uint64_dtype is not None and dtype == uint64_dtype:
            shift32 = xp.asarray(32, dtype=uint64_dtype, device=device)
            mask = xp.asarray(0xFFFFFFFF, dtype=uint64_dtype, device=device)
            hi = xp.astype(xp.bitwise_right_shift(flat, shift32), xp.int64)
            lo = xp.astype(xp.bitwise_and(flat, mask), xp.int64)
            return hi, lo
        return xp.zeros(flat.shape, dtype=xp.int64, device=device), xp.astype(flat, xp.int64)
    s64 = flat if dtype == xp.int64 else xp.astype(flat, xp.int64)
    neg = s64 < 0
    neg_one = xp.asarray(-1, dtype=xp.int64, device=device)
    zero = xp.asarray(0, dtype=xp.int64, device=device)
    shift32 = xp.asarray(32, dtype=xp.int64, device=device)
    mask = xp.asarray(0xFFFFFFFF, dtype=xp.int64, device=device)
    hi = xp.where(neg, neg_one, xp.bitwise_right_shift(s64, shift32))
    lo = xp.where(neg, zero, xp.bitwise_and(s64, mask))
    return hi, lo


def _raw_cuda_1d(arr: Any, shape: tuple[int, ...], batch_size: int) -> Any:
    if arr.shape != shape and arr.size != 1:
        raise ValueError(
            "Non-trivial broadcasting across raw CUDA DeviceNDArray inputs is unsupported"
        )
    if not arr.is_c_contiguous():
        raise ValueError("Raw CUDA DeviceNDArray inputs must be C-contiguous")
    flat_len = 1 if (arr.size == 1 and batch_size > 1) else batch_size
    return arr.reshape((flat_len,))


def _eval_cuda_interface(
    kind: int,
    nu: Any,
    z: Any,
    shift: Any,
    width: int,
    *,
    squeeze_width: bool,
    return_status: bool,
) -> Any:
    args = (nu, z, shift)
    array_args = [a for a in args if not _is_scalar(a)]
    if not all(_has_cuda_interface(a) for a in array_args):
        raise ValueError("Cannot mix CUDA and non-CUDA arrays")

    (
        cuda,
        bessel_cuda,
        split_signed_cuda,
        split_unsigned_cuda,
        cast_float_cuda,
        cast_real_complex_cuda,
        cast_complex_cuda,
        fill_float_cuda,
        fill_complex_cuda,
        fill_int_cuda,
    ) = _get_cuda()
    dev_args = [a if _is_scalar(a) else cuda.as_cuda_array(a) for a in args]
    bcast_shapes = (a.shape for a, raw in zip(dev_args, args, strict=True) if not _is_scalar(raw))
    shape = np.broadcast_shapes(*bcast_shapes)

    if width < 0:
        out_empty = cuda.device_array((*shape, 0), dtype=np.complex128)
        if not return_status:
            return out_empty
        st_bad = cuda.device_array(shape, dtype=np.int32)
        n_rows = int(math.prod(shape))
        if n_rows > 0:
            fill_int_cuda[*_grid(n_rows)](st_bad.reshape((n_rows,)), np.int32(OUT_OF_DOMAIN))
            cuda.synchronize()
        return out_empty, st_bad

    batch_size = int(math.prod(shape))
    out_shape = shape if squeeze_width else (*shape, width)
    if batch_size == 0:
        out_empty = cuda.device_array(out_shape, dtype=np.complex128)
        if not return_status:
            return out_empty
        return out_empty, cuda.device_array(shape, dtype=np.int32)

    d_nu_raw, d_z_raw, d_s_raw = dev_args
    if _is_scalar(nu):
        d_nu = cuda.to_device(np.array([_scalar_nu(nu)], dtype=np.float64))
    else:
        flat_nu = _raw_cuda_1d(d_nu_raw, shape, batch_size)
        dt = np.dtype(flat_nu.dtype)
        if dt == np.float64:
            d_nu = flat_nu
        elif dt == np.bool_ or dt.kind == "c":
            d_nu = cuda.device_array(flat_nu.shape, dtype=np.float64)
            fill_float_cuda[*_grid(flat_nu.shape[0])](d_nu, np.float64(math.nan))
        else:
            d_nu = cuda.device_array(flat_nu.shape, dtype=np.float64)
            cast_float_cuda[*_grid(flat_nu.shape[0])](flat_nu, d_nu)

    if _is_scalar(z):
        d_z = cuda.to_device(np.array([_scalar_z(z)], dtype=np.complex128))
    else:
        flat_z = _raw_cuda_1d(d_z_raw, shape, batch_size)
        dt = np.dtype(flat_z.dtype)
        if dt == np.complex128:
            d_z = flat_z
        elif dt == np.bool_:
            d_z = cuda.device_array(flat_z.shape, dtype=np.complex128)
            fill_complex_cuda[*_grid(flat_z.shape[0])](d_z, _NAN)
        elif dt.kind == "c":
            d_z = cuda.device_array(flat_z.shape, dtype=np.complex128)
            cast_complex_cuda[*_grid(flat_z.shape[0])](flat_z, d_z)
        else:
            d_z = cuda.device_array(flat_z.shape, dtype=np.complex128)
            cast_real_complex_cuda[*_grid(flat_z.shape[0])](flat_z, d_z)

    if _is_scalar(shift):
        s_hi, s_lo = _split_offset(shift)
        d_hi = cuda.to_device(np.array([s_hi], dtype=np.int64))
        d_lo = cuda.to_device(np.array([s_lo], dtype=np.int64))
    else:
        flat_s = _raw_cuda_1d(d_s_raw, shape, batch_size)
        dt = np.dtype(flat_s.dtype)
        d_hi = cuda.device_array(flat_s.shape, dtype=np.int64)
        d_lo = cuda.device_array(flat_s.shape, dtype=np.int64)
        n_s = flat_s.shape[0]
        if dt.kind == "i":
            split_signed_cuda[*_grid(n_s)](flat_s, d_hi, d_lo)
        elif dt.kind == "u":
            split_unsigned_cuda[*_grid(n_s)](flat_s, d_hi, d_lo)
        else:
            fill_int_cuda[*_grid(n_s)](d_hi, np.int64(-1))
            fill_int_cuda[*_grid(n_s)](d_lo, np.int64(0))

    d_out = cuda.device_array((batch_size, width), dtype=np.complex128)
    d_st = cuda.device_array((batch_size,), dtype=np.int32)
    bessel_cuda[*_grid(batch_size)](np.int64(kind), d_nu, d_z, d_hi, d_lo, d_out, d_st)
    cuda.synchronize()
    out_dev = d_out.reshape(out_shape)
    if not return_status:
        return out_dev
    return out_dev, d_st.reshape(shape)


def _eval_array_api(
    kind: int,
    nu: Any,
    z: Any,
    shift: Any,
    width: int,
    *,
    squeeze_width: bool,
    return_status: bool,
) -> Any:
    raw_args = (nu, z, shift)
    array_args = [a for a in raw_args if not _is_scalar(a)]
    xp = array_namespace(*array_args)
    device, is_cuda = _common_device(array_args)

    bcast = list(xp.broadcast_arrays(*array_args))
    shape = bcast[0].shape
    b_iter = iter(bcast)

    if width < 0:
        out_empty = xp.empty((*shape, 0), dtype=xp.complex128, device=device)
        if not return_status:
            return out_empty
        st_bad = xp.full(shape, OUT_OF_DOMAIN, dtype=xp.int32, device=device)
        return out_empty, st_bad

    batch_size = int(math.prod(shape))
    out_shape = shape if squeeze_width else (*shape, width)
    if batch_size == 0:
        out_empty = xp.empty(out_shape, dtype=xp.complex128, device=device)
        if not return_status:
            return out_empty
        return out_empty, xp.empty(shape, dtype=xp.int32, device=device)

    nu_b = None if _is_scalar(nu) else next(b_iter)
    z_b = None if _is_scalar(z) else next(b_iter)
    s_b = None if _is_scalar(shift) else next(b_iter)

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
    if s_b is None:
        s_hi, s_lo = _split_offset(shift)
        hi_1d = xp.asarray([s_hi], dtype=xp.int64, device=device)
        lo_1d = xp.asarray([s_lo], dtype=xp.int64, device=device)
    else:
        hi_1d, lo_1d = _split_shift_xp(xp, s_b, device)

    if is_cuda:
        cuda, bessel_cuda, *_ = _get_cuda()
        out_xp = xp.empty((batch_size, width), dtype=xp.complex128, device=device)
        st_xp = xp.empty((batch_size,), dtype=xp.int32, device=device)
        d_nu = cuda.as_cuda_array(_contiguous_cuda_1d(xp, nu_1d, 8))
        d_z = cuda.as_cuda_array(_contiguous_cuda_1d(xp, z_1d, 16))
        d_hi = cuda.as_cuda_array(_contiguous_cuda_1d(xp, hi_1d, 8))
        d_lo = cuda.as_cuda_array(_contiguous_cuda_1d(xp, lo_1d, 8))
        d_out = cuda.as_cuda_array(out_xp)
        d_st = cuda.as_cuda_array(st_xp)
        bessel_cuda[*_grid(batch_size)](np.int64(kind), d_nu, d_z, d_hi, d_lo, d_out, d_st)
        cuda.synchronize()
    else:
        out_np = np.empty((batch_size, width), dtype=np.complex128)
        st_np = np.empty((batch_size,), dtype=np.int32)
        _batch_cpu(
            kind,
            np.asarray(nu_1d, dtype=np.float64),
            np.asarray(z_1d, dtype=np.complex128),
            np.asarray(hi_1d, dtype=np.int64),
            np.asarray(lo_1d, dtype=np.int64),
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
    shift: Any,
    width: int,
    *,
    squeeze_width: bool,
    return_status: bool,
) -> Any:
    args = (nu, z, shift)
    array_args = [a for a in args if not _is_scalar(a)]
    if not array_args:
        if squeeze_width:
            n_hi, n_lo = _split_offset(shift)
            val, st = _eval_cpu(kind, _scalar_nu(nu), _scalar_z(z), n_hi, n_lo)
            value = complex(val)
            return (value, int(st)) if return_status else value
        if width < 0:
            out_empty = np.empty(0, dtype=np.complex128)
            return (out_empty, OUT_OF_DOMAIN) if return_status else out_empty
        out = np.empty((1, width), dtype=np.complex128)
        f_hi, f_lo = _split_offset(shift)
        st = _fill_cpu(kind, _scalar_nu(nu), _scalar_z(z), f_hi, f_lo, out, 0)
        seq = out[0]
        return (seq, int(st)) if return_status else seq

    if any(_has_cuda_interface(a) and not hasattr(a, "__array_namespace__") for a in array_args):
        return _eval_cuda_interface(
            kind,
            nu,
            z,
            shift,
            width,
            squeeze_width=squeeze_width,
            return_status=return_status,
        )

    return _eval_array_api(
        kind,
        nu,
        z,
        shift,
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
    def ov_scalar(nu, z, n=0, return_status=False):  # noqa: FBT002
        del n
        want_status = _literal_bool(return_status)
        if want_status is None:
            return None
        scalar_types = (types.Boolean, types.Float, types.Integer, types.Complex)
        if not isinstance(nu, scalar_types) or not isinstance(z, scalar_types):
            return None

        if want_status:

            def impl_status(nu, z, n=0, return_status=False):  # noqa: ARG001, FBT002
                n_hi, n_lo = _split_offset(n)
                return _eval_cpu(kind, _njit_nu(nu), _njit_z(z), n_hi, n_lo)

            return impl_status

        def impl_value(nu, z, n=0, return_status=False):  # noqa: ARG001, FBT002
            n_hi, n_lo = _split_offset(n)
            value, _ = _eval_cpu(kind, _njit_nu(nu), _njit_z(z), n_hi, n_lo)
            return value

        return impl_value

    @overload(sequence_fn, prefer_literal=True)
    def ov_sequence(nu, z, n_end, first=0, return_status=False):  # noqa: FBT002
        del n_end, first
        want_status = _literal_bool(return_status)
        if want_status is None:
            return None
        scalar_types = (types.Boolean, types.Float, types.Integer, types.Complex)
        if not isinstance(nu, scalar_types) or not isinstance(z, scalar_types):
            return None

        if want_status:

            def impl_status(nu, z, n_end, first=0, return_status=False):  # noqa: ARG001, FBT002
                length = _native_offset(n_end)
                if length < 0:
                    return np.empty(0, np.complex128), OUT_OF_DOMAIN
                if length > _MAX_LENGTH:
                    raise MemoryError("Bessel sequence exceeds native allocation size")
                out = np.empty((1, int(length)), np.complex128)
                f_hi, f_lo = _split_offset(first)
                status = _fill_cpu(kind, _njit_nu(nu), _njit_z(z), f_hi, f_lo, out, 0)
                return out[0], status

            return impl_status

        def impl_value(nu, z, n_end, first=0, return_status=False):  # noqa: ARG001, FBT002
            length = _native_offset(n_end)
            if length < 0:
                return np.empty(0, np.complex128)
            if length > _MAX_LENGTH:
                raise MemoryError("Bessel sequence exceeds native allocation size")
            out = np.empty((1, int(length)), np.complex128)
            f_hi, f_lo = _split_offset(first)
            _fill_cpu(kind, _njit_nu(nu), _njit_z(z), f_hi, f_lo, out, 0)
            return out[0]

        return impl_value


def _make_family(kind: int, symbol: str) -> tuple[Any, Any]:
    def scalar(nu: Any, z: Any, n: Any = 0, *, return_status: bool = False) -> Any:
        return _evaluate(
            kind,
            nu,
            z,
            n,
            1,
            squeeze_width=True,
            return_status=return_status,
        )

    def sequence(
        nu: Any,
        z: Any,
        n_end: Any,
        *,
        first: Any = 0,
        return_status: bool = False,
    ) -> Any:
        length = _validate_length(n_end)
        return _evaluate(
            kind,
            nu,
            z,
            first,
            length,
            squeeze_width=False,
            return_status=return_status,
        )

    scalar.__name__ = f"bessel{symbol.lower()}"
    scalar.__qualname__ = scalar.__name__
    scalar.__doc__ = f"Evaluate complex Bessel function {symbol}_(nu + n)(z) on CPU or CUDA."

    sequence.__name__ = f"bessel{symbol.lower()}_all"
    sequence.__qualname__ = sequence.__name__
    sequence.__doc__ = (
        f"Evaluate complex Bessel sequence {symbol}_(nu + first + k)(z) for k < n_end "
        "on CPU or CUDA.\n\nRaises:\n    MemoryError: The sequence exceeds host allocation "
        "limits.\n"
    )

    _register_family_overloads(kind, scalar, sequence)
    return scalar, sequence


besselj, besselj_all = _make_family(J, "J")
bessely, bessely_all = _make_family(Y, "Y")
besseli, besseli_all = _make_family(I, "I")
besselk, besselk_all = _make_family(K, "K")
