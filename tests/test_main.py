import importlib.util
import os
import platform
from collections import Counter
from importlib.metadata import version
from itertools import groupby, starmap
from operator import attrgetter
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from array_api_compat import array_namespace
from numba import njit

from tests._cases import (
    FAMILIES,
    Case,
    expected_lip_sign,
    fixed_cases,
    full_range_cases,
    full_range_sequences,
    lip_cases,
    random_cases,
    rejected_cases,
)
from tests._flint_oracle import ORACLE_VERSION, compare, output_kind

# Run the same fixed corpus and seed on both targets. The holdout is opt-in.
SWEEP = os.environ.get("NUMBA_BESSEL_SWEEP") == "1"
COMMON = (*fixed_cases(), *random_cases(72, 0xB355E1))
if SWEEP:
    COMMON += tuple(random_cases(2048, 0xBE55E1))
REJECTED = tuple(rejected_cases())
# A range error can be positively identified or rejected conservatively.
NAN_STATUSES = {"pole": (4,), "overflow": (2, 3), "underflow": (2, 3)}


def inputs(cases):
    nu = np.array([c.nu for c in cases], dtype=np.float64)
    z = np.array([c.z for c in cases], dtype=np.complex128)
    return nu, z


def score(backend, family, rows, *, check_lips=False, full_range=False):
    counts = Counter()
    problems = []
    worst = (-1.0, "", "")
    for case, result, status in rows:
        where = case.describe()
        counts[case.label] += 1
        if full_range:
            kind = output_kind(family, case.nu, case.n, case.z)
            if kind == "undecided":
                problems.append(f"{where}: FLINT could not certify output range")
                continue
            if kind in NAN_STATUSES:
                if status not in NAN_STATUSES[kind] or not (
                    np.isnan(result.real) and np.isnan(result.imag)
                ):
                    problems.append(
                        f"{where}: expected NaN with status in {NAN_STATUSES[kind]} ({kind}), "
                        f"got {result!r}, {status}"
                    )
                continue
            if kind == "finite" and result == 0:
                problems.append(f"{where}: zero for a nonzero representable result")
                continue
        if status != 0 or not np.isfinite(result):
            problems.append(f"{where}: expected finite OK, got {result!r}, {status}")
            continue
        if case.z.real > 0 and case.z.imag == 0 and result.imag != 0:
            problems.append(f"{where}: positive axis imaginary component {result.imag}")
        if check_lips and case.label == "distinct lips":
            if result.imag * expected_lip_sign(family, case) <= 0:
                problems.append(f"{where}: wrong lip, got {result!r}")
        verdict, bound, detail = compare(
            family, case.nu, case.n, case.z, complex(result), full_range=full_range
        )
        if verdict != "pass":
            problems.append(f"{where}: {verdict}; {detail}")
        if bound > worst[0]:
            worst = bound, where, detail
    header = f"{backend} {family}; {ORACLE_VERSION}; {dict(counts)}"
    assert not problems, f"{header}; {len(problems)} issues:\n" + "\n".join(problems)


def reject(value, status, where, *, expected=(1,)):
    assert status in expected, f"{where}: expected status in {expected}, got {status} ({value!r})"
    assert np.isnan(np.real(value)).all() and np.isnan(np.imag(value)).all(), where


@njit(fastmath=False)
def cpu_echo(nu, z):
    return nu, z.real, z.imag


@pytest.fixture(scope="module")
def api():
    import numba_bessel

    assert not hasattr(numba_bessel, "bessel_cuda")
    assert (
        numba_bessel.OK,
        numba_bessel.OUT_OF_DOMAIN,
        numba_bessel.NUMERICAL_FAILURE,
        numba_bessel.RANGE_ERROR,
        numba_bessel.SINGULAR,
    ) == (0, 1, 2, 3, 4)
    return numba_bessel


def test_cpu_input_bits():
    cases = (*lip_cases("J"), *fixed_cases())
    nu, z = inputs(cases)
    actual = np.asarray(list(starmap(cpu_echo, zip(nu, z, strict=True))))
    expected = np.asarray([(c.nu, c.z.real, c.z.imag) for c in cases])
    np.testing.assert_array_equal(actual.view("uint64"), expected.view("uint64"))
    assert cpu_echo.nopython_signatures


@pytest.mark.parametrize("family", FAMILIES)
def test_cpu_scalar_gate(api, family):
    scalar = getattr(api, f"bessel{family.lower()}")

    @njit(fastmath=False)
    def run(nu, z, n):
        return scalar(nu, z, n, return_status=True)

    @njit(fastmath=False)
    def run_val(nu, z, n):
        return scalar(nu, z, n)

    def rows():
        for case in (*COMMON, *lip_cases(family)):
            value, status = run(case.nu, case.z, case.n)
            yield case, value, status

    backend = f"CPU ({platform.machine()}, Numba {version('numba')}, njit scalar)"
    score(backend, family, rows(), check_lips=True)
    assert run.nopython_signatures
    for case in (*fixed_cases(), *lip_cases(family)):
        val = run_val(case.nu, case.z, case.n)
        ref, st = run(case.nu, case.z, case.n)
        assert st == api.OK and val == ref
    assert run_val.nopython_signatures
    for case in REJECTED:
        reject(*run(case.nu, case.z, case.n), case.describe())
        v = run_val(case.nu, case.z, case.n)
        assert np.isnan(v.real) and np.isnan(v.imag)
    reject(*run(0.3, 1 + 0.5j, 1.5), "noninteger shift")


@pytest.mark.parametrize("family", FAMILIES)
def test_cpu_full_range_gate(api, family):
    scalar = getattr(api, f"bessel{family.lower()}")

    @njit(fastmath=False)
    def run(nu, z, n):
        return scalar(nu, z, n, return_status=True)

    rows = ((c, *run(c.nu, c.z, c.n)) for c in full_range_cases(family))
    score("CPU full range (njit scalar)", family, rows, full_range=True)
    assert run.nopython_signatures


@pytest.mark.parametrize("family", FAMILIES)
def test_cpu_sequence_gate(api, family):
    sequence = getattr(api, f"bessel{family.lower()}_all")

    @njit(fastmath=False)
    def run(nu, z, n_end):
        return sequence(nu, z, n_end, return_status=True)

    @njit(fastmath=False)
    def run_val(nu, z, n_end):
        return sequence(nu, z, n_end)

    @njit(fastmath=False)
    def run_first(nu, z, n_end, first):
        return sequence(nu, z, n_end, first=first, return_status=True)

    score("CPU (njit sequence)", family, sequence_rows(family, run))
    assert run.nopython_signatures
    assert np.array_equal(run_val(0.3, 1.5 + 0.5j, 4), run(0.3, 1.5 + 0.5j, 4)[0])
    assert run_val.nopython_signatures
    seq_f, st_f = run_first(0.3, 1.5 + 0.5j, 3, 2)
    assert st_f == api.OK and np.array_equal(seq_f, run(0.3, 1.5 + 0.5j, 5)[0][2:])
    assert run_first.nopython_signatures
    for invalid_length in (-1, 1.5):
        values, status = run(0.3, -1 + 0.25j, invalid_length)
        assert values.shape == (0,)
        reject(values, status, f"n_end={invalid_length}")
        assert run_val(0.3, -1 + 0.25j, invalid_length).shape == (0,)


def full_range_sequence_rows(family, run):
    for base, length in full_range_sequences():
        cases = tuple(Case(base.nu, n, base.z, base.label) for n in range(length))
        kinds = {output_kind(family, c.nu, c.n, c.z) for c in cases}
        where = f"{base.describe()}, length={length}"
        assert "undecided" not in kinds, where
        values, status = run(base.nu, base.z, length)
        assert values.shape == (length,), where
        assert values.dtype == np.complex128, where
        bad = kinds & NAN_STATUSES.keys()
        if bad:
            expected = tuple(sorted({code for kind in bad for code in NAN_STATUSES[kind]}))
            reject(values, status, where, expected=expected)
        else:
            assert status == 0, f"{where}: expected OK, got status {status}"
            for case, value in zip(cases, values, strict=True):
                yield case, value, status


@pytest.mark.parametrize("family", FAMILIES)
def test_cpu_full_range_sequences(api, family):
    sequence = getattr(api, f"bessel{family.lower()}_all")

    @njit(fastmath=False)
    def run(nu, z, length):
        return sequence(nu, z, length, return_status=True)

    rows = full_range_sequence_rows(family, run)
    score("CPU full range (njit sequence)", family, rows, full_range=True)
    assert run.nopython_signatures


def sequence_rows(family, run):
    lips = tuple(lip_cases(family))
    for length, case in zip((1, 2, 8, 9), (lips[i] for i in (0, 5, 2, 7)), strict=True):
        values, status = run(case.nu, case.z, length)
        assert values.shape == (length,)
        assert values.dtype == np.complex128
        for n, value in enumerate(values):
            yield Case(case.nu, n, case.z, "sequence columns"), value, status


class _CpuArray:
    """Minimal Array-API CPU wrapper backed by NumPy."""

    def __init__(self, data):
        self._data = np.asarray(data)

    @property
    def dtype(self):
        return self._data.dtype

    @property
    def shape(self):
        return self._data.shape

    @property
    def device(self):
        return "cpu"

    def __array__(self, dtype=None, copy=None):  # noqa: PLW3201 (NumPy protocol)
        return (
            np.asarray(self._data, dtype=dtype)
            if copy is None
            else np.array(self._data, dtype=dtype, copy=copy)
        )

    def __array_namespace__(self, api_version=None):  # noqa: PLW3201 (Array API)
        del api_version
        return _cpu_ns


def _unwrap_cpu(x):
    return x._data if isinstance(x, _CpuArray) else x


_np_api = cast("Any", array_namespace(np.empty(0)))

_cpu_ns = SimpleNamespace(
    __name__="test_cpu_ns",
    float64=_np_api.float64,
    complex128=_np_api.complex128,
    int32=_np_api.int32,
    int64=_np_api.int64,
    uint64=_np_api.uint64,
    bool=_np_api.bool,
    isdtype=_np_api.isdtype,
    asarray=lambda x, dtype=None, device=None, copy=None: _CpuArray(
        _np_api.asarray(_unwrap_cpu(x), dtype=dtype, copy=copy)
    ),
    empty=lambda shape, dtype=None, device=None: _CpuArray(_np_api.empty(shape, dtype=dtype)),
    full=lambda shape, fill_value, dtype=None, device=None: _CpuArray(
        _np_api.full(shape, fill_value, dtype=dtype)
    ),
    zeros=lambda shape, dtype=None, device=None: _CpuArray(_np_api.zeros(shape, dtype=dtype)),
    broadcast_arrays=lambda *arrs: tuple(
        _CpuArray(a) for a in _np_api.broadcast_arrays(*[_unwrap_cpu(x) for x in arrs])
    ),
    reshape=lambda x, shape: _CpuArray(_np_api.reshape(_unwrap_cpu(x), shape)),
    astype=lambda x, dtype, copy=True: _CpuArray(_np_api.astype(_unwrap_cpu(x), dtype, copy=copy)),
    bitwise_right_shift=lambda x, y: _CpuArray(
        _np_api.bitwise_right_shift(_unwrap_cpu(x), _unwrap_cpu(y))
    ),
    bitwise_and=lambda x, y: _CpuArray(_np_api.bitwise_and(_unwrap_cpu(x), _unwrap_cpu(y))),
    where=lambda cond, x, y: _CpuArray(
        _np_api.where(_unwrap_cpu(cond), _unwrap_cpu(x), _unwrap_cpu(y))
    ),
)


def test_cpu_array_api_dispatch(api):
    # Direct Python scalar contract
    assert api.besselj(0.3, 1.0 + 0.5j) == api.besselj(0.3, 1.0 + 0.5j, return_status=True)[0]
    assert np.isnan(api.besselj(-0.1, 1.0 + 0.5j))
    assert api.besselj(-0.1, 1.0 + 0.5j, return_status=True)[1] == api.OUT_OF_DOMAIN

    # NumPy 2-D broadcasting, scalar+array mixing, per-element int64/uint64 shifts, cut lips
    nu = np.array([[0.3], [0.5]], dtype=np.float64)
    z = np.array(
        [[1.2 + 0.4j, complex(-2.0, 0.0), complex(-2.0, -0.0), 1.0 + 0.0j]], dtype=np.complex128
    )
    vals, st = api.besselj(nu, z, np.array([0, 3, 3, -1], dtype=np.int64), return_status=True)
    assert isinstance(vals, np.ndarray) and vals.shape == (2, 4) and st.shape == (2, 4)
    assert np.array_equal(st[:, :3], np.zeros((2, 3), dtype=np.int32))
    assert np.array_equal(st[:, 3], np.full(2, api.OUT_OF_DOMAIN, dtype=np.int32))
    assert np.isnan(vals[:, 3]).all()
    assert vals[0, 1].imag * vals[0, 2].imag < 0.0

    # Mixed uint64 shift array (including u64 max)
    shifts_u64 = np.array([0, 2**53 + 1, 2**64 - 1], dtype=np.uint64)
    vals_u, st_u = api.besselj(0.5, complex(2.0**200), shifts_u64, return_status=True)
    assert vals_u.shape == (3,) and np.all(st_u == api.OK)
    for idx, shift_val in enumerate(shifts_u64):
        assert vals_u[idx] == api.besselj(0.5, complex(2.0**200), shift_val)

    # Sequence shapes, first offset, n_end=0, empty batches, invalid n_end, huge MemoryError
    seq, seq_st = api.besselk_all(
        0.3, np.array([1.5 + 0.2j, 0.0 + 0j]), 3, first=1, return_status=True
    )
    assert seq.shape == (2, 3) and seq_st[0] == api.OK and seq_st[1] == api.SINGULAR
    assert np.isnan(seq[1]).all()
    assert api.besselk_all(0.3, np.array([0.0 + 0j]), 0, return_status=True)[1][0] == api.OK
    bad_seq, bad_st = api.besselj_all(0.3, z[0], -1, return_status=True)
    assert bad_seq.shape == (4, 0) and np.all(bad_st == api.OUT_OF_DOMAIN)
    empty_out, empty_st = api.besselj(0.3, np.empty(0, dtype=np.complex128), return_status=True)
    assert empty_out.shape == (0,) and empty_st.shape == (0,)
    with pytest.raises(MemoryError):
        api.besselj_all(0.3, 1.0 + 0j, 2**62)

    # Custom Array-API CPU wrapper preserves namespace return type
    wrap_nu = _CpuArray(nu)
    wrap_z = _CpuArray(z[:, :3])
    wrap_val, wrap_st = api.besselj(wrap_nu, wrap_z, return_status=True)
    assert isinstance(wrap_val, _CpuArray) and isinstance(wrap_st, _CpuArray)
    assert wrap_val.shape == (2, 3) and np.all(wrap_st._data == api.OK)
    assert np.array_equal(wrap_val._data, api.besselj(nu, z[:, :3]))


def unavailable(reason):
    if os.environ.get("NUMBA_BESSEL_REQUIRE_GPU") == "1":
        pytest.fail(reason)
    pytest.skip(reason)


@pytest.fixture(scope="module")
def gpu():
    if os.environ.get("NUMBA_ENABLE_CUDASIM", "0") != "0":
        unavailable("simulation is not a real CUDA release-gate run")
    if importlib.util.find_spec("numba_cuda_mlir") is None:
        unavailable("optional numba-cuda-mlir is not installed")

    pathfinder = importlib.import_module("cuda.pathfinder")
    try:
        cuda = cast("Any", importlib.import_module("numba_cuda_mlir.cuda"))
    except pathfinder.DynamicLibNotFoundError as exc:
        unavailable(f"CUDA shared library unavailable: {exc}")
    if not cuda.is_available():
        unavailable("no supported CUDA-MLIR device/driver")

    @cuda.jit(fastmath=False)
    def echo(nu, z, output):
        i = cuda.grid(1)
        if i < nu.size:
            output[i, 0] = nu[i]
            output[i, 1] = z[i].real
            output[i, 2] = z[i].imag

    cases = (*lip_cases("J"), *fixed_cases())
    nu, z = inputs(cases)
    actual = cuda.device_array((len(cases), 3), dtype=np.float64)
    echo[(len(cases) + 63) // 64, 64](cuda.to_device(nu), cuda.to_device(z), actual)
    expected = np.asarray([(c.nu, c.z.real, c.z.imag) for c in cases])
    np.testing.assert_array_equal(actual.copy_to_host().view("uint64"), expected.view("uint64"))
    cuda.get_current_device()
    return cuda


@pytest.fixture
def cuda_batch(gpu, api, family):
    cuda = gpu
    seq_fn = getattr(api, f"bessel{family.lower()}_all")

    def batch(cases, width, first=None):
        nu, z = inputs(cases)
        dnu, dz = cuda.to_device(nu), cuda.to_device(z)
        if first is None:
            dest_d, st_d = seq_fn(dnu, dz, width, return_status=True)
        else:
            dest_d, st_d = seq_fn(dnu, dz, width, first=first, return_status=True)
        assert hasattr(dest_d, "__cuda_array_interface__") and not isinstance(dest_d, np.ndarray)
        return dest_d.copy_to_host(), st_d.copy_to_host()

    return batch


@pytest.mark.parametrize("family", FAMILIES)
def test_cuda_gate(gpu, api, cuda_batch, family):
    batch = cuda_batch
    cases = (*COMMON, *lip_cases(family))
    # Mix valid and invalid rows in the same launch to check per-row status.
    bad = tuple(case for case in REJECTED if case.label != "bad shift")
    values, statuses = batch((*cases, *bad), 9)
    score(
        "CUDA-MLIR",
        family,
        ((case, values[i, case.n], statuses[i]) for i, case in enumerate(cases)),
        check_lips=True,
    )
    for i, case in enumerate(bad, len(cases)):
        reject(values[i], statuses[i], case.describe())

    # Verify return_status=False returns GPU values directly without status tuple.
    nu, z = inputs(bad[:4])
    seq_fn = getattr(api, f"bessel{family.lower()}_all")
    only_d = seq_fn(gpu.to_device(nu), gpu.to_device(z), 4)
    assert hasattr(only_d, "__cuda_array_interface__") and not isinstance(only_d, np.ndarray)
    only_host = only_d.copy_to_host()
    assert only_host.shape == (4, 4) and np.isnan(only_host).all()

    def one(nu_s, z_s, width):
        vals, sts = batch((Case(nu_s, 0, z_s, "single row"),), width)
        return vals[0], sts[0]

    score("CUDA-MLIR", family, sequence_rows(family, one))


@pytest.mark.parametrize("family", FAMILIES)
def test_cuda_full_range_gate(gpu, api, cuda_batch, family):
    def rows():
        shift = attrgetter("n")
        for first, group in groupby(sorted(full_range_cases(family), key=shift), key=shift):
            cases = tuple(group)
            values, statuses = cuda_batch(cases, 1, first=first)
            for case, (value,), status in zip(cases, values, statuses, strict=True):
                yield case, value, status

    score("CUDA-MLIR full range (single column)", family, rows(), full_range=True)
    values, statuses = cuda_batch((Case(0.3, 0, 1 + 0.5j, "valid input"),), 1, first=-1)
    reject(values[0], statuses[0], "first=-1")

    # Exercise per-element DeviceNDArray shifts for single-value calls.
    single_fn = getattr(api, f"bessel{family.lower()}")
    subset = tuple(c for c in full_range_cases(family) if c.n < 2**63)[:12]
    if subset:
        nu, z = inputs(subset)
        dn = gpu.to_device(np.array([c.n for c in subset], dtype=np.int64))
        vals_d, st_d = single_fn(gpu.to_device(nu), gpu.to_device(z), dn, return_status=True)
        score(
            "CUDA-MLIR full range (per-element shift)",
            family,
            zip(subset, vals_d.copy_to_host(), st_d.copy_to_host(), strict=True),
            full_range=True,
        )


@pytest.mark.parametrize("family", FAMILIES)
def test_cuda_full_range_sequences(cuda_batch, family):
    def one(nu, z, width):
        values, statuses = cuda_batch((Case(nu, 0, z, "single row"),), width, first=0)
        return values[0], statuses[0]

    rows = full_range_sequence_rows(family, one)
    score("CUDA-MLIR full range (sequence)", family, rows, full_range=True)


def test_cuda_array_api_dispatch(gpu, api):
    cuda = gpu

    class CudaArray:
        """Minimal Array-API wrapper backed by a real CUDA DeviceNDArray."""

        def __init__(self, dev):
            self._dev = dev

        @property
        def dtype(self):
            return self._dev.dtype

        @property
        def shape(self):
            return self._dev.shape

        @property
        def device(self):
            return "cuda:0"

        @property
        def __cuda_array_interface__(self):  # noqa: PLW3201 (CUDA Array Interface)
            return self._dev.__cuda_array_interface__

        def __array_namespace__(self, api_version=None):  # noqa: PLW3201 (Array API)
            del api_version
            return cuda_ns

        def __lt__(self, other):
            return CudaArray(cuda.to_device(self._dev.copy_to_host() < _host(other)))

    def _host(x):
        return x._dev.copy_to_host() if isinstance(x, CudaArray) else x

    cuda_ns = SimpleNamespace(
        __name__="test_cuda_ns",
        float64=_np_api.float64,
        complex128=_np_api.complex128,
        int32=_np_api.int32,
        int64=_np_api.int64,
        uint64=_np_api.uint64,
        bool=_np_api.bool,
        isdtype=_np_api.isdtype,
        asarray=lambda x, dtype=None, device=None, copy=None: CudaArray(
            cuda.to_device(np.asarray(_host(x), dtype=dtype, copy=copy))
        ),
        empty=lambda shape, dtype=None, device=None: CudaArray(
            cuda.device_array(shape, dtype=np.dtype(dtype))
        ),
        full=lambda shape, fill_value, dtype=None, device=None: CudaArray(
            cuda.to_device(np.full(shape, fill_value, dtype=dtype))
        ),
        zeros=lambda shape, dtype=None, device=None: CudaArray(
            cuda.to_device(np.zeros(shape, dtype=dtype))
        ),
        broadcast_arrays=lambda *arrs: tuple(
            CudaArray(cuda.to_device(np.ascontiguousarray(a)))
            for a in np.broadcast_arrays(*[_host(x) for x in arrs])
        ),
        reshape=lambda x, shape: CudaArray(x._dev.reshape(shape)),
        astype=lambda x, dtype, copy=True: CudaArray(
            cuda.to_device(np.asarray(_host(x), dtype=dtype))
        ),
        bitwise_right_shift=lambda x, y: CudaArray(
            cuda.to_device(np.bitwise_right_shift(_host(x), _host(y)))
        ),
        bitwise_and=lambda x, y: CudaArray(cuda.to_device(np.bitwise_and(_host(x), _host(y)))),
        where=lambda cond, x, y: CudaArray(
            cuda.to_device(np.where(_host(cond), _host(x), _host(y)))
        ),
    )

    nu_np = np.array([[0.3], [0.5]], dtype=np.float64)
    z_np = np.array([[1.2 + 0.4j, complex(-2.0, 0.0), complex(-2.0, -0.0)]], dtype=np.complex128)
    s_np = np.array([0, 3, 3], dtype=np.int64)

    out_gpu, st_gpu = api.besselj(
        CudaArray(cuda.to_device(nu_np)),
        CudaArray(cuda.to_device(z_np)),
        CudaArray(cuda.to_device(s_np)),
        return_status=True,
    )
    assert isinstance(out_gpu, CudaArray) and isinstance(st_gpu, CudaArray)
    assert out_gpu.device == "cuda:0" and out_gpu.shape == (2, 3)

    out_cpu, st_cpu = api.besselj(nu_np, z_np, s_np, return_status=True)
    out_gpu_h = out_gpu._dev.copy_to_host()
    assert np.array_equal(st_gpu._dev.copy_to_host(), st_cpu)
    assert np.max(np.abs(out_gpu_h - out_cpu)) < 1e-14
    assert out_gpu_h[0, 1].imag * out_gpu_h[0, 2].imag < 0.0

    # High uint64 shifts and explicit bad-shift contract via CUDA Array API
    s_u64 = np.array([0, 2**53 + 1, 2**64 - 1], dtype=np.uint64)
    z_hi = complex(2.0**200)
    u_gpu, u_st = api.besselj(0.5, z_hi, CudaArray(cuda.to_device(s_u64)), return_status=True)
    u_cpu, u_st_cpu = api.besselj(0.5, z_hi, s_u64, return_status=True)
    assert np.array_equal(u_st._dev.copy_to_host(), u_st_cpu)
    assert np.max(np.abs(u_gpu._dev.copy_to_host() - u_cpu)) < 1e-14

    bad_gpu, bad_st = api.besselj(
        0.3,
        1.0 + 0.5j,
        CudaArray(cuda.to_device(np.array([-1], dtype=np.int64))),
        return_status=True,
    )
    assert bad_st._dev.copy_to_host()[0] == api.OUT_OF_DOMAIN
    assert np.isnan(bad_gpu._dev.copy_to_host()).all()

    seq_gpu = api.besselj_all(0.3, CudaArray(cuda.to_device(z_np[0])), 4, first=2)
    assert isinstance(seq_gpu, CudaArray) and seq_gpu.shape == (3, 4)
    seq_cpu = api.besselj_all(0.3, z_np[0], 4, first=2)
    assert np.max(np.abs(seq_gpu._dev.copy_to_host() - seq_cpu)) < 1e-14

    with pytest.raises(TypeError):
        api.besselj(nu_np, CudaArray(cuda.to_device(z_np)))
    with pytest.raises(ValueError, match="Cannot mix"):
        api.besselj(nu_np, cuda.to_device(z_np))
