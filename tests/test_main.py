import importlib.util
import os
import platform
from collections import Counter
from importlib.metadata import version
from itertools import starmap
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from array_api_compat import array_namespace
from numba import njit

from tests._cases import (
    FAMILIES,
    FAMILY_NAMES,
    ORDINARY_FAMILIES,
    Case,
    expected_lip_sign,
    fixed_cases,
    full_range_cases,
    full_range_sequences,
    lip_cases,
    negative_order_cases,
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
_NP_API = cast("Any", array_namespace(np.empty(0)))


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
        if family not in {"H1", "H2"} and case.z.real > 0 and case.z.imag == 0 and result.imag != 0:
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
    scalar = getattr(api, FAMILY_NAMES[family])

    @njit(fastmath=False)
    def run(nu, z):
        return scalar(nu, z, return_status=True)

    @njit(fastmath=False)
    def run_val(nu, z):
        return scalar(nu, z)

    def rows():
        for case in (*COMMON, *lip_cases(family)):
            value, status = run(case.nu, case.z)
            yield case, value, status

    backend = f"CPU ({platform.machine()}, Numba {version('numba')}, njit scalar)"
    score(backend, family, rows(), check_lips=True)
    assert run.nopython_signatures
    for case in (*fixed_cases(), *lip_cases(family)):
        val = run_val(case.nu, case.z)
        ref, st = run(case.nu, case.z)
        assert st == api.OK and val == ref
    assert run_val.nopython_signatures
    for case in REJECTED:
        reject(*run(case.nu, case.z), case.describe())
        v = run_val(case.nu, case.z)
        assert np.isnan(v.real) and np.isnan(v.imag)


@pytest.mark.parametrize("family", FAMILIES)
def test_cpu_negative_order_gate(api, family):
    scalar = getattr(api, FAMILY_NAMES[family])

    @njit(fastmath=False)
    def run(nu, z):
        return scalar(nu, z, return_status=True)

    rows = ((c, *run(c.nu, c.z)) for c in negative_order_cases(family))
    score("CPU negative orders (njit scalar)", family, rows, full_range=True)
    assert run.nopython_signatures


@pytest.mark.parametrize("family", FAMILIES)
def test_cpu_full_range_gate(api, family):
    scalar = getattr(api, FAMILY_NAMES[family])

    @njit(fastmath=False)
    def run(nu, z):
        return scalar(nu, z, return_status=True)

    rows = ((c, *run(c.nu, c.z)) for c in full_range_cases(family))
    score("CPU full range (njit scalar)", family, rows, full_range=True)
    assert run.nopython_signatures


@pytest.mark.parametrize("family", FAMILIES)
def test_cpu_sequence_gate(api, family):
    sequence = getattr(api, f"{FAMILY_NAMES[family]}_all")

    @njit(fastmath=False)
    def run(nu, z, n_end):
        return sequence(nu, z, n_end, return_status=True)

    @njit(fastmath=False)
    def run_val(nu, z, n_end):
        return sequence(nu, z, n_end)

    score("CPU (njit sequence)", family, sequence_rows(family, run))
    assert run.nopython_signatures
    assert np.array_equal(run_val(-2.3, 1.5 + 0.5j, 6), run(-2.3, 1.5 + 0.5j, 6)[0])
    assert run_val.nopython_signatures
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
    sequence = getattr(api, f"{FAMILY_NAMES[family]}_all")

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


def _recurrence_specs(family):
    yield 0.3, 1.2 + 0.4j, 12  # R2 small disk
    yield 0.25, 10.0 + 0.0j if family in ORDINARY_FAMILIES else 2.0 + 10.0j, 80  # R3 integral -> R5
    yield 0.25, 45.0 + 3.0j if family in ORDINARY_FAMILIES else 3.0 + 45.0j, 90  # R3 Hankel -> R5
    yield -3.3, complex(-2.0, -0.0), 10  # negative crossing + cut lip
    yield -4.5, 1.5 + 0.5j, 12  # negative half-integer crossing
    yield -5.0, 2.0 - 1.0j, 14  # negative integer crossing zero
    yield (
        0.25,
        50.0 + 2.0j if family in ORDINARY_FAMILIES else 2.0 + 50.0j,
        90,
    )  # through turning point
    z_osc = 300.0 + 0.0j if family in ORDINARY_FAMILIES else 300.0j
    yield 0.25, z_osc, 350  # multi-tile + oscillatory re-anchoring


@pytest.mark.parametrize("family", FAMILIES)
def test_cpu_recurrence_matches_pointwise(api, family):
    scalar = getattr(api, FAMILY_NAMES[family])
    seq_fn = getattr(api, f"{FAMILY_NAMES[family]}_all")
    rows = []
    for nu, z, length in _recurrence_specs(family):
        seq, st = seq_fn(nu, z, length, return_status=True)
        assert st == api.OK and seq.shape == (length,)
        for k in range(length):
            if length > 100 and k not in {0, 1, 63, 64, 127, 255, 256, 257, 299, 349}:
                continue
            pt, pt_st = scalar(float(nu + k), z, return_status=True)
            assert pt_st == api.OK
            err = abs(seq[k] - pt) / max(1e-12, abs(pt))
            assert err < 1e-12, (family, nu, z, k, seq[k], pt, err)
            rows.append((Case(nu, k, z, "recurrence"), seq[k], st))
    score("CPU recurrence parity", family, rows, full_range=True)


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


_cpu_ns = SimpleNamespace(
    __name__="test_cpu_ns",
    float64=_NP_API.float64,
    complex128=_NP_API.complex128,
    int32=_NP_API.int32,
    int64=_NP_API.int64,
    uint64=_NP_API.uint64,
    bool=_NP_API.bool,
    isdtype=_NP_API.isdtype,
    asarray=lambda x, dtype=None, device=None, copy=None: _CpuArray(
        _NP_API.asarray(_unwrap_cpu(x), dtype=dtype, copy=copy)
    ),
    empty=lambda shape, dtype=None, device=None: _CpuArray(_NP_API.empty(shape, dtype=dtype)),
    full=lambda shape, fill_value, dtype=None, device=None: _CpuArray(
        _NP_API.full(shape, fill_value, dtype=dtype)
    ),
    zeros=lambda shape, dtype=None, device=None: _CpuArray(_NP_API.zeros(shape, dtype=dtype)),
    broadcast_arrays=lambda *arrs: tuple(
        _CpuArray(a) for a in _NP_API.broadcast_arrays(*[_unwrap_cpu(x) for x in arrs])
    ),
    reshape=lambda x, shape: _CpuArray(_NP_API.reshape(_unwrap_cpu(x), shape)),
    astype=lambda x, dtype, copy=True: _CpuArray(_NP_API.astype(_unwrap_cpu(x), dtype, copy=copy)),
)


def test_cpu_array_api_dispatch(api):
    # Direct Python scalar contract including negative real orders
    assert api.jv(-3.3, 1.0 + 0.5j) == api.jv(-3.3, 1.0 + 0.5j, return_status=True)[0]
    assert np.isnan(api.jv(2.0**53, 1.0 + 0.5j))
    assert api.jv(2.0**53, 1.0 + 0.5j, return_status=True)[1] == api.OUT_OF_DOMAIN
    assert api.jv(True, 1.0 + 0j, return_status=True)[1] == api.OUT_OF_DOMAIN

    # NumPy 2-D broadcasting, scalar+array mixing, cut lips, bad orders
    nu = np.array([[3.3], [-3.5], [2.0**53]], dtype=np.float64)
    z = np.array(
        [[1.2 + 0.4j, complex(-2.0, 0.0), complex(-2.0, -0.0)]],
        dtype=np.complex128,
    )
    vals, st = api.jv(nu, z, return_status=True)
    assert isinstance(vals, np.ndarray) and vals.shape == (3, 3) and st.shape == (3, 3)
    assert np.array_equal(st[:2], np.zeros((2, 3), dtype=np.int32))
    assert np.array_equal(st[2], np.full(3, api.OUT_OF_DOMAIN, dtype=np.int32))
    assert np.isnan(vals[2]).all()
    assert vals[0, 1].imag * vals[0, 2].imag < 0.0

    # Sequence shapes, origin negative integer/non-integer, n_end=0, empty batches, MemoryError
    seq, seq_st = api.kv_all(-2.5, np.array([1.5 + 0.2j, 0.0 + 0j]), 6, return_status=True)
    assert seq.shape == (2, 6) and seq_st[0] == api.OK and seq_st[1] == api.SINGULAR
    assert np.isnan(seq[1]).all()
    zcross, zst = api.iv_all(-2.0, 0.0j, 5, return_status=True)
    assert zst == api.OK and np.array_equal(zcross, np.array([0j, 0j, 1 + 0j, 0j, 0j]))
    assert api.kv_all(0.3, np.array([0.0 + 0j]), 0, return_status=True)[1][0] == api.OK
    bad_seq, bad_st = api.jv_all(0.3, z[0], -1, return_status=True)
    assert bad_seq.shape == (3, 0) and np.all(bad_st == api.OUT_OF_DOMAIN)
    empty_out, empty_st = api.jv(0.3, np.empty(0, dtype=np.complex128), return_status=True)
    assert empty_out.shape == (0,) and empty_st.shape == (0,)
    with pytest.raises(MemoryError):
        api.jv_all(0.3, 1.0 + 0j, 2**62)

    # Custom Array-API CPU wrapper preserves namespace return type
    wrap_nu = _CpuArray(nu[:2])
    wrap_z = _CpuArray(z)
    wrap_val, wrap_st = api.jv(wrap_nu, wrap_z, return_status=True)
    assert isinstance(wrap_val, _CpuArray) and isinstance(wrap_st, _CpuArray)
    assert wrap_val.shape == (2, 3) and np.all(wrap_st._data == api.OK)
    assert np.array_equal(wrap_val._data, api.jv(nu[:2], z))


def _make_cuda_array_type(cuda):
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

        def to_host(self):
            return self._dev.copy_to_host()

    def _host(x):
        return x._dev.copy_to_host() if isinstance(x, CudaArray) else x

    cuda_ns = SimpleNamespace(
        __name__="test_cuda_ns",
        float64=_NP_API.float64,
        complex128=_NP_API.complex128,
        int32=_NP_API.int32,
        int64=_NP_API.int64,
        uint64=_NP_API.uint64,
        bool=_NP_API.bool,
        isdtype=_NP_API.isdtype,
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
    )
    return CudaArray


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
    return cuda, _make_cuda_array_type(cuda)


@pytest.fixture
def cuda_batch(gpu, api, family):
    cuda, cuda_array_cls = gpu
    single_fn = getattr(api, FAMILY_NAMES[family])
    seq_fn = getattr(api, f"{FAMILY_NAMES[family]}_all")

    def batch(cases, width=None):
        nu, z = inputs(cases)
        dnu = cuda_array_cls(cuda.to_device(nu))
        dz = cuda_array_cls(cuda.to_device(z))
        if width is None:
            vals_d, st_d = single_fn(dnu, dz, return_status=True)
        else:
            vals_d, st_d = seq_fn(dnu, dz, width, return_status=True)
        assert isinstance(vals_d, cuda_array_cls) and isinstance(st_d, cuda_array_cls)
        return vals_d.to_host(), st_d.to_host()

    return batch


@pytest.mark.parametrize("family", FAMILIES)
def test_cuda_gate(gpu, api, cuda_batch, family):
    cuda, cuda_array_cls = gpu
    batch = cuda_batch
    cases = (*COMMON, *lip_cases(family))
    # Mix valid and invalid rows in the same launch to check per-row status.
    values, statuses = batch((*cases, *REJECTED))
    score(
        "CUDA-MLIR",
        family,
        ((case, values[i], statuses[i]) for i, case in enumerate(cases)),
        check_lips=True,
    )
    for i, case in enumerate(REJECTED, len(cases)):
        reject(values[i], statuses[i], case.describe())

    # Verify return_status=False returns GPU array directly without status tuple.
    nu, z = inputs(REJECTED[:4])
    seq_fn = getattr(api, f"{FAMILY_NAMES[family]}_all")
    only_d = seq_fn(cuda_array_cls(cuda.to_device(nu)), cuda_array_cls(cuda.to_device(z)), 4)
    assert isinstance(only_d, cuda_array_cls)
    only_host = only_d.to_host()
    assert only_host.shape == (4, 4) and np.isnan(only_host).all()

    def one(nu_s, z_s, width):
        vals, sts = batch((Case(nu_s, 0, z_s, "single row"),), width)
        return vals[0], sts[0]

    score("CUDA-MLIR", family, sequence_rows(family, one))


@pytest.mark.parametrize("family", FAMILIES)
def test_cuda_negative_order_gate(cuda_batch, family):
    cases = tuple(negative_order_cases(family))
    values, statuses = cuda_batch(cases)
    rows = zip(cases, values, statuses, strict=True)
    score("CUDA-MLIR negative orders", family, rows, full_range=True)


@pytest.mark.parametrize("family", FAMILIES)
def test_cuda_full_range_gate(cuda_batch, family):
    cases = tuple(full_range_cases(family))
    values, statuses = cuda_batch(cases)
    rows = zip(cases, values, statuses, strict=True)
    score("CUDA-MLIR full range", family, rows, full_range=True)


@pytest.mark.parametrize("family", FAMILIES)
def test_cuda_full_range_sequences(cuda_batch, family):
    def one(nu, z, width):
        values, statuses = cuda_batch((Case(nu, 0, z, "single row"),), width)
        return values[0], statuses[0]

    rows = full_range_sequence_rows(family, one)
    score("CUDA-MLIR full range (sequence)", family, rows, full_range=True)


@pytest.mark.parametrize("family", FAMILIES)
def test_cuda_recurrence_matches_pointwise(gpu, api, family):
    cuda, cuda_array_cls = gpu
    seq_fn = getattr(api, f"{FAMILY_NAMES[family]}_all")
    cpu_scalar = getattr(api, FAMILY_NAMES[family])
    rows = []
    for nu, z, length in _recurrence_specs(family):
        dnu = cuda_array_cls(cuda.to_device(np.array([nu], dtype=np.float64)))
        dz = cuda_array_cls(cuda.to_device(np.array([z], dtype=np.complex128)))
        vals_d, st_d = seq_fn(dnu, dz, length, return_status=True)
        assert isinstance(vals_d, cuda_array_cls)
        seq = vals_d.to_host()[0]
        st = int(st_d.to_host()[0])
        assert st == api.OK and seq.shape == (length,)
        for k in range(length):
            if length > 100 and k not in {0, 1, 63, 64, 127, 255, 256, 257, 299, 349}:
                continue
            pt = cpu_scalar(float(nu + k), z)
            err = abs(seq[k] - pt) / max(1e-12, abs(pt))
            assert err < 1e-12, (family, nu, z, k, seq[k], pt, err)
            rows.append((Case(nu, k, z, "CUDA recurrence"), seq[k], st))
    score("CUDA-MLIR recurrence parity", family, rows, full_range=True)


def test_cuda_array_api_dispatch(gpu, api):
    cuda, cuda_array_cls = gpu
    nu_np = np.array([[0.3], [-3.5]], dtype=np.float64)
    z_np = np.array(
        [[1.2 + 0.4j, complex(-2.0, 0.0), complex(-2.0, -0.0)]],
        dtype=np.complex128,
    )

    out_gpu, st_gpu = api.jv(
        cuda_array_cls(cuda.to_device(nu_np)),
        cuda_array_cls(cuda.to_device(z_np)),
        return_status=True,
    )
    assert isinstance(out_gpu, cuda_array_cls) and isinstance(st_gpu, cuda_array_cls)
    assert out_gpu.device == "cuda:0" and out_gpu.shape == (2, 3)

    out_cpu, st_cpu = api.jv(nu_np, z_np, return_status=True)
    out_gpu_h = out_gpu.to_host()
    assert np.array_equal(st_gpu.to_host(), st_cpu)
    assert np.max(np.abs(out_gpu_h - out_cpu)) < 1e-14
    assert out_gpu_h[0, 1].imag * out_gpu_h[0, 2].imag < 0.0
    assert out_gpu_h[1, 1].imag * out_gpu_h[1, 2].imag < 0.0

    # Mixed scalar nu + CUDA array z and negative-order sequence crossing zero
    seq_gpu = api.jv_all(-2.3, cuda_array_cls(cuda.to_device(z_np[0])), 8)
    assert isinstance(seq_gpu, cuda_array_cls) and seq_gpu.shape == (3, 8)
    seq_cpu = api.jv_all(-2.3, z_np[0], 8)
    assert np.max(np.abs(seq_gpu.to_host() - seq_cpu)) < 1e-14

    # Out-of-domain order and negative n_end on CUDA
    bad_gpu, bad_st = api.jv(
        cuda_array_cls(cuda.to_device(np.array([2.0**53], dtype=np.float64))),
        1.0 + 0.5j,
        return_status=True,
    )
    assert bad_st.to_host()[0] == api.OUT_OF_DOMAIN
    assert np.isnan(bad_gpu.to_host()).all()
    assert api.jv_all(0.3, cuda_array_cls(cuda.to_device(z_np[0])), -1).shape == (3, 0)

    # Non-Array-API objects and mixed namespaces reject cleanly
    with pytest.raises(TypeError):
        api.jv(nu_np, cuda_array_cls(cuda.to_device(z_np)))
    with pytest.raises(TypeError):
        api.jv(cuda.to_device(nu_np), cuda.to_device(z_np))


def test_hankel_symmetry_axes_and_decay(api, gpu):
    cuda, cuda_array_cls = gpu

    # Bit-for-bit conjugate symmetry on the positive real axis (ignoring Im ±0)
    for nu in (0.0, 0.25, -0.35, -2.0, 3.5, 35.25):
        for x in (0.35, 2.0, 40.0):
            h1p = api.hankel1(nu, complex(x, 0.0))
            h1n = api.hankel1(nu, complex(x, -0.0))
            h2p = api.hankel2(nu, complex(x, 0.0))
            h2n = api.hankel2(nu, complex(x, -0.0))
            assert h1p == h1n == h2p.conjugate() == h2n.conjugate()
            assert abs(h1p.imag) > 0.0

    # Analytic continuity across the imaginary axis (no spurious K(∓iz) branch cut)
    for nu in (0.25, -1.3):
        assert abs(api.hankel1(nu, -1e-7 - 2.0j) - api.hankel1(nu, 1e-7 - 2.0j)) < 1e-5
        assert abs(api.hankel2(nu, -1e-7 + 2.0j) - api.hankel2(nu, 1e-7 + 2.0j)) < 1e-5

    im_cases = (
        ("H1", (Case(0.25, 0, -1.5 - 1.5j, "Q3"), Case(-1.3, 0, 1.5 - 1.5j, "Q4"))),
        ("H2", (Case(0.25, 0, -1.5 + 1.5j, "Q2"), Case(-1.3, 0, 1.5 + 1.5j, "Q1"))),
    )
    for fam, quad_cases in im_cases:
        fn = getattr(api, FAMILY_NAMES[fam])
        nu_a, z_a = inputs(quad_cases)
        score(
            f"CPU {fam} growing half-plane",
            fam,
            ((c, *fn(c.nu, c.z, return_status=True)) for c in quad_cases),
        )
        g_v, g_s = fn(
            cuda_array_cls(cuda.to_device(nu_a)),
            cuda_array_cls(cuda.to_device(z_a)),
            return_status=True,
        )
        score(
            f"CUDA {fam} growing half-plane",
            fam,
            zip(quad_cases, g_v.to_host(), g_s.to_host(), strict=True),
        )

    # Deep decaying half-plane where jv ± 1j*yv overflows completely (> exp(709))
    decay_h1 = (
        Case(0.25, 0, 0.375 + 730.0j, "deep decay H1"),
        Case(-2.3, 0, -5.0 + 720.0j, "deep decay neg H1"),
        Case(500.0, 0, 10.0 + 500.0j, "deep decay tp H1"),
    )
    decay_h2 = (
        Case(0.25, 0, 0.375 - 730.0j, "deep decay H2"),
        Case(-2.3, 0, -5.0 - 720.0j, "deep decay neg H2"),
        Case(500.0, 0, 10.0 - 500.0j, "deep decay tp H2"),
    )
    for fam, d_cases, z_seq in (
        ("H1", decay_h1, 0.375 + 720.0j),
        ("H2", decay_h2, 0.375 - 720.0j),
    ):
        fn = getattr(api, FAMILY_NAMES[fam])
        seq_fn = getattr(api, f"{FAMILY_NAMES[fam]}_all")
        nu_a, z_a = inputs(d_cases)
        score(
            f"CPU {fam} decay",
            fam,
            ((c, *fn(c.nu, c.z, return_status=True)) for c in d_cases),
            full_range=True,
        )
        g_v, g_s = fn(
            cuda_array_cls(cuda.to_device(nu_a)),
            cuda_array_cls(cuda.to_device(z_a)),
            return_status=True,
        )
        score(
            f"CUDA {fam} decay",
            fam,
            zip(d_cases, g_v.to_host(), g_s.to_host(), strict=True),
            full_range=True,
        )
        seq_c, st_c = seq_fn(0.25, z_seq, 16, return_status=True)
        assert st_c == api.OK
        seq_g, st_g = seq_fn(
            cuda_array_cls(cuda.to_device(np.array([0.25], dtype=np.float64))),
            cuda_array_cls(cuda.to_device(np.array([z_seq], dtype=np.complex128))),
            16,
            return_status=True,
        )
        assert st_g.to_host()[0] == api.OK
        assert np.max(np.abs(seq_c - seq_g.to_host()[0]) / np.abs(seq_c)) < 1e-13
        score(
            f"CUDA {fam} decay seq",
            fam,
            ((Case(0.25, k, z_seq, "decay seq"), seq_g.to_host()[0, k], 0) for k in range(16)),
            full_range=True,
        )
