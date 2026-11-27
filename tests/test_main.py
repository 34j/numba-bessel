import importlib.util
import os
import platform
import time
from collections import Counter
from importlib.metadata import version
from itertools import groupby, starmap
from operator import attrgetter
from typing import Any, cast

import numpy as np
import pytest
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
        return scalar(nu, z, n)

    def rows():
        for case in (*COMMON, *lip_cases(family)):
            value, status = run(case.nu, case.z, case.n)
            yield case, value, status

    backend = f"CPU ({platform.machine()}, Numba {version('numba')}, njit scalar)"
    score(backend, family, rows(), check_lips=True)
    assert run.nopython_signatures
    for case in REJECTED:
        reject(*run(case.nu, case.z, case.n), case.describe())
    reject(*run(0.3, 1 + 0.5j, 1.5), "noninteger shift")


@pytest.mark.parametrize("family", FAMILIES)
def test_cpu_full_range_gate(api, family):
    scalar = getattr(api, f"bessel{family.lower()}")

    @njit(fastmath=False)
    def run(nu, z, n):
        return scalar(nu, z, n)

    rows = ((c, *run(c.nu, c.z, c.n)) for c in full_range_cases(family))
    score("CPU full range (njit scalar)", family, rows, full_range=True)
    assert run.nopython_signatures


@pytest.mark.parametrize("family", FAMILIES)
def test_cpu_sequence_gate(api, family):
    sequence = getattr(api, f"bessel{family.lower()}_all")

    @njit(fastmath=False)
    def run(nu, z, n_end):
        return sequence(nu, z, n_end)

    score("CPU (njit sequence)", family, sequence_rows(family, run))
    assert run.nopython_signatures
    for invalid_length in (-1, 1.5):
        values, status = run(0.3, -1 + 0.25j, invalid_length)
        assert values.shape == (0,)
        reject(values, status, f"n_end={invalid_length}")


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
        return sequence(nu, z, length)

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
    code = getattr(api, family)

    def batch(cases, width, first=None):
        nu, z = inputs(cases)
        dest = cuda.device_array((len(cases), width), dtype=np.complex128)
        st = cuda.device_array(len(cases), dtype=np.int32)
        dnu, dz = cuda.to_device(nu), cuda.to_device(z)
        start = time.perf_counter()
        launch = api.bessel_cuda[(len(cases) + 63) // 64, 64]
        if first is None:
            launch(code, dnu, dz, dest, st)
        else:
            launch(code, dnu, dz, dest, st, first)
        cuda.synchronize()
        time.perf_counter() - start
        return dest.copy_to_host(), st.copy_to_host()

    return batch


@pytest.mark.parametrize("family", FAMILIES)
def test_cuda_gate(cuda_batch, family):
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

    def one(nu, z, width):
        values, statuses = batch((Case(nu, 0, z, "single row"),), width)
        return values[0], statuses[0]

    score("CUDA-MLIR", family, sequence_rows(family, one))


@pytest.mark.parametrize("family", FAMILIES)
def test_cuda_full_range_gate(cuda_batch, family):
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


@pytest.mark.parametrize("family", FAMILIES)
def test_cuda_full_range_sequences(cuda_batch, family):
    def one(nu, z, width):
        values, statuses = cuda_batch((Case(nu, 0, z, "single row"),), width, first=0)
        return values[0], statuses[0]

    rows = full_range_sequence_rows(family, one)
    score("CUDA-MLIR full range (sequence)", family, rows, full_range=True)
