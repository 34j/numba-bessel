import importlib.util
import os
import platform
import time
from collections import Counter
from importlib.metadata import version
from typing import Any, cast

import numpy as np
import pytest
from numba import njit

from tests._cases import (
    FAMILIES,
    Case,
    expected_lip_sign,
    fixed_cases,
    lip_cases,
    random_cases,
    rejected_cases,
)
from tests._flint_oracle import ORACLE_VERSION, compare

# Run the same fixed corpus and seed on both targets. The holdout is opt-in.
SWEEP = os.environ.get("NUMBA_BESSEL_SWEEP") == "1"
COMMON = (*fixed_cases(), *random_cases(72, 0xB355E1))
if SWEEP:
    COMMON += tuple(random_cases(2048, 0xBE55E1))
REJECTED = tuple(rejected_cases())


def inputs(cases):
    nu = np.array([c.nu for c in cases], dtype=np.float64)
    z = np.array([c.z for c in cases], dtype=np.complex128)
    return nu, z


def score(backend, family, rows, *, check_lips=False):
    counts = Counter()
    problems = []
    worst = (-1.0, "", "")
    for case, result, status in rows:
        where = case.describe()
        counts[case.label] += 1
        if status != 0 or not np.isfinite(result):
            problems.append(f"{where}: expected finite OK, got {result!r}, {status}")
            continue
        if case.z.real > 0 and case.z.imag == 0 and result.imag != 0:
            problems.append(f"{where}: positive axis imaginary component {result.imag}")
        if check_lips and case.label == "distinct lips":
            if result.imag * expected_lip_sign(family, case) <= 0:
                problems.append(f"{where}: wrong lip, got {result!r}")
        verdict, bound, detail = compare(
            family, case.nu, case.n, case.z, complex(result)
        )
        if verdict != "pass":
            problems.append(f"{where}: {verdict}; {detail}")
        if bound > worst[0]:
            worst = bound, where, detail
    header = f"{backend} {family}; {ORACLE_VERSION}; {dict(counts)}"
    print(f"{header}; worst upper error/budget={worst[0]:.5g}: {worst[1]}; {worst[2]}")
    assert not problems, f"{header}; {len(problems)} issues:\n" + "\n".join(problems)


def reject(value, status, where):
    assert status == 1, f"{where}: expected OUT_OF_DOMAIN, got {status} ({value!r})"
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
    ) == (0, 1, 2)
    return numba_bessel


def test_cpu_input_bits():
    cases = (*lip_cases("J"), *fixed_cases())
    nu, z = inputs(cases)
    actual = np.asarray([cpu_echo(a, b) for a, b in zip(nu, z, strict=True)])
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


@pytest.mark.parametrize("family", FAMILIES)
def test_cpu_sequence_gate(api, family):
    sequence = getattr(api, f"bessel{family.lower()}_all")

    @njit(fastmath=False)
    def run(nu, z, n_end):
        return sequence(nu, z, n_end)

    score("CPU (njit sequence)", family, sequence_rows(family, run))
    assert run.nopython_signatures
    for n_end in (-1, 0, 10):
        values, status = run(0.3, -1 + 0.25j, n_end)
        assert values.shape == (0,)
        reject(values, status, f"n_end={n_end}")
    values, status = run(0.3, 0j, 9)
    assert values.shape == (9,)
    reject(values, status, "origin, n_end=9")


def sequence_rows(family, run):
    lips = tuple(lip_cases(family))
    for length, case in zip((1, 2, 8, 9), (lips[i] for i in (0, 5, 2, 7)), strict=True):
        values, status = run(case.nu, case.z, length)
        assert values.shape == (length,) and values.dtype == np.complex128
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
    np.testing.assert_array_equal(
        actual.copy_to_host().view("uint64"), expected.view("uint64")
    )
    device = cuda.get_current_device()
    print(
        f"CUDA-MLIR {version('numba-cuda-mlir')}: {device}, "
        f"compute capability {device.compute_capability}"
    )
    return cuda


@pytest.mark.parametrize("family", FAMILIES)
def test_cuda_gate(gpu, api, family):
    cuda = gpu
    code = getattr(api, family)

    def batch(cases, width):
        nu, z = inputs(cases)
        dest = cuda.device_array((len(cases), width), dtype=np.complex128)
        st = cuda.device_array(len(cases), dtype=np.int32)
        dnu, dz = cuda.to_device(nu), cuda.to_device(z)
        start = time.perf_counter()
        api.bessel_cuda[(len(cases) + 63) // 64, 64](code, dnu, dz, dest, st)
        cuda.synchronize()
        elapsed = time.perf_counter() - start
        print(
            f"CUDA-MLIR {family}: rows={len(cases)} cols={width}, "
            f"launch/sync wall time (may include JIT) {elapsed:.4g}s"
        )
        return dest.copy_to_host(), st.copy_to_host()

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
    for width in (0, 10):
        _, statuses = batch(cases[:1], width)
        assert statuses[0] == 1, f"expected OUT_OF_DOMAIN for GPU width {width}"
