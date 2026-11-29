"""Opt-in strict gate: ``uv run --no-sync pytest tests/full_range_gate.py``.

Set NUMBA_BESSEL_REQUIRE_GPU=1 to require a real CUDA-MLIR run.
The file intentionally does not match normal pytest discovery.
"""

import math
import random
from itertools import groupby
from operator import attrgetter

import numpy as np
import pytest
from numba import njit

from numba_bessel import NUMERICAL_FAILURE, OK, RANGE_ERROR
from tests._cases import FAMILIES, Case
from tests._flint_oracle import output_kind
from tests.test_main import reject, score

pytest_plugins = ("tests.test_main",)


def native_shift_cases(family):
    # Above shift**2, the fixed-order oscillatory limit is well-conditioned
    # even at uint64 max. These are regular, nonzero results, not range exits.
    r = 2.0**200
    z = complex(r) if family in {"J", "Y"} else complex(0, r)
    for shift in (4096, 4097, 2**53, 2**53 + 1, 2**63 - 1, 2**63, 2**64 - 1):
        yield Case(0.5, shift, z, "native shift / oscillatory argument")


def turning_angle_cases(family):
    # J/Y turn near the real axis; rotate to the imaginary axis for I/K.
    z = 256 + 64j if family in {"J", "Y"} else 64 + 256j
    yield Case(0.3, 256, z, "off-axis turning angle")
    yield Case(0.3, 1153, 600 + 140j, "conditioned angular fallback")
    if family == "J":
        # A surviving rejection from the documented seed-942817 narrow sweep.
        z = 1042.3011624700773 - 3.788724177948424j
        yield Case(0.42798561920382516, 1024, z, "seeded wedge")


def seams_and_turning_cases(family):
    # Straddle Region 2/3, 3/4, 3/5, and 5A/5B seams across quadrants and cut lips.
    seam_specs = (
        (0, 2.5),
        (10, 2.51),
        (27, 2.5),
        (27, 2.51),
        (15, 119.9),
        (15, 120.1),
        (27, 120.1),
        (28, 119.9),
        (27, 28.5),
        (28, 28.5),
        (30, 59.5),
        (30, 61.5),
        (100, 198.0),
        (100, 202.0),
    )
    for n, mag in seam_specs:
        for z in (
            complex(mag, 0.0),
            complex(mag * 0.7, mag * 0.7),
            complex(0.0, mag),
            complex(-mag, 0.0),
            complex(-mag, -0.0),
        ):
            yield Case(0.3, n, z, "region seam")

    # Airy/Debye |W_tp| == 24 seam at n = 512.
    for zr, zi in ((449.25, 0.5), (445.25, 0.5), (577.25, 0.5), (583.25, 0.5)):
        z = complex(zr, zi) if family in {"J", "Y"} else complex(zi, zr)
        yield Case(0.25, 512, z, "airy-debye seam")

    # Turning points and arbitrary angles for moderate and large orders.
    for n in (28, 30, 100, 1000):
        a = n + 0.25
        a13 = a ** (1.0 / 3.0)
        pts = (
            complex(a, 0.0),
            complex(a - a13, 0.0),
            complex(a + a13, 0.0),
            complex(a * 0.85, a * 0.5),
            complex(a * 0.85, -a * 0.5),
            complex(-a, 0.0),
            complex(-a, -0.0),
        )
        for z0 in pts:
            if family in {"J", "Y"}:
                z = z0
            elif not z0.imag and z0.real > 0.0:
                z = complex(0.0, z0.real)
            else:
                z = complex(0.5 if not z0.imag else z0.imag, z0.real)
            yield Case(0.25, n, z, f"turning point n={n}")

    # Higher-order turning/oscillatory cases decidable in FLINT.
    if family in {"J", "Y"}:
        a = 5000.25
        a13 = a ** (1.0 / 3.0)
        for x in (a, a - a13, a + a13):
            yield Case(0.25, 5000, complex(x, 0.0), "turning point n=5000")
        for lip in (0.0, -0.0):
            yield Case(0.25, 5000, complex(-a, lip), "turning point cut n=5000")
    elif family == "K":
        yield Case(0.25, 5000, 5.0 + 5000.25j, "turning point n=5000")

    large_pairs = {
        "J": (
            (0.3, 100, 5000.0 + 0j),
            (0.0, 1000, 1e6 + 0j),
            (0.25, 10**5, 1e7 + 0j),
            (0.5, 10**9, 2.0**100 + 0j),
            (0.25, 2**53 + 1, 2.0**100 + 0j),
        ),
        "Y": (
            (0.3, 100, 5000.0 + 0j),
            (0.0, 1000, 1e6 + 0j),
            (0.25, 10**5, 1e7 + 0j),
            (0.5, 10**9, 2.0**100 + 0j),
            (0.25, 2**53 + 1, 2.0**100 + 0j),
        ),
        "K": (
            (0.0, 100, 200.0 + 200j),
            (0.25, 10**5, 5.0 + 1e7j),
        ),
        "I": ((0.0, 100, 200.0 + 200j),),
    }
    for nu, n, z in large_pairs[family]:
        yield Case(nu, n, z, "large order / large argument")


def range_boundary_cases(family):
    tiny = math.ulp(0.0)
    if family == "K":
        yield Case(0.0, 0, complex(tiny), "tiny representable K_0")
        yield Case(0.9, 0, complex(tiny), "tiny representable K_0.9")
        yield Case(0.0, 2, complex(1e-153), "large representable K_2")
        yield Case(0.0, 2, complex(1e-155), "overflow K_2")
    elif family == "I":
        yield Case(0.5, 0, complex(tiny), "tiny representable I_0.5")
    elif family == "J":
        yield Case(0.0, 1, complex(tiny), "complete nonzero underflow J_1")
    elif family == "Y":
        yield Case(0.0, 5000, complex(1e-300), "overflow Y_5000")


def stratified_six_regime_cases(family):
    rng = random.Random(20261127 + FAMILIES.index(family))
    for i in range(20):
        nu = rng.random()
        lip = rng.choice((-1.0, 1.0))

        # Region 2: 0 < r <= 2.5, n <= 27
        r = 2.0 ** rng.uniform(-500.0, math.log2(2.5))
        ang = rng.uniform(-math.pi, math.pi)
        z = complex(r * math.cos(ang), r * math.sin(ang)) if i % 4 else complex(-r, lip * 0.0)
        yield Case(nu, rng.randint(0, 27), z, "stratified R2")

        # Region 3: 2.5 < rho <= 120, n <= 27
        r = rng.uniform(2.51, 120.0)
        ang = rng.uniform(-math.pi, math.pi)
        z = complex(r * math.cos(ang), r * math.sin(ang)) if i % 4 else complex(-r, lip * 0.0)
        yield Case(nu, rng.randint(0, 27), z, "stratified R3")

        # Region 4: 120 < rho <= 1e5, n <= 27
        r = 10.0 ** rng.uniform(math.log10(120.1), 5.0)
        ang = rng.uniform(-math.pi, math.pi)
        if i % 4 == 0:
            z = complex(-r, lip * 0.0)
        elif family in {"J", "Y"}:
            z = complex(rng.choice((-1.0, 1.0)) * r, rng.uniform(-500.0, 500.0))
        else:
            z = complex(rng.uniform(-500.0, 500.0), rng.choice((-1.0, 1.0)) * r)
        yield Case(nu, rng.randint(0, 27), z, "stratified R4")

        # Region 5A: n >= 28, r > 2 * alpha
        n = rng.randint(28, 2000)
        alpha = n + nu
        r = rng.uniform(2.05 * alpha, 10.0 * alpha)
        ang = rng.uniform(-math.pi, math.pi)
        if family in {"J", "Y"}:
            z = complex(
                rng.choice((-1.0, 1.0)) * max(abs(r * math.cos(ang)), 2.05 * alpha),
                rng.uniform(-400.0, 400.0),
            )
        else:
            z = complex(rng.uniform(-400.0, 400.0), rng.choice((-1.0, 1.0)) * r)
        yield Case(nu, n, z, "stratified R5A")

        # Region 5B-i: near turning circle (|W_tp| < 24)
        n = rng.randint(28, 1000)
        alpha = n + nu
        dtp = rng.uniform(-3.0, 3.0) * (alpha ** (1.0 / 3.0))
        tr = rng.uniform(0.0, 3.0) * rng.choice((-1.0, 1.0))
        mag = (alpha + dtp) * rng.choice((-1.0, 1.0))
        z = complex(mag, tr) if family in {"J", "Y"} else complex(tr, mag)
        yield Case(nu, n, z, "stratified R5Bi")

        # Region 5B-ii: |W_tp| >= 24 inside r <= 2 * alpha
        n = rng.randint(28, 500)
        alpha = n + nu
        zx = alpha * rng.uniform(0.4, 1.5) * rng.choice((-1.0, 1.0))
        zy = alpha * rng.uniform(0.3, 1.0) * rng.choice((-1.0, 1.0))
        z = complex(zx, zy) if family in {"J", "Y"} else complex(zy, zx)
        yield Case(nu, n, z, "stratified R5Bii")


def checked_cases(corpus, family):
    for c in corpus(family):
        assert output_kind(family, c.nu, c.n, c.z) != "undecided", c.describe()
        yield c


def regular_cases(corpus, family):
    for c in corpus(family):
        assert output_kind(family, c.nu, c.n, c.z) == "finite", c.describe()
        yield c


def native_shift(n):
    # Exercise the two native specializations explicitly; keep the original
    # Python integer in Case so FLINT receives it without overflow or rounding.
    return np.uint64(n) if n >= 2**63 else np.int64(n)


EXPLICIT_CORPORA = (
    (native_shift_cases, "native-shifts", True),
    (turning_angle_cases, "turning-angles", True),
    (seams_and_turning_cases, "seams-and-turning", False),
    (range_boundary_cases, "range-boundaries", False),
    (stratified_six_regime_cases, "stratified-6-regime", False),
)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize(
    ("corpus", "require_finite"),
    [(c, req) for c, _, req in EXPLICIT_CORPORA],
    ids=[name for _, name, _ in EXPLICIT_CORPORA],
)
def test_cpu_explicit_full_range_gate(api, family, corpus, require_finite):
    scalar = getattr(api, f"bessel{family.lower()}")

    @njit(fastmath=False)
    def run(nu, z, shift):
        return scalar(nu, z, shift, return_status=True)

    source = regular_cases(corpus, family) if require_finite else checked_cases(corpus, family)
    rows = ((c, *run(c.nu, c.z, native_shift(c.n))) for c in source)
    score("CPU explicit full range", family, rows, full_range=True)
    assert run.nopython_signatures


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize(
    ("corpus", "require_finite"),
    [(c, req) for c, _, req in EXPLICIT_CORPORA],
    ids=[name for _, name, _ in EXPLICIT_CORPORA],
)
def test_cuda_explicit_full_range_gate(cuda_batch, family, corpus, require_finite):
    source = regular_cases(corpus, family) if require_finite else checked_cases(corpus, family)
    grouped = sorted(source, key=attrgetter("n"))

    def rows():
        for first_n, group in groupby(grouped, key=attrgetter("n")):
            cases = tuple(group)
            values, statuses = cuda_batch(cases, 1, first=native_shift(first_n))
            for c, (val,), st in zip(cases, values, statuses, strict=True):
                yield c, val, st

    score("CUDA-MLIR explicit full range", family, rows(), full_range=True)


def test_long_sequence_beyond_former_cap(api, gpu):
    nu, z, length = 0.3, 5000.0 + 0j, 5000

    @njit(fastmath=False)
    def run(nu_in, z_in, n_end):
        return api.besselj_all(nu_in, z_in, n_end, return_status=True)

    cpu_vals, cpu_status = run(nu, z, length)
    assert cpu_status == OK
    assert cpu_vals.shape == (length,)
    assert np.isfinite(cpu_vals).all()

    cuda = gpu
    nu_d = cuda.to_device(np.array([nu], dtype=np.float64))
    z_d = cuda.to_device(np.array([z], dtype=np.complex128))
    dest_d, st_d = api.besselj_all(nu_d, z_d, length, first=0, return_status=True)
    vals_only_d = api.besselj_all(nu_d, z_d, length)
    cuda.synchronize()
    cuda_vals = dest_d.copy_to_host()[0]
    cuda_status = int(st_d.copy_to_host()[0])
    assert cuda_status == OK
    assert np.array_equal(vals_only_d.copy_to_host()[0], cuda_vals)
    assert np.isfinite(cuda_vals).all()
    assert np.max(np.abs(cpu_vals - cuda_vals)) < 1e-14

    sampled = (0, 1, 8, 9, 27, 28, 100, 1000, 4096, 4097, 4950, 4999)
    score(
        "CPU long sequence",
        "J",
        ((Case(nu, idx, z, "long seq"), cpu_vals[idx], cpu_status) for idx in sampled),
        full_range=True,
    )
    score(
        "CUDA-MLIR long sequence",
        "J",
        ((Case(nu, idx, z, "long seq"), cuda_vals[idx], cuda_status) for idx in sampled),
        full_range=True,
    )


@pytest.mark.parametrize("family", FAMILIES)
def test_cuda_extreme_range_and_underflow_contracts(api, cuda_batch, family):
    u64_max = 2**64 - 1
    tiny = math.ulp(0.0)
    per_family = {
        "K": (
            (0.0, 2, complex(1e-155), RANGE_ERROR),
            (0.3, u64_max, complex(100.0), RANGE_ERROR),
        ),
        "Y": ((0.0, 5000, complex(1e-300), RANGE_ERROR),),
        "I": (
            (0.3, u64_max, complex(1e300), RANGE_ERROR),
            (0.3, u64_max, complex(100.0), NUMERICAL_FAILURE),
        ),
        "J": ((0.0, 1, complex(tiny), NUMERICAL_FAILURE),),
    }
    fn = getattr(api, f"bessel{family.lower()}")
    for nu, n, z, expected_status in per_family[family]:
        n_arg = native_shift(n)
        cpu_val, cpu_st = fn(nu, z, n_arg, return_status=True)
        reject(cpu_val, cpu_st, f"CPU {family} n={n} z={z}", expected=(expected_status,))
        cpu_only = fn(nu, z, n_arg)
        assert np.isnan(cpu_only.real) and np.isnan(cpu_only.imag)
        vals, sts = cuda_batch((Case(nu, n, z, "contract"),), 1, first=n_arg)
        reject(vals[0], sts[0], f"CUDA {family} n={n} z={z}", expected=(expected_status,))


def test_large_order_turning_wronskians(api, gpu):
    cases = (
        (0.25, 10**5, 100000.25 + 0j, 5.0 + 100000.25j),
        (0.25, 10**5, 100000.25 + 5j, 5.0 + 100000.25j),
        (0.0, 2**53 + 1, complex(2.0**54), None),
    )
    # CPU check
    for nu, n, z_jy, z_ik in cases:
        n0 = native_shift(n)
        n1 = native_shift(n + 1)
        ja, s1 = api.besselj(nu, z_jy, n0, return_status=True)
        jb, s2 = api.besselj(nu, z_jy, n1, return_status=True)
        ya, s3 = api.bessely(nu, z_jy, n0, return_status=True)
        yb, s4 = api.bessely(nu, z_jy, n1, return_status=True)
        assert (s1, s2, s3, s4) == (OK, OK, OK, OK)
        w = ja * yb - jb * ya
        exp = -2.0 / (math.pi * z_jy)
        assert abs(w - exp) <= 1e-13 * abs(exp)
        if z_ik is not None:
            ia, s5 = api.besseli(nu, z_ik, n0, return_status=True)
            ib, s6 = api.besseli(nu, z_ik, n1, return_status=True)
            ka, s7 = api.besselk(nu, z_ik, n0, return_status=True)
            kb, s8 = api.besselk(nu, z_ik, n1, return_status=True)
            assert (s5, s6, s7, s8) == (OK, OK, OK, OK)
            wik = ia * kb + ib * ka
            eik = 1.0 / z_ik
            assert abs(wik - eik) <= 1e-13 * abs(eik)

    # CUDA check with 2-column sequence launch
    cuda = gpu
    for nu, n, z_jy, z_ik in cases:
        nu_d = cuda.to_device(np.array([nu], dtype=np.float64))
        z_d = cuda.to_device(np.array([z_jy], dtype=np.complex128))
        first = native_shift(n)
        out_j, st_j = api.besselj_all(nu_d, z_d, 2, first=first, return_status=True)
        assert st_j.copy_to_host()[0] == OK
        out_y, st_y = api.bessely_all(nu_d, z_d, 2, first=first, return_status=True)
        assert st_y.copy_to_host()[0] == OK
        jv = out_j.copy_to_host()[0]
        yv = out_y.copy_to_host()[0]
        w = jv[0] * yv[1] - jv[1] * yv[0]
        exp = -2.0 / (math.pi * z_jy)
        assert abs(w - exp) <= 1e-13 * abs(exp)
        if z_ik is not None:
            zik_d = cuda.to_device(np.array([z_ik], dtype=np.complex128))
            out_i, st_i = api.besseli_all(nu_d, zik_d, 2, first=first, return_status=True)
            assert st_i.copy_to_host()[0] == OK
            out_k, st_k = api.besselk_all(nu_d, zik_d, 2, first=first, return_status=True)
            assert st_k.copy_to_host()[0] == OK
            iv = out_i.copy_to_host()[0]
            kv = out_k.copy_to_host()[0]
            wik = iv[0] * kv[1] + iv[1] * kv[0]
            eik = 1.0 / z_ik
            assert abs(wik - eik) <= 1e-13 * abs(eik)
