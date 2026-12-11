"""Opt-in strict gate: ``uv run --no-sync pytest tests/full_range_gate.py``.

Set NUMBA_BESSEL_REQUIRE_GPU=1 to require a real CUDA-MLIR run.
The file intentionally does not match normal pytest discovery.
"""

import math
import random

import numpy as np
import pytest
from numba import njit

from numba_bessel import NUMERICAL_FAILURE, OK, RANGE_ERROR
from tests._cases import FAMILIES, FAMILY_NAMES, ORDINARY_FAMILIES, Case
from tests._flint_oracle import output_kind
from tests.test_main import reject, score

pytest_plugins = ("tests.test_main",)


def large_order_cases(family):
    # Above order**2, the fixed-order oscillatory limit is well-conditioned
    # even near 2^53. These are regular, nonzero results, not range exits.
    r = 2.0**200
    z = complex(r) if family in ORDINARY_FAMILIES else complex(0, r)
    for nu in (
        4096.5,
        -4096.5,
        float(2**52 + 1),
        -float(2**52 + 1),
        float(2**53 - 1),
        -float(2**53 - 1),
    ):
        yield Case(nu, 0, z, "large real / oscillatory argument")


def turning_angle_cases(family):
    # Ordinary families turn near the real axis; rotate to the imaginary axis for I/K.
    z = 256 + 64j if family in ORDINARY_FAMILIES else 64 + 256j
    yield Case(256.3, 0, z, "off-axis turning angle")
    yield Case(-256.3, 0, z, "negative off-axis turning angle")
    yield Case(1153.3, 0, 600 + 140j, "conditioned angular fallback")
    if family == "J":
        # A surviving rejection from the documented seed-942817 narrow sweep.
        z = 1042.3011624700773 - 3.788724177948424j
        yield Case(1024.0 + 0.42798561920382516, 0, z, "seeded wedge")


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
        nu = float(n) + 0.25
        for z in (
            complex(mag, 0.0),
            complex(mag * 0.7, mag * 0.7),
            complex(0.0, mag),
            complex(-mag, 0.0),
            complex(-mag, -0.0),
        ):
            yield Case(nu, 0, z, "region seam")

    # Airy/Debye |W_tp| == 24 seam at nu = 512.25.
    for zr, zi in ((449.25, 0.5), (445.25, 0.5), (577.25, 0.5), (583.25, 0.5)):
        z = complex(zr, zi) if family in ORDINARY_FAMILIES else complex(zi, zr)
        yield Case(512.25, 0, z, "airy-debye seam")

    # Turning points and arbitrary angles for moderate and large orders (positive & negative).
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
            if family in ORDINARY_FAMILIES:
                z = z0
            elif not z0.imag and z0.real > 0.0:
                z = complex(0.0, z0.real)
            else:
                z = complex(0.5 if not z0.imag else z0.imag, z0.real)
            yield Case(a, 0, z, f"turning point n={n}")
        if n in {28, 100}:
            yield Case(
                -a, 0, pts[0] if family in ORDINARY_FAMILIES else 5.0 + 1j * a, f"neg tp -{n}"
            )

    # Higher-order turning/oscillatory cases decidable in FLINT.
    if family in ORDINARY_FAMILIES:
        a = 5000.25
        a13 = a ** (1.0 / 3.0)
        for x in (a, a - a13, a + a13):
            yield Case(a, 0, complex(x, 0.0), "turning point n=5000")
        for lip in (0.0, -0.0):
            yield Case(a, 0, complex(-a, lip), "turning point cut n=5000")
    elif family == "K":
        yield Case(5000.25, 0, 5.0 + 5000.25j, "turning point n=5000")

    large_pairs = {
        "J": (
            (100.25, 5000.0 + 0j),
            (1000.0, 1e6 + 0j),
            (10**5 + 0.25, 1e7 + 0j),
            (10**9 + 0.5, 2.0**100 + 0j),
            (float(2**52 + 1), 2.0**100 + 0j),
            (-float(2**52 + 1), 2.0**100 + 0j),
        ),
        "Y": (
            (100.25, 5000.0 + 0j),
            (1000.0, 1e6 + 0j),
            (10**5 + 0.25, 1e7 + 0j),
            (10**9 + 0.5, 2.0**100 + 0j),
            (float(2**52 + 1), 2.0**100 + 0j),
            (-float(2**52 + 1), 2.0**100 + 0j),
        ),
        "H1": (
            (100.25, 5000.0 + 0j),
            (1000.0, 1e6 + 0j),
            (10**5 + 0.25, 1e7 + 0j),
            (10**9 + 0.5, 2.0**100 + 0j),
            (float(2**52 + 1), 2.0**100 + 0j),
            (-float(2**52 + 1), 2.0**100 + 0j),
            (100.25, 10.0 + 500.0j),
        ),
        "H2": (
            (100.25, 5000.0 + 0j),
            (1000.0, 1e6 + 0j),
            (10**5 + 0.25, 1e7 + 0j),
            (10**9 + 0.5, 2.0**100 + 0j),
            (float(2**52 + 1), 2.0**100 + 0j),
            (-float(2**52 + 1), 2.0**100 + 0j),
            (100.25, 10.0 - 500.0j),
        ),
        "K": (
            (100.0, 200.0 + 200j),
            (10**5 + 0.25, 5.0 + 1e7j),
            (-(10**5 + 0.25), 5.0 + 1e7j),
        ),
        "I": ((100.0, 200.0 + 200j),),
    }
    for nu, z in large_pairs[family]:
        yield Case(nu, 0, z, "large order / large argument")


def range_boundary_cases(family):
    tiny = math.ulp(0.0)
    if family == "K":
        yield Case(0.0, 0, complex(tiny), "tiny representable K_0")
        yield Case(0.9, 0, complex(tiny), "tiny representable K_0.9")
        yield Case(-0.9, 0, complex(tiny), "tiny representable K_-0.9")
        yield Case(2.0, 0, complex(1e-153), "large representable K_2")
        yield Case(2.0, 0, complex(1e-155), "overflow K_2")
    elif family == "I":
        yield Case(0.5, 0, complex(tiny), "tiny representable I_0.5")
    elif family == "J":
        yield Case(1.0, 0, complex(tiny), "complete nonzero underflow J_1")
        yield Case(-1.0, 0, complex(tiny), "complete nonzero underflow J_-1")
    elif family == "Y":
        yield Case(5000.0, 0, complex(1e-300), "overflow Y_5000")
    elif family == "H1":
        yield Case(0.5, 0, complex(0.375, 730.0), "decaying subnormal H1")
        yield Case(0.5, 0, complex(0.375, 750.0), "decaying underflow H1")
        yield Case(0.5, 0, complex(0.375, -730.0), "growing overflow H1")
        yield Case(5000.0, 0, complex(1e-300), "pole overflow H1")
    elif family == "H2":
        yield Case(0.5, 0, complex(0.375, -730.0), "decaying subnormal H2")
        yield Case(0.5, 0, complex(0.375, -750.0), "decaying underflow H2")
        yield Case(0.5, 0, complex(0.375, 730.0), "growing overflow H2")
        yield Case(5000.0, 0, complex(1e-300), "pole overflow H2")


def stratified_six_regime_cases(family):
    rng = random.Random(20261127 + FAMILIES.index(family))
    for i in range(20):
        nu_f = rng.random()
        lip = rng.choice((-1.0, 1.0))

        # Region 2: 0 < r <= 2.5, n <= 27
        r = 2.0 ** rng.uniform(-500.0, math.log2(2.5))
        ang = rng.uniform(-math.pi, math.pi)
        z = complex(r * math.cos(ang), r * math.sin(ang)) if i % 4 else complex(-r, lip * 0.0)
        yield Case(float(rng.randint(-27, 27)) + nu_f, 0, z, "stratified R2")

        # Region 3: 2.5 < rho <= 120, n <= 27
        r = rng.uniform(2.51, 120.0)
        ang = rng.uniform(-math.pi, math.pi)
        z = complex(r * math.cos(ang), r * math.sin(ang)) if i % 4 else complex(-r, lip * 0.0)
        yield Case(float(rng.randint(-27, 27)) + nu_f, 0, z, "stratified R3")

        # Region 4: 120 < rho <= 1e5, n <= 27
        r = 10.0 ** rng.uniform(math.log10(120.1), 5.0)
        ang = rng.uniform(-math.pi, math.pi)
        if i % 4 == 0:
            z = complex(-r, lip * 0.0)
        elif family in ORDINARY_FAMILIES:
            z = complex(rng.choice((-1.0, 1.0)) * r, rng.uniform(-500.0, 500.0))
        else:
            z = complex(rng.uniform(-500.0, 500.0), rng.choice((-1.0, 1.0)) * r)
        yield Case(float(rng.randint(-27, 27)) + nu_f, 0, z, "stratified R4")

        # Region 5A: |n| >= 28, r > 2 * alpha
        n = rng.randint(28, 2000)
        alpha = n + nu_f
        r = rng.uniform(2.05 * alpha, 10.0 * alpha)
        ang = rng.uniform(-math.pi, math.pi)
        if family in ORDINARY_FAMILIES:
            z = complex(
                rng.choice((-1.0, 1.0)) * max(abs(r * math.cos(ang)), 2.05 * alpha),
                rng.uniform(-400.0, 400.0),
            )
        else:
            z = complex(rng.uniform(-400.0, 400.0), rng.choice((-1.0, 1.0)) * r)
        yield Case(-alpha if i % 5 == 0 else alpha, 0, z, "stratified R5A")

        # Region 5B-i: near turning circle (|W_tp| < 24)
        n = rng.randint(28, 1000)
        alpha = n + nu_f
        dtp = rng.uniform(-3.0, 3.0) * (alpha ** (1.0 / 3.0))
        tr = rng.uniform(0.0, 3.0) * rng.choice((-1.0, 1.0))
        mag = (alpha + dtp) * rng.choice((-1.0, 1.0))
        z = complex(mag, tr) if family in ORDINARY_FAMILIES else complex(tr, mag)
        yield Case(-alpha if i % 5 == 0 else alpha, 0, z, "stratified R5Bi")

        # Region 5B-ii: |W_tp| >= 24 inside r <= 2 * alpha
        n = rng.randint(28, 500)
        alpha = n + nu_f
        zx = alpha * rng.uniform(0.4, 1.5) * rng.choice((-1.0, 1.0))
        zy = alpha * rng.uniform(0.3, 1.0) * rng.choice((-1.0, 1.0))
        z = complex(zx, zy) if family in ORDINARY_FAMILIES else complex(zy, zx)
        yield Case(alpha, 0, z, "stratified R5Bii")


def checked_cases(corpus, family):
    for c in corpus(family):
        assert output_kind(family, c.nu, c.n, c.z) != "undecided", c.describe()
        yield c


def regular_cases(corpus, family):
    for c in corpus(family):
        assert output_kind(family, c.nu, c.n, c.z) == "finite", c.describe()
        yield c


EXPLICIT_CORPORA = (
    (large_order_cases, "large-orders", True),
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
    scalar = getattr(api, FAMILY_NAMES[family])

    @njit(fastmath=False)
    def run(nu, z):
        return scalar(nu, z, return_status=True)

    source = regular_cases(corpus, family) if require_finite else checked_cases(corpus, family)
    rows = ((c, *run(c.nu, c.z)) for c in source)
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
    cases = tuple(source)
    values, statuses = cuda_batch(cases)
    rows = zip(cases, values, statuses, strict=True)
    score("CUDA-MLIR explicit full range", family, rows, full_range=True)


@pytest.mark.parametrize("family", FAMILIES)
def test_long_sequence_beyond_former_cap(api, gpu, family):
    nu, length = 0.3, 5000
    z = 5000.0 + 0j if family in ORDINARY_FAMILIES else 5000.0j
    seq_fn = getattr(api, f"{FAMILY_NAMES[family]}_all")

    @njit(fastmath=False)
    def run(nu_in, z_in, n_end):
        return seq_fn(nu_in, z_in, n_end, return_status=True)

    cpu_vals, cpu_status = run(nu, z, length)
    assert cpu_status == OK
    assert cpu_vals.shape == (length,)
    assert np.isfinite(cpu_vals).all()

    cuda, cuda_array_cls = gpu
    nu_d = cuda_array_cls(cuda.to_device(np.array([nu], dtype=np.float64)))
    z_d = cuda_array_cls(cuda.to_device(np.array([z], dtype=np.complex128)))
    dest_d, st_d = seq_fn(nu_d, z_d, length, return_status=True)
    vals_only_d = seq_fn(nu_d, z_d, length)
    cuda_vals = dest_d.to_host()[0]
    cuda_status = int(st_d.to_host()[0])
    assert cuda_status == OK
    assert np.array_equal(vals_only_d.to_host()[0], cuda_vals)
    assert np.isfinite(cuda_vals).all()
    assert np.max(np.abs(cpu_vals - cuda_vals)) < 1e-13

    sampled = (0, 1, 8, 9, 27, 28, 100, 1000, 4096, 4097, 4950, 4999)
    score(
        "CPU long sequence",
        family,
        ((Case(nu, idx, z, "long seq"), cpu_vals[idx], cpu_status) for idx in sampled),
        full_range=True,
    )
    score(
        "CUDA-MLIR long sequence",
        family,
        ((Case(nu, idx, z, "long seq"), cuda_vals[idx], cuda_status) for idx in sampled),
        full_range=True,
    )


@pytest.mark.parametrize("family", FAMILIES)
def test_cuda_extreme_range_and_underflow_contracts(api, cuda_batch, family):
    max_ord = float(2**53 - 1)
    tiny = math.ulp(0.0)
    per_family = {
        "K": (
            (2.0, complex(1e-155), RANGE_ERROR),
            (max_ord, complex(100.0), RANGE_ERROR),
        ),
        "Y": ((5000.0, complex(1e-300), RANGE_ERROR),),
        "I": (
            (max_ord, complex(1e300), RANGE_ERROR),
            (max_ord, complex(100.0), NUMERICAL_FAILURE),
        ),
        "J": ((1.0, complex(tiny), NUMERICAL_FAILURE),),
        "H1": (
            (5000.0, complex(1e-300), RANGE_ERROR),
            (0.5, complex(0.375, -730.0), RANGE_ERROR),
            (0.5, complex(0.375, 750.0), NUMERICAL_FAILURE),
        ),
        "H2": (
            (5000.0, complex(1e-300), RANGE_ERROR),
            (0.5, complex(0.375, 730.0), RANGE_ERROR),
            (0.5, complex(0.375, -750.0), NUMERICAL_FAILURE),
        ),
    }
    fn = getattr(api, FAMILY_NAMES[family])
    for nu, z, expected_status in per_family[family]:
        cpu_val, cpu_st = fn(nu, z, return_status=True)
        reject(cpu_val, cpu_st, f"CPU {family} nu={nu} z={z}", expected=(expected_status,))
        cpu_only = fn(nu, z)
        assert np.isnan(cpu_only.real) and np.isnan(cpu_only.imag)
        vals, sts = cuda_batch((Case(nu, 0, z, "contract"),))
        reject(vals[0], sts[0], f"CUDA {family} nu={nu} z={z}", expected=(expected_status,))


def test_large_order_turning_wronskians(api, gpu):
    cases = (
        (100000.25, 100000.25 + 0j, 5.0 + 100000.25j),
        (-100000.25, 100000.25 + 5j, 5.0 + 100000.25j),
        (float(2**52 + 1), complex(2.0**54), None),
    )
    # CPU check
    for nu, z_jy, z_ik in cases:
        ja, s1 = api.jv(nu, z_jy, return_status=True)
        jb, s2 = api.jv(nu + 1.0, z_jy, return_status=True)
        ya, s3 = api.yv(nu, z_jy, return_status=True)
        yb, s4 = api.yv(nu + 1.0, z_jy, return_status=True)
        assert (s1, s2, s3, s4) == (OK, OK, OK, OK)
        w = ja * yb - jb * ya
        exp = -2.0 / (math.pi * z_jy)
        assert abs(w - exp) <= 1e-13 * abs(exp)
        h1a, sh1 = api.hankel1(nu, z_jy, return_status=True)
        h1b, sh2 = api.hankel1(nu + 1.0, z_jy, return_status=True)
        h2a, sh3 = api.hankel2(nu, z_jy, return_status=True)
        h2b, sh4 = api.hankel2(nu + 1.0, z_jy, return_status=True)
        assert (sh1, sh2, sh3, sh4) == (OK, OK, OK, OK)
        wh = h1a * h2b - h1b * h2a
        exph = complex(0.0, 4.0) / (math.pi * z_jy)
        assert abs(wh - exph) <= 1e-13 * abs(exph)
        if z_ik is not None:
            ia, s5 = api.iv(nu, z_ik, return_status=True)
            ib, s6 = api.iv(nu + 1.0, z_ik, return_status=True)
            ka, s7 = api.kv(nu, z_ik, return_status=True)
            kb, s8 = api.kv(nu + 1.0, z_ik, return_status=True)
            assert (s5, s6, s7, s8) == (OK, OK, OK, OK)
            wik = ia * kb + ib * ka
            eik = 1.0 / z_ik
            assert abs(wik - eik) <= 1e-13 * abs(eik)

    for z_h in (10.0 + 500.0j, 10.0 - 500.0j):
        h1_seq, s_h1 = api.hankel1_all(100.25, z_h, 2, return_status=True)
        h2_seq, s_h2 = api.hankel2_all(100.25, z_h, 2, return_status=True)
        assert s_h1 == OK and s_h2 == OK
        wh = h1_seq[0] * h2_seq[1] - h1_seq[1] * h2_seq[0]
        exph = complex(0.0, 4.0) / (math.pi * z_h)
        assert abs(wh - exph) <= 1e-13 * abs(exph)

    # CUDA check with 2-column sequence launch
    cuda, cuda_array_cls = gpu
    for nu, z_jy, z_ik in cases:
        nu_d = cuda_array_cls(cuda.to_device(np.array([nu], dtype=np.float64)))
        z_d = cuda_array_cls(cuda.to_device(np.array([z_jy], dtype=np.complex128)))
        out_j, st_j = api.jv_all(nu_d, z_d, 2, return_status=True)
        assert st_j.to_host()[0] == OK
        out_y, st_y = api.yv_all(nu_d, z_d, 2, return_status=True)
        assert st_y.to_host()[0] == OK
        jv = out_j.to_host()[0]
        yv = out_y.to_host()[0]
        w = jv[0] * yv[1] - jv[1] * yv[0]
        exp = -2.0 / (math.pi * z_jy)
        assert abs(w - exp) <= 1e-13 * abs(exp)
        out_h1, st_h1 = api.hankel1_all(nu_d, z_d, 2, return_status=True)
        assert st_h1.to_host()[0] == OK
        out_h2, st_h2 = api.hankel2_all(nu_d, z_d, 2, return_status=True)
        assert st_h2.to_host()[0] == OK
        h1v = out_h1.to_host()[0]
        h2v = out_h2.to_host()[0]
        wh = h1v[0] * h2v[1] - h1v[1] * h2v[0]
        exph = complex(0.0, 4.0) / (math.pi * z_jy)
        assert abs(wh - exph) <= 1e-13 * abs(exph)
        if z_ik is not None:
            zik_d = cuda_array_cls(cuda.to_device(np.array([z_ik], dtype=np.complex128)))
            out_i, st_i = api.iv_all(nu_d, zik_d, 2, return_status=True)
            assert st_i.to_host()[0] == OK
            out_k, st_k = api.kv_all(nu_d, zik_d, 2, return_status=True)
            assert st_k.to_host()[0] == OK
            iv = out_i.to_host()[0]
            kv = out_k.to_host()[0]
            wik = iv[0] * kv[1] + iv[1] * kv[0]
            eik = 1.0 / z_ik
            assert abs(wik - eik) <= 1e-13 * abs(eik)

    for z_h in (10.0 + 500.0j, 10.0 - 500.0j):
        nu_d = cuda_array_cls(cuda.to_device(np.array([100.25], dtype=np.float64)))
        z_d = cuda_array_cls(cuda.to_device(np.array([z_h], dtype=np.complex128)))
        out_h1, st_h1 = api.hankel1_all(nu_d, z_d, 2, return_status=True)
        out_h2, st_h2 = api.hankel2_all(nu_d, z_d, 2, return_status=True)
        assert st_h1.to_host()[0] == OK and st_h2.to_host()[0] == OK
        h1v = out_h1.to_host()[0]
        h2v = out_h2.to_host()[0]
        wh = h1v[0] * h2v[1] - h1v[1] * h2v[0]
        exph = complex(0.0, 4.0) / (math.pi * z_h)
        assert abs(wh - exph) <= 1e-13 * abs(exph)


@pytest.mark.parametrize("family", FAMILIES)
def test_extreme_turning_and_single_row_sequences(api, gpu, family):
    seq_fn = getattr(api, f"{FAMILY_NAMES[family]}_all")
    cuda, cuda_array_cls = gpu

    specs = (
        (0.0, 32, 20.0 + 0.0j if family in ORDINARY_FAMILIES else 20.0j, tuple(range(32))),
        (0.0, 32, 14.0 - 14.0j, tuple(range(32))),
        (
            0.25,
            128,
            100.0 + 0.0j if family in ORDINARY_FAMILIES else 100.0j,
            (0, 1, 27, 28, 31, 63, 64, 95, 99, 100, 101, 127),
        ),
        (
            -0.35,
            128,
            -85.0 - 0.0j,
            (0, 1, 27, 28, 31, 63, 64, 84, 85, 86, 127),
        ),
        (
            0.0,
            4096,
            4096.0 + 0.0j if family in ORDINARY_FAMILIES else 4096.0j,
            (0, 1, 27, 28, 31, 63, 64, 255, 256, 1024, 2795, 2859, 3120, 4095),
        ),
    )

    for nu, length, z, sampled in specs:
        cpu_vals, cpu_st = seq_fn(nu, z, length, return_status=True)
        assert cpu_st == OK
        nu_d = cuda_array_cls(cuda.to_device(np.array([nu], dtype=np.float64)))
        z_d = cuda_array_cls(cuda.to_device(np.array([z], dtype=np.complex128)))
        gpu_out, gpu_st_d = seq_fn(nu_d, z_d, length, return_status=True)
        gpu_st = int(gpu_st_d.to_host()[0])
        gpu_vals = gpu_out.to_host()[0]
        assert gpu_st == OK
        env = np.maximum(np.abs(cpu_vals), 1e-300)
        if length > 1:
            env[1:] = np.maximum(env[1:], np.abs(cpu_vals[:-1]))
            env[:-1] = np.maximum(env[:-1], np.abs(cpu_vals[1:]))
        rel = np.max(np.abs(cpu_vals - gpu_vals) / env)
        assert rel < 1e-12
        score(
            "CPU extreme turning sequence",
            family,
            ((Case(nu, idx, z, "turning seq"), cpu_vals[idx], cpu_st) for idx in sampled),
            full_range=True,
        )
        score(
            "CUDA-MLIR extreme turning sequence",
            family,
            ((Case(nu, idx, z, "turning seq"), gpu_vals[idx], gpu_st) for idx in sampled),
            full_range=True,
        )

    for z_ext in (1e-200 + 1e-200j, 1e200 + 1e200j):
        cpu_vals, cpu_st = seq_fn(0.25, z_ext, 8, return_status=True)
        nu_d = cuda_array_cls(cuda.to_device(np.array([0.25], dtype=np.float64)))
        z_d = cuda_array_cls(cuda.to_device(np.array([z_ext], dtype=np.complex128)))
        gpu_out, gpu_st_d = seq_fn(nu_d, z_d, 8, return_status=True)
        gpu_vals = gpu_out.to_host()[0]
        gpu_st = int(gpu_st_d.to_host()[0])
        assert gpu_st == cpu_st
        if cpu_st == OK:
            rel = np.max(np.abs(cpu_vals - gpu_vals) / np.maximum(np.abs(cpu_vals), 1e-300))
            assert rel < 1e-12
            score(
                "Extreme arg sequence",
                family,
                (
                    (Case(0.25, idx, z_ext, "extreme z seq"), gpu_vals[idx], gpu_st)
                    for idx in range(8)
                ),
                full_range=True,
            )
        else:
            assert np.isnan(gpu_vals.real).all() and np.isnan(gpu_vals.imag).all()


@pytest.mark.parametrize("family", ["Y", "H1", "H2"])
def test_near_half_integer_small_z_gate(api, gpu, family):
    cuda, cuda_array_cls = gpu
    fn = getattr(api, FAMILY_NAMES[family])
    near_orders = (
        -0.5 - 1e-15,
        -0.5 + 1e-15,
        -1.5 - 1e-15,
        -1.5 + 1e-15,
        0.5 - 1e-15,
        0.5 + 1e-15,
    )
    small_zs = (
        1e-300 + 0.0j,
        1e-100 + 1e-100j,
        complex(-1e-300, 0.0),
        complex(-1e-300, -0.0),
    )
    cases = tuple(
        Case(nu, 0, z, "near half-int small z")
        for nu in near_orders
        for z in small_zs
        if output_kind(family, nu, 0, z) != "undecided"
    )
    cpu_rows = ((c, *fn(c.nu, c.z, return_status=True)) for c in cases)
    score("CPU near half-integer small z", family, cpu_rows, full_range=True)

    dnu = cuda_array_cls(cuda.to_device(np.array([c.nu for c in cases], dtype=np.float64)))
    dz = cuda_array_cls(cuda.to_device(np.array([c.z for c in cases], dtype=np.complex128)))
    gpu_vals, gpu_st = fn(dnu, dz, return_status=True)
    gpu_rows = zip(cases, gpu_vals.to_host(), gpu_st.to_host(), strict=True)
    score("CUDA-MLIR near half-integer small z", family, gpu_rows, full_range=True)
