import importlib
import importlib.util
import math
import os
from typing import Any, cast

import flint
import numpy as np
import pytest
from numba import njit

import numba_bessel
from tests._flint_oracle import dyadic, exact, value
from tests.test_main import _CpuArray, _make_cuda_array_type, unavailable

DERIV_SPECS = (
    ("jvp", "jv", "J"),
    ("yvp", "yv", "Y"),
    ("ivp", "iv", "I"),
    ("kvp", "kv", "K"),
    ("h1vp", "hankel1", "H1"),
    ("h2vp", "hankel2", "H2"),
)

SAMPLE_ORDERS = (0.0, 0.25, -0.35, 1.0, -1.0, -2.5, 3.3, 12.0)
SAMPLE_ZS = (
    0.35 + 0.0j,
    1.7 - 0.8j,
    -1.4 + 0.9j,
    -2.2 - 0.6j,
    0.4 + 6.5j,
    14.0 - 11.0j,
)


def _flint_deriv1(family: str, nu: float, z: complex) -> complex:
    lip = int(math.copysign(1, z.imag)) if z.real < 0 and z.imag == 0 else 0
    with flint.ctx.workprec(256):
        z_f = flint.acb(exact(dyadic(z.real)), exact(dyadic(z.imag)))
        vm = value(family, exact(dyadic(nu - 1.0)), z_f, lip)
        vp = value(family, exact(dyadic(nu + 1.0)), z_f, lip)
        if family in {"J", "Y", "H1", "H2"}:
            res = (vm - vp) / 2
        elif family == "I":
            res = (vm + vp) / 2
        else:
            res = -(vm + vp) / 2
        return complex(res)


@pytest.fixture(scope="module")
def api():
    return numba_bessel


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
    return cuda, _make_cuda_array_type(cuda)


@pytest.mark.parametrize(("dname", "vname", "family"), DERIV_SPECS)
def test_deriv_scalar_n0_n1_and_flint_parity(api, dname, vname, family):
    dfn = getattr(api, dname)
    dfna = getattr(api, f"{dname}_all")
    vfn = getattr(api, vname)
    vfna = getattr(api, f"{vname}_all")

    for nu in SAMPLE_ORDERS:
        for z in SAMPLE_ZS:
            val0, st0 = dfn(nu, z, 0, return_status=True)
            vref, vst = vfn(nu, z, return_status=True)
            assert st0 == vst == api.OK
            assert val0 == vref

            val1, st1 = dfn(nu, z, return_status=True)
            val1_kw = dfn(nu, z, n=1)
            assert st1 == api.OK
            assert val1 == val1_kw
            ref = _flint_deriv1(family, nu, z)
            rel = abs(val1 - ref) / max(abs(ref), 1e-300)
            assert rel < 1e-12, (dname, nu, z, val1, ref, rel)
            if family not in {"H1", "H2"} and z.real > 0.0 and z.imag == 0:
                assert val1.imag == 0 and math.copysign(1.0, val1.imag) > 0.0

        z_seq = 4.2 - 1.3j
        seq0 = dfna(nu, z_seq, 12, 0)
        assert np.array_equal(seq0, vfna(nu, z_seq, 12))

        seq1, seq_st = dfna(nu, z_seq, 12, return_status=True)
        assert seq_st == api.OK and seq1.shape == (12,)
        for k in range(12):
            ref_k = _flint_deriv1(family, nu + k, z_seq)
            rel_k = abs(seq1[k] - ref_k) / max(abs(ref_k), 1e-300)
            assert rel_k < 1e-12, (dname, nu, k, seq1[k], ref_k, rel_k)


def test_deriv_scipy_parity(api):
    sp = pytest.importorskip("scipy.special")
    sp_map = {
        "jvp": sp.jvp,
        "yvp": sp.yvp,
        "ivp": sp.ivp,
        "kvp": sp.kvp,
        "h1vp": sp.h1vp,
        "h2vp": sp.h2vp,
    }
    for dname, _, _ in DERIV_SPECS:
        dfn = getattr(api, dname)
        sp_fn = sp_map[dname]
        for nu in (-2.5, 0.0, 0.25, 3.3):
            for z in (0.35 + 0.0j, 1.7 - 0.8j, 14.0 - 11.0j):
                got = dfn(nu, z, 1)
                ref = complex(sp_fn(nu, z, 1))
                assert abs(got - ref) / max(abs(ref), 1e-300) < 1e-12


def test_deriv_wronskians_and_branch_cut_lips(api):
    for nu in (-2.3, -0.5, 0.0, 0.25, 3.5, 18.0):
        for z in (0.7 + 0.4j, -1.8 + 0.5j, -1.8 - 0.5j, 15.0 + 3.0j):
            j_v = api.jv(nu, z)
            y_v = api.yv(nu, z)
            jp_v = api.jvp(nu, z)
            yp_v = api.yvp(nu, z)
            w_jy = j_v * yp_v - jp_v * y_v
            ex_jy = 2.0 / (math.pi * z)
            assert abs(w_jy - ex_jy) / abs(ex_jy) < 1e-12

            i_v = api.iv(nu, z)
            k_v = api.kv(nu, z)
            ip_v = api.ivp(nu, z)
            kp_v = api.kvp(nu, z)
            w_ik = i_v * kp_v - ip_v * k_v
            ex_ik = -1.0 / z
            assert abs(w_ik - ex_ik) / abs(ex_ik) < 1e-12

        for z in (
            0.7 + 0.4j,
            -1.8 + 0.5j,
            -1.8 - 0.5j,
            15.0 + 3.0j,
            1.0 + 500.0j,
            1.0 - 500.0j,
        ):
            h1_v = api.hankel1(nu, z)
            h2_v = api.hankel2(nu, z)
            h1p_v = api.h1vp(nu, z)
            h2p_v = api.h2vp(nu, z)
            w_h = h1_v * h2p_v - h1p_v * h2_v
            ex_h = complex(0.0, -4.0) / (math.pi * z)
            scale_h = max(abs(ex_h), abs(h1_v * h2p_v), abs(h1p_v * h2_v))
            assert abs(w_h - ex_h) / scale_h < 1e-12
            if scale_h <= 1e3 * abs(ex_h):
                assert abs(w_h - ex_h) / abs(ex_h) < 1e-12

    z_pos_lip = complex(-2.0, 0.0)
    z_neg_lip = complex(-2.0, -0.0)
    for dname, vname, fam in DERIV_SPECS:
        dfn = getattr(api, dname)
        vfn = getattr(api, vname)
        for nu in (0.3, -1.7):
            got_pos = dfn(nu, z_pos_lip)
            got_neg = dfn(nu, z_neg_lip)
            if dname in {"jvp", "yvp", "h1vp", "h2vp"}:
                ref_pos = 0.5 * (vfn(nu - 1.0, z_pos_lip) - vfn(nu + 1.0, z_pos_lip))
                ref_neg = 0.5 * (vfn(nu - 1.0, z_neg_lip) - vfn(nu + 1.0, z_neg_lip))
            elif dname == "ivp":
                ref_pos = 0.5 * (vfn(nu - 1.0, z_pos_lip) + vfn(nu + 1.0, z_pos_lip))
                ref_neg = 0.5 * (vfn(nu - 1.0, z_neg_lip) + vfn(nu + 1.0, z_neg_lip))
            else:
                ref_pos = -0.5 * (vfn(nu - 1.0, z_pos_lip) + vfn(nu + 1.0, z_pos_lip))
                ref_neg = -0.5 * (vfn(nu - 1.0, z_neg_lip) + vfn(nu + 1.0, z_neg_lip))
            assert got_pos == ref_pos and got_neg == ref_neg
            if dname in {"h1vp", "h2vp"}:
                assert got_pos != got_neg
                f_pos = _flint_deriv1(fam, nu, z_pos_lip)
                f_neg = _flint_deriv1(fam, nu, z_neg_lip)
                assert abs(got_pos - f_pos) / abs(f_pos) < 1e-12
                assert abs(got_neg - f_neg) / abs(f_neg) < 1e-12
            else:
                assert got_pos.imag * got_neg.imag < 0.0


def test_deriv_tiny_z_underflowed_neighbor(api, gpu):
    np.testing.assert_equal(
        [
            api.jvp(1.0, 1e-200 + 0j),
            api.jvp(-1.0, 1e-200 + 0j),
            api.ivp(1.0, 1e-200 + 0j),
            api.jvp(1.0, 1e-320 + 0j),
            api.jvp(2.0, 1e-200 + 0j),
        ],
        [0.5 + 0j, -0.5 + 0j, 0.5 + 0j, 0.5 + 0j, 0.25e-200 + 0j],
    )
    seq, st = api.jvp_all(0.0, 1e-200 + 0j, 3, return_status=True)
    assert st == api.OK
    np.testing.assert_equal(seq, np.array([-0.5e-200 + 0j, 0.5 + 0j, 0.25e-200 + 0j]))

    cuda, cuda_array_cls = gpu
    nu_d = cuda_array_cls(cuda.to_device(np.array([1.0, -1.0, 2.0], dtype=np.float64)))
    z_d = cuda_array_cls(cuda.to_device(np.array([1e-200 + 0j], dtype=np.complex128)))
    j_vals, j_st = api.jvp(nu_d, z_d, return_status=True)
    assert np.all(j_st.to_host() == api.OK)
    np.testing.assert_equal(j_vals.to_host(), np.array([0.5 + 0j, -0.5 + 0j, 0.25e-200 + 0j]))

    i_vals, i_st = api.ivp(1.0, z_d, return_status=True)
    assert i_st.to_host()[0] == api.OK
    assert abs(i_vals.to_host()[0] - (0.5 + 0j)) < 1e-15


def test_deriv_origin_contracts_and_validation(api):
    np.testing.assert_equal(
        [
            api.jvp(0.0, 0.0j),
            api.jvp(1.0, 0.0j),
            api.jvp(-1.0, 0.0j),
            api.ivp(1.0, 0.0j),
            api.ivp(-1.0, 0.0j),
            api.jvp(1.5, 0.0j),
        ],
        [0j, 0.5 + 0j, -0.5 + 0j, 0.5 + 0j, 0.5 + 0j, 0j],
    )

    for bad_fn, nu in (
        (api.jvp, 0.5),
        (api.ivp, -0.5),
        (api.yvp, 0.0),
        (api.kvp, 1.0),
        (api.h1vp, 0.0),
        (api.h2vp, 1.0),
    ):
        val, st = bad_fn(nu, 0.0j, return_status=True)
        assert st == api.SINGULAR
        assert np.isnan(val.real) and np.isnan(val.imag)

    seq, st = api.jvp_all(-1.0, 0.0j, 4, return_status=True)
    assert st == api.OK
    assert np.array_equal(seq, np.array([-0.5 + 0j, 0j, 0.5 + 0j, 0j]))

    k0, k0_st = api.kvp_all(0.3, np.array([0.0 + 0.0j]), 0, return_status=True)
    assert k0.shape == (1, 0) and k0_st[0] == api.OK
    h1_0, h1_0st = api.h1vp_all(0.3, np.array([0.0 + 0.0j]), 0, return_status=True)
    assert h1_0.shape == (1, 0) and h1_0st[0] == api.OK

    bad_seq, bad_st = api.jvp_all(0.3, 1.0 + 0.0j, -1, return_status=True)
    assert bad_seq.shape == (0,) and bad_st == api.OUT_OF_DOMAIN

    with pytest.raises(MemoryError):
        api.jvp_all(0.3, 1.0 + 0.0j, 2**62)

    for dname, _, _ in DERIV_SPECS:
        dfn = getattr(api, dname)
        dfna = getattr(api, f"{dname}_all")
        for bad_n in (2, 5, 100):
            with pytest.raises(NotImplementedError):
                dfn(0.5, 1.2 + 0.3j, bad_n)
            with pytest.raises(NotImplementedError):
                dfna(0.5, 1.2 + 0.3j, 4, n=bad_n)
        for neg_n in (-1, -3):
            with pytest.raises(ValueError, match="Derivative order n"):
                dfn(0.5, 1.2 + 0.3j, neg_n)
            with pytest.raises(ValueError, match="Derivative order n"):
                dfna(0.5, 1.2 + 0.3j, 4, neg_n)
        for bad_type in (1.5, True, False, "1"):
            with pytest.raises(TypeError, match="Derivative order n"):
                dfn(0.5, 1.2 + 0.3j, bad_type)
            with pytest.raises(TypeError, match="Derivative order n"):
                dfna(0.5, 1.2 + 0.3j, 4, bad_type)


def test_deriv_njit_overloads(api):
    jvp = api.jvp
    jvp_all = api.jvp_all
    kvp = api.kvp
    yvp_all = api.yvp_all
    h1vp = api.h1vp
    h2vp = api.h2vp
    h1vp_all = api.h1vp_all
    h2vp_all = api.h2vp_all

    @njit(fastmath=False)
    def run_scalar(nu, z, order):
        v_default = jvp(nu, z)
        v_status, st = kvp(nu, z, order, return_status=True)
        h1_v = h1vp(nu, z, order)
        h2_v = h2vp(nu, z, order)
        return v_default, v_status, st, h1_v, h2_v

    @njit(fastmath=False)
    def run_seq(nu, z, width, order):
        s1 = jvp_all(nu, z, width)
        s2, st = yvp_all(nu, z, width, order, return_status=True)
        sh1 = h1vp_all(nu, z, width, order)
        sh2 = h2vp_all(nu, z, width, order)
        return s1, s2, st, sh1, sh2

    z = 2.5 - 0.7j
    vd, vs, st, vh1, vh2 = run_scalar(0.25, z, 1)
    assert st == api.OK
    assert vd == jvp(0.25, z)
    assert vs == kvp(0.25, z, 1)
    assert vh1 == h1vp(0.25, z, 1)
    assert vh2 == h2vp(0.25, z, 1)

    vd0, vs0, st0, vh1_0, vh2_0 = run_scalar(0.25, z, 0)
    assert st0 == api.OK and vd0 == jvp(0.25, z)
    assert vs0 == kvp(0.25, z, 0)
    assert vh1_0 == h1vp(0.25, z, 0)
    assert vh2_0 == h2vp(0.25, z, 0)

    s1, s2, s2_st, sh1, sh2 = run_seq(-0.5, z, 6, 1)
    assert s2_st == api.OK
    assert np.array_equal(s1, jvp_all(-0.5, z, 6))
    assert np.array_equal(s2, yvp_all(-0.5, z, 6))
    assert np.array_equal(sh1, h1vp_all(-0.5, z, 6))
    assert np.array_equal(sh2, h2vp_all(-0.5, z, 6))

    s_neg, s_neg_st = yvp_all(0.5, z, -1, 1, return_status=True)
    assert s_neg.shape == (0,) and s_neg_st == api.OUT_OF_DOMAIN

    with pytest.raises(NotImplementedError):
        run_scalar(0.25, z, 2)
    with pytest.raises(NotImplementedError):
        run_seq(0.25, z, 4, 3)
    with pytest.raises(ValueError, match="Derivative order n"):
        run_scalar(0.25, z, -1)
    with pytest.raises(ValueError, match="Derivative order n"):
        run_seq(0.25, z, 4, -1)

    @njit(fastmath=False)
    def bad_bool_order(nu, z):
        return jvp(nu, z, True)

    with pytest.raises(TypeError, match="Derivative order n"):
        bad_bool_order(0.25, z)


def test_deriv_cpu_and_cuda_array_api(api, gpu):
    cuda, cuda_array_cls = gpu
    nu = np.array([[0.25], [-1.3], [3.5]], dtype=np.float64)
    z = np.array([[1.2 + 0.4j, 2.5 + 0.0j, -2.0 - 0.5j, 0.0 + 0.0j]], dtype=np.complex128)

    for dname, _, _ in DERIV_SPECS:
        dfn = getattr(api, dname)
        dfna = getattr(api, f"{dname}_all")

        # CPU Array-API broadcasting + custom wrapper preservation
        cpu_vals, cpu_st = dfn(nu, z, return_status=True)
        assert cpu_vals.shape == (3, 4) and cpu_st.shape == (3, 4)
        wrap_vals, wrap_st = dfn(_CpuArray(nu[:2]), _CpuArray(z), return_status=True)
        assert isinstance(wrap_vals, _CpuArray) and isinstance(wrap_st, _CpuArray)
        assert np.array_equal(wrap_vals._data, cpu_vals[:2], equal_nan=True)

        cpu_seq, cpu_seq_st = dfna(nu, z[0], 8, return_status=True)
        assert cpu_seq.shape == (3, 4, 8) and cpu_seq_st.shape == (3, 4)

        empty_vals, empty_st = dfn(0.3, np.empty(0, dtype=np.complex128), return_status=True)
        assert empty_vals.shape == (0,) and empty_st.shape == (0,)

        # CUDA Array-API dispatch parity against CPU for both pointwise and sequence
        nu_d = cuda_array_cls(cuda.to_device(np.ascontiguousarray(nu)))
        z_d = cuda_array_cls(cuda.to_device(np.ascontiguousarray(z)))
        gpu_vals_d, gpu_st_d = dfn(nu_d, z_d, return_status=True)
        gpu_vals = gpu_vals_d.to_host()
        gpu_st = gpu_st_d.to_host()
        assert np.array_equal(gpu_st, cpu_st)
        ok_mask = cpu_st == api.OK
        rel = np.max(
            np.abs(cpu_vals[ok_mask] - gpu_vals[ok_mask])
            / np.maximum(np.abs(cpu_vals[ok_mask]), 1e-300)
        )
        assert rel < 1e-12
        assert np.isnan(gpu_vals[~ok_mask]).all()
        if dname not in {"h1vp", "h2vp"}:
            assert np.all(gpu_vals[:, 1].imag == 0)

        # Scalar nu + CUDA z + n=0 & n=1 sequence check
        z_vec = np.array([1.2 + 0.4j, -2.0 + 0.5j, 15.0 + 2.0j], dtype=np.complex128)
        z_vec_d = cuda_array_cls(cuda.to_device(z_vec))
        cpu_s, cpu_sst = dfna(-0.35, z_vec, 10, n=1, return_status=True)
        gpu_sd, gpu_sstd = dfna(-0.35, z_vec_d, 10, n=1, return_status=True)
        assert np.array_equal(gpu_sstd.to_host(), cpu_sst)
        gpu_s = gpu_sd.to_host()
        rel_s = np.max(np.abs(cpu_s - gpu_s) / np.maximum(np.abs(cpu_s), 1e-300))
        assert rel_s < 1e-12

        gpu_s0, _ = dfna(
            nu_d, cuda_array_cls(cuda.to_device(z_vec[:1])), 6, n=0, return_status=True
        )
        cpu_s0 = dfna(nu, z_vec[:1], 6, n=0)
        rel_s0 = np.max(np.abs(cpu_s0 - gpu_s0.to_host()) / np.maximum(np.abs(cpu_s0), 1e-300))
        assert rel_s0 < 1e-12


def test_hankel_deriv_decaying_half_plane(api, gpu):
    cuda, cuda_array_cls = gpu
    nus = np.array([0.0, 0.25, -2.5, 12.0], dtype=np.float64)
    for fam, dname, z_dec in (("H1", "h1vp", 1.0 + 700.0j), ("H2", "h2vp", 1.0 - 700.0j)):
        dfn = getattr(api, dname)
        dfna = getattr(api, f"{dname}_all")
        cpu_vals, cpu_st = dfn(nus, z_dec, return_status=True)
        assert np.all(cpu_st == api.OK)
        for nu, got in zip(nus, cpu_vals, strict=True):
            ref = _flint_deriv1(fam, float(nu), z_dec)
            assert abs(got - ref) / abs(ref) < 1e-12

        gpu_vals_d, gpu_st_d = dfn(
            cuda_array_cls(cuda.to_device(nus)),
            cuda_array_cls(cuda.to_device(np.array([z_dec], dtype=np.complex128))),
            return_status=True,
        )
        assert np.all(gpu_st_d.to_host() == api.OK)
        gpu_vals = gpu_vals_d.to_host()
        assert np.max(np.abs(cpu_vals - gpu_vals) / np.abs(cpu_vals)) < 1e-12

        seq_c, st_c = dfna(-0.5, z_dec, 8, return_status=True)
        assert st_c == api.OK
        seq_g_d, st_g_d = dfna(
            -0.5,
            cuda_array_cls(cuda.to_device(np.array([z_dec], dtype=np.complex128))),
            8,
            return_status=True,
        )
        assert st_g_d.to_host()[0] == api.OK
        seq_g = seq_g_d.to_host()[0]
        assert np.max(np.abs(seq_c - seq_g) / np.abs(seq_c)) < 1e-12
        for k in range(8):
            ref_k = _flint_deriv1(fam, -0.5 + k, z_dec)
            assert abs(seq_g[k] - ref_k) / abs(ref_k) < 1e-12
