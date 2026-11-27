import math

import pytest
from flint import acb, arb, ctx

from tests import _flint_oracle as oracle
from tests._cases import ROOTS, TINY, expected_lip_sign, lip_cases


def test_split_order_is_exact():
    alpha = 8 + oracle.dyadic(TINY)
    assert alpha != oracle.dyadic(8 + TINY)
    assert oracle.initial_precision(alpha) > 1074
    with ctx.workprec(oracle.initial_precision(alpha)):
        assert oracle.exact(alpha).man_exp() == ((8 << 1074) + 1, -1074)


@pytest.mark.parametrize("family", ("J", "Y", "I", "K"))
def test_half_order_anchors(family):
    with ctx.workprec(256):
        for x, y, lip in ((1, 1, 0), (-1, 1, 0), (-1, -1, 0), (-1, 0, 1), (-1, 0, -1)):
            z = acb(x, y)
            root = acb(0, lip) if lip else z.sqrt()
            if family == "K":
                g = (arb.pi() / 2).sqrt() / root
                h = (-z).exp()
                dh = -h
            else:
                g = (2 / arb.pi()).sqrt() / root
                h, dh = {
                    "J": (z.sin(), z.cos()),
                    "Y": (-z.cos(), z.sin()),
                    "I": (z.sinh(), z.cosh()),
                }[family]
            f, zdf = oracle.reference(
                family, oracle.dyadic(0.5), oracle.dyadic(x), oracle.dyadic(y), lip, 256
            )
            assert f.overlaps(g * h)
            assert zdf.overlaps(g * (z * dh - h / 2))


@pytest.mark.parametrize(("family", "n", "root"), ROOTS)
def test_root_brackets(family, n, root):
    with ctx.workprec(128):
        a, b = (
            oracle.value(family, arb(n), acb(oracle.exact(oracle.dyadic(x)))).real
            for x in (math.nextafter(root, 0.0), math.nextafter(root, math.inf))
        )
        assert a * b < 0
    if family == "J" and n == 0:
        # I_0(±i x) = J_0(x), so these also bracket the imaginary-axis roots.
        with ctx.workprec(128):
            for sign in (-1, 1):
                a, b = (
                    acb(0, oracle.exact(oracle.dyadic(sign * x))).bessel_i(0).real
                    for x in (math.nextafter(root, 0.0), math.nextafter(root, math.inf))
                )
                assert a * b < 0


@pytest.mark.parametrize("family", ("J", "Y", "I", "K"))
def test_oracle_detects_wrong_lip(family):
    for case in lip_cases(family):
        x, y = (oracle.dyadic(c) for c in (case.z.real, case.z.imag))
        lip = int(math.copysign(1, case.z.imag)) if case.z.imag == 0 else 0
        f, _ = oracle.reference(family, oracle.dyadic(case.nu) + case.n, x, y, lip, 256)
        sign = expected_lip_sign(family, case)
        assert f.imag * sign > arb(1) / 16
        correct = complex(float(f.real.mid()), float(f.imag.mid()))
        assert oracle.compare(family, case.nu, case.n, case.z, correct)[0] == "pass"
        assert (
            oracle.compare(family, case.nu, case.n, case.z, correct.conjugate())[0]
            == "fail"
        )


def test_oracle_accuracy_controls():
    z = complex(0.25)
    with ctx.workprec(128):
        f, _ = oracle.reference(
            "J", oracle.dyadic(0.0), oracle.dyadic(z.real), oracle.dyadic(0.0), 0, 128
        )
        mid = float(f.real.mid())
        one_ulp = math.nextafter(mid, math.inf)
    assert oracle.compare("J", 0.0, 0, z, complex(one_ulp))[0] == "pass"
    assert oracle.compare("J", 0.0, 0, z, complex(mid + 2.0**-39))[0] == "fail"
    assert oracle.compare("J", 0.0, 8, z, 0j)[0] == "fail"  # small, but not a root
    z = complex(ROOTS[0][2])
    assert oracle.compare("J", 0.0, 0, z, 0j)[0] == "pass"  # derivative scale
    assert oracle.compare("J", 0.0, 0, z, complex(2.0**-41))[0] == "fail"


def test_oracle_detects_dropped_fraction():
    z = complex(0.25)
    with ctx.workprec(128):
        f = acb(oracle.exact(oracle.dyadic(z.real))).bessel_j(8)
        integer_order_result = complex(float(f.real.mid()))
    assert oracle.compare("J", 0.3, 8, z, integer_order_result)[0] == "fail"


def test_unresolved_is_not_a_pass(monkeypatch):
    monkeypatch.setattr(oracle, "MAX_PREC", oracle.MIN_PREC)
    monkeypatch.setattr(oracle, "reference", lambda *args: (acb(arb(1, 0.5)), acb(0)))
    assert oracle.compare("J", 0.0, 0, 1 + 0j, 1 + 0j)[0] == "undecided"
