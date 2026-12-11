import math

import pytest
from flint import acb, arb, ctx

from tests import _flint_oracle as oracle
from tests._cases import ROOTS, TINY, expected_lip_sign, full_range_cases, lip_cases


def test_split_order_is_exact():
    alpha = 8 + oracle.dyadic(TINY)
    assert alpha != oracle.dyadic(8 + TINY)
    assert oracle.initial_precision(alpha) > 1074
    with ctx.workprec(oracle.initial_precision(alpha)):
        assert oracle.exact(alpha).man_exp() == ((8 << 1074) + 1, -1074)


@pytest.mark.parametrize("family", ["J", "Y", "I", "K", "H1", "H2"])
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
                    "H1": (acb(0, -1) * (acb(0, 1) * z).exp(), (acb(0, 1) * z).exp()),
                    "H2": (acb(0, 1) * (acb(0, -1) * z).exp(), (acb(0, -1) * z).exp()),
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


@pytest.mark.parametrize("family", ["J", "Y", "I", "K", "H1", "H2"])
def test_oracle_detects_wrong_lip(family):
    for case in lip_cases(family):
        x, y = (oracle.dyadic(c) for c in (case.z.real, case.z.imag))
        lip = int(math.copysign(1, case.z.imag)) if case.z.imag == 0 else 0
        f, _ = oracle.reference(family, oracle.dyadic(case.nu) + case.n, x, y, lip, 256)
        sign = expected_lip_sign(family, case)
        assert f.imag * sign > arb(1) / 16
        correct = complex(float(f.real.mid()), float(f.imag.mid()))
        assert oracle.compare(family, case.nu, case.n, case.z, correct)[0] == "pass"
        assert oracle.compare(family, case.nu, case.n, case.z, correct.conjugate())[0] == "fail"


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
    assert oracle.compare("J", 8.0, 0, z, 0j)[0] == "fail"  # small, but not a root
    z = complex(ROOTS[0][2])
    assert oracle.compare("J", 0.0, 0, z, 0j)[0] == "pass"  # derivative scale
    assert oracle.compare("J", 0.0, 0, z, complex(2.0**-41))[0] == "fail"


def test_negative_order_and_origin_oracle():
    assert oracle.output_kind("J", -2.0, 0, 0j) == "zero"
    assert oracle.output_kind("I", -2.0, 2, 0j) == "finite"
    assert oracle.output_kind("J", -1.5, 0, 0j) == "pole"
    assert oracle.output_kind("I", -0.3, 0, 0j) == "pole"
    assert oracle.output_kind("H1", 0.0, 0, 0j) == "pole"
    assert oracle.output_kind("H2", -2.0, 0, 0j) == "pole"
    assert oracle.output_kind("H1", 0.0, 0, complex(-1.5, 0.0)) == "finite"
    assert oracle.output_kind("H1", 0.0, 0, complex(-1.5, -0.0)) == "finite"
    with ctx.workprec(256):
        x = oracle.dyadic(-1.5)
        f_pos, _ = oracle.reference("H1", oracle.dyadic(0.0), x, oracle.dyadic(0.0), 1, 256)
        f_neg, _ = oracle.reference("H1", oracle.dyadic(0.0), x, oracle.dyadic(0.0), -1, 256)
        assert not f_pos.overlaps(f_neg.conjugate())
    assert oracle.compare("I", -2.0, 2, 0j, 1 + 0j, full_range=True)[0] == "pass"
    assert oracle.compare("J", -2.0, 0, 0j, 0j, full_range=True)[0] == "pass"


def test_oracle_detects_dropped_fraction():
    z = complex(0.25)
    with ctx.workprec(128):
        f = acb(oracle.exact(oracle.dyadic(z.real))).bessel_j(8)
        integer_order_result = complex(float(f.real.mid()))
    assert oracle.compare("J", 8.3, 0, z, integer_order_result)[0] == "fail"


def test_unresolved_is_not_a_pass(monkeypatch):
    monkeypatch.setattr(oracle, "MAX_PREC", oracle.MIN_PREC)
    monkeypatch.setattr(oracle, "reference", lambda *args: (acb(arb(1, 0.5)), acb(0)))
    assert oracle.compare("J", 0.0, 0, 1 + 0j, 1 + 0j)[0] == "undecided"


@pytest.mark.parametrize(
    ("family", "label", "expected"),
    [
        ("I", "adjacent output range boundary", ["finite", "overflow"]),
        ("K", "adjacent output range boundary", ["finite", "underflow"]),
        ("Y", "adjacent pole overflow boundary", ["overflow", "finite"]),
        ("K", "adjacent pole overflow boundary", ["overflow", "finite"]),
    ],
)
def test_adjacent_output_range_boundary(family, label, expected):
    cases = [c for c in full_range_cases(family) if c.label == label]
    left, right = cases
    assert math.nextafter(left.z.real, math.inf) == right.z.real
    assert [oracle.output_kind(family, c.nu, c.n, c.z) for c in cases] == expected


def test_output_range_is_componentwise():
    z = complex(714.3, math.pi / 4)
    assert oracle.output_kind("I", 0.3, 0, z) == "finite"
    alpha, x, y, lip = oracle.split_inputs(0.3, 0, z)
    with ctx.workprec(256):
        f, _ = oracle.reference("I", alpha, x, y, lip, 256)
        assert abs(f) > arb(2) ** 1024


def test_gradual_underflow_straddles_half_ulp():
    z = complex(TINY)
    # The first series term is exactly half a binary64 subnormal ulp.
    # The next term has opposite signs for the two families.
    assert oracle.output_kind("J", 0.0, 1, z) == "underflow"
    assert oracle.output_kind("I", 0.0, 1, z) == "finite"
    assert oracle.compare("I", 0.0, 1, z, z, full_range=True)[0] == "pass"


def test_large_argument_budget_does_not_hide_phase_error():
    z = complex(2.0**100)
    with ctx.workprec(256):
        exact_z = oracle.exact(oracle.dyadic(z.real))
        f = (2 / (arb.pi() * exact_z)).sqrt() * exact_z.sin()
        correct = complex(float(f.mid()))
    assert oracle.compare("J", 0.5, 0, z, correct, full_range=True)[0] == "pass"
    assert oracle.compare("J", 0.5, 0, z, -correct, full_range=True)[0] == "fail"
