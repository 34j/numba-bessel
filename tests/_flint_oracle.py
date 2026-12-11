"""Outward comparisons for the exact split order and binary64 argument."""

import math
from functools import lru_cache

import flint
from flint import acb, arb, ctx, fmpq

ORACLE_VERSION = f"python-flint {flint.__version__}, FLINT {flint.__FLINT_VERSION__}"
MIN_PREC = 128
MAX_PREC = 8192


def dyadic(x):
    return fmpq(*float(x).as_integer_ratio())


def exact(a):
    ball = arb(a)
    assert ball.is_exact(), f"precision too low for {a}"
    return ball


def initial_precision(*rationals):
    return max(MIN_PREC, max(abs(int(a.numerator)).bit_length() for a in rationals) + 16)


def value(family, order, z, lip=0):
    if family in {"H1", "H2"}:
        sigma = 1 if family == "H1" else -1
        use_k = (sigma == 1 and (z.imag > 0 or (z.imag == 0 and (z.real > 0 or lip == 1)))) or (
            sigma == -1 and (z.imag < 0 or (z.imag == 0 and (z.real > 0 or lip == -1)))
        )
        if use_k:
            w = acb(0, -sigma) * z
            ph = acb(-sigma * order / 2).exp_pi_i()
            return (acb(0, -2 * sigma) / arb.pi()) * ph * w.bessel_k(order)
        if not lip:
            return z.bessel_j(order) + acb(0, sigma) * z.bessel_y(order)
        r = -z
        phase = acb(lip * order).exp_pi_i()
        jv = phase * r.bessel_j(order)
        si = acb(0, lip)
        yv = phase.conjugate() * r.bessel_y(order) + 2 * si * order.cos_pi() * r.bessel_j(order)
        return jv + acb(0, sigma) * yv
    evaluate = f"bessel_{family.lower()}"
    if not lip:
        return getattr(z, evaluate)(order)
    # acb does not encode signed zero. DLMF 10.11 / 10.34, m = ±1.
    r = -z
    base = getattr(r, evaluate)(order)
    phase = acb(lip * order).exp_pi_i()
    if family in {"J", "I"}:
        return phase * base
    si = acb(0, lip)
    if family == "Y":
        return phase.conjugate() * base + 2 * si * order.cos_pi() * r.bessel_j(order)
    return phase.conjugate() * base - si * arb.pi() * r.bessel_i(order)


@lru_cache(maxsize=4096)
def reference(family, alpha, x, y, lip, precision):
    with ctx.workprec(precision):
        order = exact(alpha)
        z = acb(exact(x), exact(y))
        f = value(family, order, z, lip)
        previous = value(family, exact(alpha - 1), z, lip)
        following = value(family, exact(alpha + 1), z, lip)
        # Differentiate with respect to z on the same sheet, not r on the cut.
        if family == "I":
            derivative = (previous + following) / 2
        elif family == "K":
            derivative = -(previous + following) / 2
        else:
            derivative = (previous - following) / 2
        return f, z * derivative


def split_inputs(nu, n, z):
    alpha = n + dyadic(nu)
    x, y = dyadic(z.real), dyadic(z.imag)
    lip = int(math.copysign(1, z.imag)) if z.real < 0 and z.imag == 0 else 0
    return alpha, x, y, lip


@lru_cache(maxsize=4096)
def _output_kind_cached(family, nu, n, z, lip):
    if z == 0:
        alpha = n + dyadic(nu)
        if family in {"Y", "K", "H1", "H2"}:
            return "pole"
        if alpha < 0:
            return "zero" if alpha.q == 1 else "pole"
        return "zero" if alpha != 0 else "finite"
    alpha, x, y, lip_z = split_inputs(nu, n, z)
    assert lip_z == lip
    precision = initial_precision(alpha - 1, alpha, alpha + 1, x, y)
    while True:
        f, _ = reference(family, alpha, x, y, lip_z, precision)
        with ctx.workprec(precision):
            # Midpoint between max_float and the hypothetical next value 2**1024.
            overflow = (arb(2) ** 54 - 1) * arb(2) ** 970
            half_ulp = arb(2) ** -1075
            if f.is_zero():
                return "zero"
            components = (abs(f.real), abs(f.imag))
            if any(c >= overflow for c in components):
                return "overflow"
            if all(c < overflow for c in components):
                if all(c <= half_ulp for c in components):
                    return "underflow"
                if any(c > half_ulp for c in components):
                    return "finite"
        if precision == MAX_PREC:
            return "undecided"
        precision = min(2 * precision, MAX_PREC)


def output_kind(family, nu, n, z):
    """Certify overflow, nonzero output or rounding to zero componentwise.

    Include the cut lip in the cache key because Hankel values across ±0.0
    are not complex conjugates.
    """
    lip = int(math.copysign(1, z.imag)) if z.real < 0 and z.imag == 0 else 0
    return _output_kind_cached(family, nu, n, z, lip)


def compare(family, nu, n, z, computed, *, full_range=False):
    """Return pass/fail/undecided and diagnostics, never a midpoint verdict."""
    assert math.isfinite(computed.real)
    assert math.isfinite(computed.imag)
    if z == 0:
        assert family in {"J", "I"}
        expected = 1 + 0j if n + dyadic(nu) == 0 else 0j
        return ("pass" if computed == expected else "fail"), 0.0, f"expected {expected!r}"
    alpha, x, y, lip = split_inputs(nu, n, z)
    re, im = dyadic(computed.real), dyadic(computed.imag)
    start = initial_precision(alpha - 1, alpha, alpha + 1, x, y, re, im)
    precision = start
    old = None
    while True:
        f, zdf = reference(family, alpha, x, y, lip, precision)
        reason = "nonfinite reference"
        with ctx.workprec(precision):
            if f.is_finite() and zdf.is_finite():
                if old is not None:
                    assert f.overlaps(old[0]) and zdf.overlaps(old[1]), (
                        f"inconsistent FLINT enclosures at {precision} bits"
                    )
                old = f, zdf
                error = acb(exact(re), exact(im)) - f
                f_mag, df_mag = abs(f), abs(zdf) / 16
                if full_range:
                    # Do not let a relative argument perturbation at huge |z|
                    # certify an arbitrary phase, or even a spurious zero.
                    scale = abs(acb(exact(x), exact(y)))
                    df_mag /= arb(1).max(scale)
                lo = max(f_mag.lower(), df_mag.lower()) / 2**40
                hi = max(f_mag.upper(), df_mag.upper()) / 2**40
                if full_range:
                    # At the bottom of the subnormal range the quantization
                    # error may dominate the analytical error budget.
                    floor = arb(2) ** -1074
                    lo += floor
                    hi += floor
                # Only score once the reference radii are small vs the budget.
                if lo > 0 and (f.real.rad() + f.imag.rad()) <= lo / 32:
                    err = abs(error)
                    verdict = "undecided"
                    if err <= lo:
                        verdict = "pass"
                    elif err > hi:
                        verdict = "fail"
                    ratio = (err.upper() / lo).upper()
                    reason = (
                        f"error={err.str(8)} budget=[{lo.str(8)}, {hi.str(8)}] "
                        f"component errors=({error.real.str(8)}, {error.imag.str(8)}) "
                        f"reference=({f.real.str(8)}, {f.imag.str(8)}) "
                        f"got=({computed.real.hex()}, {computed.imag.hex()})"
                    )
                    if verdict != "undecided":
                        return verdict, float(ratio), f"{reason}; {precision} bits"
                else:
                    reason = "reference too wide to certify the metric"
        if precision == MAX_PREC:
            return "undecided", math.nan, f"{reason}; {precision} bits"
        precision = min(2 * precision, MAX_PREC)
