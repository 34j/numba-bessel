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
    return max(
        MIN_PREC, max(abs(int(a.numerator)).bit_length() for a in rationals) + 16
    )


def value(family, order, z, lip=0):
    evaluate = f"bessel_{family.lower()}"
    if not lip:
        return getattr(z, evaluate)(order)
    # acb does not encode signed zero. DLMF 10.11 / 10.34, m = ±1.
    r = -z
    base = getattr(r, evaluate)(order)
    phase = acb(lip * order).exp_pi_i()
    if family in ("J", "I"):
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


def compare(family, nu, n, z, computed):
    """Return pass/fail/undecided and diagnostics, never a midpoint verdict."""
    assert math.isfinite(computed.real) and math.isfinite(computed.imag)
    alpha = n + dyadic(nu)
    x, y = dyadic(z.real), dyadic(z.imag)
    lip = int(math.copysign(1, z.imag)) if z.real < 0 and z.imag == 0 else 0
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
                lo = max(f_mag.lower(), df_mag.lower()) / 2**40
                hi = max(f_mag.upper(), df_mag.upper()) / 2**40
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
