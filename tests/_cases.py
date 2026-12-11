import math
import random
import sys
from dataclasses import dataclass

TINY = math.ulp(0.0)
LAST_ORDER = math.nextafter(1.0, 0.0)
FAMILIES = ("J", "Y", "I", "K", "H1", "H2")
ORDINARY_FAMILIES = frozenset({"J", "Y", "H1", "H2"})
FAMILY_NAMES = {
    "J": "jv",
    "Y": "yv",
    "I": "iv",
    "K": "kv",
    "H1": "hankel1",
    "H2": "hankel2",
}
# Nearest binary64 approximations, bracketed independently in test_oracle.py.
ROOTS = (
    ("J", 0, 2.404825557695773),
    ("Y", 0, 0.8935769662791675),
    ("Y", 1, 2.197141326031017),
)


@dataclass(frozen=True)
class Case:
    nu: float
    n: int
    z: complex
    label: str

    def describe(self):
        return (
            f"{self.label}: nu={float(self.nu).hex()}, n={self.n}, "
            f"z=({float(self.z.real).hex()}, {float(self.z.imag).hex()})"
        )


def fixed_cases():
    for axis in (False, True):
        for sign in (-1, 1):
            for bound, interior in ((0.25, math.inf), (2.5, 0.0)):
                for r in (bound, math.nextafter(bound, interior)):
                    x, y = sign * r, 0.0
                    yield Case(8.3, 0, complex(y, x) if axis else complex(x, y), "edge")
    for sx in (-1, 1):
        for sy in (-1, 1):
            for n in (0, 4, 8):
                yield Case(float(n) + 0.5, 0, complex(sx * 2.5, sy * 2.5), "corner")
            yield Case(7.5, 0, complex(sx * TINY, sy * 0.25), "tiny real")
    for nu in (0.0, -0.0, 1.0, 2.5, 8.3, 8.0 + LAST_ORDER):
        for y in (0.0, -0.0, TINY, -TINY, 2.0**-40, -(2.0**-40)):
            yield Case(nu, 0, complex(-0.25, y), "cut")
        for y in (0.0, -0.0):
            yield Case(nu, 0, complex(0.25, y), "small real")
    for nu in (
        TINY,
        2.0**-1022,
        2.0**-100,
        2.0**-53,
        0.1,
        math.nextafter(0.5, 0.0),
        math.nextafter(0.5, 1.0),
        1 - 2.0**-30,
        1 - 2.0**-50,
        LAST_ORDER,
        4.3,
        8 + LAST_ORDER,
    ):
        for z in (0.25 + 0.03j, -0.4 + 0.25j, 0.25 - 0.05j):
            yield Case(nu, 0, z, "real order")
    for family, n, root in ROOTS:
        for r in (math.nextafter(root, 0.0), root, math.nextafter(root, math.inf)):
            for offset in (0.0, TINY, 2.0**-30, -(2.0**-30)):
                yield Case(float(n), 0, complex(r, offset), f"{family} root")
                if family == "J":
                    for s in (-1, 1):
                        yield Case(float(n), 0, complex(offset, s * r), "I root")
    for x in (
        math.nextafter(math.pi / 2, 0.0),
        math.pi / 2,
        math.nextafter(math.pi / 2, math.inf),
    ):
        # Y_(1/2)(z) = -sqrt(2/(pi*z))*cos(z): near full or component cancellation.
        for y in (0.0, 2.0**-30, 0.375, -0.375):
            yield Case(0.5, 0, complex(x, y), "half-order cancellation")


def random_cases(count, seed):
    rng = random.Random(seed)
    for i in range(count):
        # Sample a square-shell face, including strata close to either boundary
        # or axis. Use separate streams for the bounded suite and holdout sweep.
        major = (
            rng.uniform(0.25, 0.5)
            if i % 3 == 0
            else rng.uniform(2.0, 2.5)
            if i % 3 == 1
            else rng.uniform(0.25, 2.5)
        )
        minor = rng.uniform(0.0, major) if i % 4 < 2 else math.ldexp(major, -rng.randint(1, 160))
        x, y = (major, minor) if i % 2 == 0 else (minor, major)
        z = complex(rng.choice((-1, 1)) * x, rng.choice((-1, 1)) * y)
        nu = (i % 9) + rng.random()
        if i % 5 == 0:
            nu = math.ldexp(rng.random(), -rng.randint(1, 160))
        elif i % 5 == 1:
            nu = float(i % 9) + (1 - math.ldexp(1.0, -rng.randint(4, 52)))
        if i % 7 == 0:
            nu = -nu
        yield Case(nu, 0, z, "seeded")


def full_range_cases(family):
    yield Case(9.3, 0, 1 + 0.5j, "former shift limit")
    for x in (-0.0, 0.0):
        for y in (-0.0, 0.0):
            for nu in (0.0, 9.0, TINY, 2.5, -1.0, -2.5):
                yield Case(nu, 0, complex(x, y), "origin")
    for magnitude in (math.nextafter(0.25, 0.0), math.nextafter(2.5, math.inf)):
        for sign in (-1, 1):
            r = sign * magnitude
            for z in (complex(r, 0), complex(0, r), complex(r, -r)):
                yield Case(8.5, 0, z, "outside former square shell")
    for nu, z in (
        (TINY, complex(TINY, -TINY)),
        (0.5, complex(-TINY, -0.0)),
        (-0.5, complex(0.0, TINY)),
        (2.5, complex(TINY, TINY)),
        (1.0, complex(TINY)),  # J_1 just below, I_1 just above half a subnormal ulp
        (-1.0, complex(3 * TINY)),
        (1.0, complex(2 * TINY)),
        (1.0, complex(math.nextafter(2**-1021, 0.0))),
        (1.0, complex(2**-1021)),
        (1.0, complex(math.nextafter(2**-1021, math.inf))),
        (20.3, 1e-50 + 2e-51j),
    ):
        yield Case(nu, 0, z, "tiny argument")
    # Straddle e^x overflow, actual output overflow, and gradual underflow.
    for r in (700, 706, 710, 713, 714, 742, 750):
        yield Case(0.3, 0, complex(r), "real exponential boundary")
        yield Case(0.5, 0, complex(0.375, -r), "imaginary exponential boundary")
        if family in {"H1", "H2"}:
            yield Case(0.5, 0, complex(0.375, r), "imaginary exponential boundary")
    for n in (64, 65, 128, 153, 154):
        yield Case(float(n) + 0.25, 0, 1 + 0.5j, "large order / small fixed argument")
    for n in (32, 128, 512, 1024):
        for z in (complex(0.875 * n + 0.25, 1), complex(n + 0.25, -3), complex(1.125 * n + 0.25)):
            yield Case(float(n) + 0.25, 0, z, "large order / turning point")
    for z in (64 - 32j, complex(-128, -0.0), -1e8 + 0.25j):
        yield Case(12.25, 0, z, "large complex argument")
    # These huge-input families have finite FLINT enclosures without evaluating
    # exp(max_float). Include both cut lips for the ordinary Bessel functions.
    for r in (2.0**53, math.nextafter(2.0**53, math.inf), 2.0**100, sys.float_info.max):
        if family == "I":
            yield Case(0.5, 0, complex(0, r), "huge imaginary argument")
        else:
            yield Case(0.5, 0, complex(r), "huge real argument")
        if family in ORDINARY_FAMILIES:
            for y in (0.0, -0.0):
                yield Case(0.5, 0, complex(-r, y), "huge cut argument")
    maximum = sys.float_info.max
    mixed = {
        "J": complex(maximum, -TINY),
        "Y": complex(-maximum, -TINY),
        "I": complex(-TINY, maximum),
        "K": complex(TINY, maximum),
        "H1": complex(maximum, TINY),
        "H2": complex(-maximum, -TINY),
    }
    yield Case(0.5, 0, mixed[family], "huge and subnormal coordinates")
    yield Case(0.5, 0, 1e100 + 1e100j, "huge complex argument")
    if family == "I":
        yield Case(0.3, 0, complex(714.3, math.pi / 4), "finite components above max norm")
    # Adjacent subnormal arguments on either side of a pole-driven overflow.
    pole_edges = {"Y": "0x0.28be60db93910p-1022", "K": "0x0.4000000000000p-1022"}
    if family in pole_edges:
        r = float.fromhex(pole_edges[family])
        for x in (r, math.nextafter(r, math.inf)):
            yield Case(1.0, 0, complex(x), "adjacent pole overflow boundary")
    # Neighbors independently classified by FLINT as finite and out of range.
    for f, lower in (("I", "0x1.64fe55165a323p+9"), ("K", "0x1.7306efbfeda1ap+9")):
        if f == family:
            r = float.fromhex(lower)
            for x in (r, math.nextafter(r, math.inf)):
                yield Case(0.3, 0, complex(x), "adjacent output range boundary")
    max_order = float(2**53 - 1)
    yield Case(max_order, 0, 0j, "origin at largest real order")
    yield Case(-max_order, 0, 0j, "origin at most negative real order")
    if family in {"J", "I"}:
        yield Case(max_order, 0, 1 + 0.5j, "largest real order")
        yield Case(-max_order, 0, 1 + 0.5j, "most negative real order")


def negative_order_cases(family):
    orders = (
        -0.3,
        -0.5,
        -1.0,
        -1.5,
        -2.0,
        -2.7,
        -4.5,
        -10.0,
        -27.5,
        -28.25,
        -100.5,
        -500.25,
    )
    points = (
        0.0j,
        1.2 + 0.4j,
        1.2 - 0.4j,
        complex(-1.5, 0.0),
        complex(-1.5, -0.0),
        20.0 + 5.0j,
        complex(-20.0, -0.0),
        200.0 + 10.0j,
    )
    for nu in (-TINY, -(2.0**-100), -(2.0**-52)):
        for z in (0.0j, complex(-0.25, 0.0), complex(-0.25, -0.0), 1.2 + 0.4j):
            yield Case(nu, 0, z, "tiny negative order")
    for nu in orders:
        for z in points:
            yield Case(nu, 0, z, "negative order")
    # Negative order at turning point
    z_tp = 500.25 + 2.0j if family in ORDINARY_FAMILIES else 2.0 + 500.25j
    yield Case(-500.25, 0, z_tp, "negative turning point")


def full_range_sequences():
    for nu, z, length in (
        (0.3, 1 + 0.5j, 10),
        (0.25, 32 + 0.25j, 33),
        (-3.3, 1 + 0.5j, 10),
        (-3.0, complex(-1.5, -0.0), 8),
        (-0.5, 2.0 + 1.0j, 8),
        (0.5, 1e-80 + 0j, 3),
        (0.5, 1e-80 + 0j, 6),  # a nonrepresentable tail follows the same regular columns
        (0.0, 0j, 257),
        (-2.0, 0j, 5),
        (-1.5, 0j, 5),
        (0.3, 0j, 0),
        (TINY, 1.5 + 0.25j, 9),
    ):
        yield Case(nu, 0, z, "full-range sequence"), length


def rejected_cases():
    for nu in (
        -(2.0**53),
        2.0**53,
        -1e20,
        1e20,
        -math.inf,
        math.inf,
        math.nan,
    ):
        yield Case(nu, 0, 1 + 0.5j, "bad order")
    for bad in (-math.inf, math.inf, math.nan):
        for z in (complex(bad, 1), complex(1, bad)):
            yield Case(0.5, 0, z, "nonfinite coordinate")


def lip_cases(family):
    # At integer order Y/K have a large jump and J/I do not; at half order
    # J/I have a large jump. All selected sign checks are far from zero.
    nu = 0.5 if family in {"J", "I", "H1", "H2"} else 0.0
    for n in (0, 1):
        for y in (0.0, -0.0, TINY, -TINY):
            yield Case(nu + n, 0, complex(-1.5, y), "distinct lips")


def expected_lip_sign(family, case):
    # At r=1.5, J_0, J_1, J_(1/2), J_(3/2), and all I are positive.
    factor = -1 if family == "K" or (family != "K" and 1.0 <= case.nu < 2.0) else 1
    return factor * math.copysign(1.0, case.z.imag)
