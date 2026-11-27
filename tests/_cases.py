import math
import random
from dataclasses import dataclass

TINY = math.ulp(0.0)
LAST_ORDER = math.nextafter(1.0, 0.0)
FAMILIES = ("J", "Y", "I", "K")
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
                    yield Case(0.3, 8, complex(y, x) if axis else complex(x, y), "edge")
    for sx in (-1, 1):
        for sy in (-1, 1):
            for n in (0, 4, 8):
                yield Case(LAST_ORDER, n, complex(sx * 2.5, sy * 2.5), "corner")
            yield Case(0.5, 7, complex(sx * TINY, sy * 0.25), "tiny real")
    for nu, n in ((0.0, 0), (-0.0, 1), (0.5, 2), (0.3, 8), (LAST_ORDER, 8), (TINY, 8)):
        for y in (0.0, -0.0, TINY, -TINY, 2.0**-40, -(2.0**-40)):
            yield Case(nu, n, complex(-0.25, y), "cut")
        for y in (0.0, -0.0):
            yield Case(nu, n, complex(0.25, y), "small real")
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
    ):
        for n, z in ((0, 0.25 + 0.03j), (1, -0.4 + 0.25j), (8, 0.25 - 0.05j)):
            yield Case(nu, n, z, "split order")
    for family, n, root in ROOTS:
        for r in (math.nextafter(root, 0.0), root, math.nextafter(root, math.inf)):
            for offset in (0.0, TINY, 2.0**-30, -(2.0**-30)):
                yield Case(0.0, n, complex(r, offset), f"{family} root")
                if family == "J":
                    for s in (-1, 1):
                        yield Case(0.0, n, complex(offset, s * r), "I root")
    for x in (
        math.nextafter(math.pi / 2, 0.0),
        math.pi / 2,
        math.nextafter(math.pi / 2, math.inf),
    ):
        # Y_(1/2)(z) = -sqrt(2/(pi*z))*cos(z): near full or component cancellation.
        for y in (0.0, 2.0**-30, 0.375, -0.375):
            yield Case(0.5, 0, complex(x, y), "half-order cancellation")


def random_cases(count, seed):
    rng = random.Random(seed)  # noqa: S311 - reproducible numerical cases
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
        minor = (
            rng.uniform(0.0, major)
            if i % 4 < 2
            else math.ldexp(major, -rng.randint(1, 160))
        )
        x, y = (major, minor) if i % 2 == 0 else (minor, major)
        z = complex(rng.choice((-1, 1)) * x, rng.choice((-1, 1)) * y)
        nu = rng.random()
        if i % 5 == 0:
            nu = math.ldexp(nu, -rng.randint(1, 160))
        elif i % 5 == 1:
            nu = 1 - math.ldexp(1.0, -rng.randint(4, 53))
        yield Case(nu, i % 9, z, "seeded")


def rejected_cases():
    for n in (-(2**63), -1, 9, 2**63 - 1):
        yield Case(0.3, n, 1 + 0.5j, "bad shift")
    for nu in (
        -TINY,
        -1.0,
        1.0,
        math.nextafter(1.0, math.inf),
        -math.inf,
        math.inf,
        math.nan,
    ):
        yield Case(nu, 1, 1 + 0.5j, "bad order")
    for x in (-0.0, 0.0):
        for y in (-0.0, 0.0):
            yield Case(0.0, 0, complex(x, y), "origin")
    for magnitude in (math.nextafter(0.25, 0.0), math.nextafter(2.5, math.inf)):
        for sign in (-1, 1):
            r = sign * magnitude
            for z in (complex(r, 0), complex(0, r), complex(r, -r)):
                yield Case(0.5, 8, z, "outside square shell")
    for bad in (-math.inf, math.inf, math.nan):
        for z in (complex(bad, 1), complex(1, bad)):
            yield Case(0.5, 8, z, "nonfinite coordinate")


def lip_cases(family):
    # At integer order Y/K have a large jump and J/I do not; at half order
    # J/I have a large jump. All selected sign checks are far from zero.
    nu = 0.5 if family in ("J", "I") else 0.0
    for n in (0, 1):
        for y in (0.0, -0.0, TINY, -TINY):
            yield Case(nu, n, complex(-1.5, y), "distinct lips")


def expected_lip_sign(family, case):
    # At r=1.5, J_0, J_1, J_(1/2), J_(3/2), and all I are positive.
    factor = -1 if family == "K" or (family != "K" and case.n == 1) else 1
    return factor * math.copysign(1.0, case.z.imag)
