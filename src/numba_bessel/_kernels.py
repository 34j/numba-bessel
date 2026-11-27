import math

import numpy as np

J, Y, I, K = 0, 1, 2, 3  # noqa: E741 (Bessel family I)
OK, OUT_OF_DOMAIN, NUMERICAL_FAILURE = 0, 1, 2
_NAN = complex(math.nan, math.nan)
_TERMS = 48
_EULER = 0.5772156649015329
# ζ(m)/m, m=2,...,53, rounded from high precision. The remaining
# log-gamma tail on |mu| <= 1/2 is below binary64 rounding error.
_ZETA = (
    0.8224670334241132,
    0.40068563438653143,
    0.27058080842778454,
    0.20738555102867398,
    0.1695571769974082,
    0.1440498967688461,
    0.12550966952474304,
    0.11133426586956469,
    0.1000994575127818,
    0.09095401714582904,
    0.083353840546109,
    0.0769325164113522,
    0.07143294629536133,
    0.06666870588242046,
    0.06250095514121304,
    0.058823978658684585,
    0.055555767627403614,
    0.05263167937961666,
    0.05000004769810169,
    0.047619070330142226,
    0.04545455629320467,
    0.04347826605304026,
    0.04166666915034121,
    0.04000000119214014,
    0.03846153903467518,
    0.037037037312989324,
    0.035714285847333355,
    0.034482758684919304,
    0.03333333336437758,
    0.03225806453115042,
    0.03125000000727597,
    0.030303030306558044,
    0.029411764707594344,
    0.02857142857226011,
    0.027777777778181998,
    0.027027027027223673,
    0.02631578947377995,
    0.025641025641072283,
    0.025000000000022737,
    0.024390243902450117,
    0.023809523809529224,
    0.023255813953491015,
    0.02272727272727402,
    0.022222222222222855,
    0.021739130434782917,
    0.021276595744681003,
    0.02083333333333341,
    0.02040816326530616,
    0.020000000000000018,
    0.019607843137254912,
    0.019230769230769235,
    0.01886792452830189,
)


def _build(compile_fn):
    """Bind the same Python bodies to CPU or CUDA device dispatchers."""

    @compile_fn
    def gamma_parts(mu):
        # -log gamma(1+mu) = even + mu*odd.
        t = mu * mu
        even = 0.0
        odd = 0.0
        for i in range(50, -1, -2):
            even = _ZETA[i] + t * even
            odd = _ZETA[i + 1] + t * odd
        return -t * even, _EULER + t * odd

    @compile_fn
    def atanhc(t):
        if abs(t) >= 0.125:
            return (math.log1p(t) - math.log1p(-t)) / (2.0 * t)
        q = t * t
        a = 0.0
        for k in range(8, 0, -1):
            a = 1.0 / (2 * k + 1) + q * a
        return 1.0 + q * a

    @compile_fn
    def sinhc_cosh(z):
        if abs(z.real) + abs(z.imag) <= 0.5:
            q = z * z
            s = 1.0 + 0.0j
            c = 1.0 + 0.0j
            for k in range(8, 0, -1):
                s = 1.0 + q * s / ((2 * k) * (2 * k + 1))
                c = 1.0 + q * c / ((2 * k - 1) * (2 * k))
            return s, c
        x, y = z.real, z.imag
        sh, ch = math.sinh(x), math.cosh(x)
        si, co = math.sin(y), math.cos(y)
        return complex(sh * co, ch * si) / z, complex(ch * co, sh * si)

    @compile_fn
    def phase(mu, j, s):
        angle = s * (math.pi / 2) * mu
        c, d = math.cos(angle), math.sin(angle)
        q = j % 4
        if q == 1:
            return complex(-s * d, s * c)
        if q == 2:
            return complex(-c, -d)
        if q == 3:
            return complex(s * d, -s * c)
        return complex(c, d)

    @compile_fn
    def full_phase(mu, j, s):
        if mu == 0.5:
            c, d = 0.0, float(s)
        else:
            angle = s * math.pi * mu
            c, d = math.cos(angle), math.sin(angle)
        if j % 2:
            c, d = -c, -d
        return complex(c, d)

    @compile_fn
    def i_series(v, mu, j, pref):
        term = 1.0 + 0.0j
        total = term
        corr = 0.0j
        for k in range(1, _TERMS):
            term *= v / (k * ((k + j) + mu))
            delta = term - corr
            new = total + delta
            corr = (new - total) - delta
            total = new
        return pref * total

    @compile_fn
    def k_seeds(w, v, mu, even, d):
        h = 1.0 + 0.0j
        total = 0.0j
        deriv = 0.0j
        tc = 0.0j
        dc = 0.0j
        for k in range(_TERMS):
            if k:
                t = mu / k
                even -= 0.5 * math.log1p(-(t * t))
                d -= atanhc(t) / k
                h *= v / (k * k)
            sc, ch = sinhc_cosh(mu * d)
            term = d * sc
            scale = h * math.exp(even)
            delta = scale * term - tc
            new = total + delta
            tc = (new - total) - delta
            total = new
            delta = scale * (2 * k * term + ch) - dc
            new = deriv + delta
            dc = (new - deriv) - delta
            deriv = new
        t = math.pi * mu
        sinc = (1.0 - t * t / 6.0) if abs(t) < 1e-4 else math.sin(t) / t
        k0 = -total / sinc
        k1 = (mu * k0 + deriv / sinc) / w
        return k0, k1

    @compile_fn
    def fail(out, row, status):
        for col in range(out.shape[1]):
            out[row, col] = _NAN
        return status

    @compile_fn
    def fill(kind, nu, z, first, out, row):
        nu = np.float64(nu)
        x, y = np.float64(z.real), np.float64(z.imag)
        n_out = out.shape[1]
        r = max(abs(x), abs(y))
        if (
            (kind != J and kind != Y and kind != I and kind != K)
            or not (0.0 <= nu < 1.0)
            or not math.isfinite(x)
            or not math.isfinite(y)
            or not (0.25 <= r <= 2.5)
            or not (1 <= n_out <= 9)
            or not (0 <= first <= 9 - n_out)
        ):
            return fail(out, row, OUT_OF_DOMAIN)

        left = x < 0.0
        lip = -1 if math.copysign(1.0, y) < 0.0 else 1
        qx, qy = (-x, -y) if left else (x, y)
        ordinary = kind == J or kind == Y
        turn = -1 if math.copysign(1.0, qy) < 0.0 else 1
        w = complex(turn * qy, -turn * qx) if ordinary else complex(qx, qy)
        half = 0.5 * w
        v = half * half
        log_half = complex(
            math.log(math.hypot(w.real, w.imag) * 0.5), math.atan2(w.imag, w.real)
        )
        shift = 1 if nu > 0.5 else 0
        mu = nu - shift
        j0 = first + shift
        even, odd = gamma_parts(mu)
        want_i = kind != K or left
        want_k = kind == K or kind == Y
        pref = 0.0j
        km, kn = 0.0j, 0.0j
        if want_i:
            p = mu * log_half.imag
            mag = math.exp(even + mu * (odd + log_half.real))
            pref = mag * complex(math.cos(p), math.sin(p))
        if want_k:
            km, kn = k_seeds(w, v, mu, even, log_half + odd)
        if want_i:
            for j in range(j0):
                pref *= half / ((j + 1) + mu)

        ki = 0
        prev = 0.0j
        for col in range(n_out):
            j = j0 + col
            if want_k:
                while ki < j:
                    next_value = kn if ki == 0 else prev + (2.0 * (ki + mu) / w) * km
                    prev, km = km, next_value
                    ki += 1
            iv = i_series(v, mu, j, pref) if want_i else 0.0j
            p = full_phase(mu, j, lip) if left else 1.0 + 0.0j
            if ordinary:
                pr = phase(mu, j, turn)
                jv = pr * iv
                if kind == J:
                    value = p * jv if left else jv
                else:
                    yv = (turn * 1j) * jv - (2.0 / math.pi) * pr.conjugate() * km
                    value = (
                        p.conjugate() * yv + complex(0.0, 2 * lip * p.real) * jv
                        if left
                        else yv
                    )
            elif kind == I:
                value = p * iv if left else iv
            else:
                value = p.conjugate() * km - (math.pi * lip * 1j) * iv if left else km
            if x > 0.0 and y == 0.0:
                value = complex(value.real, 0.0)
            if not (math.isfinite(value.real) and math.isfinite(value.imag)):
                return fail(out, row, NUMERICAL_FAILURE)
            out[row, col] = value
            if col + 1 < n_out and want_i:
                pref *= half / ((j + 1) + mu)
        return OK

    return fill
