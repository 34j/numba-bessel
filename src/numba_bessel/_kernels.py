import cmath
import math

import numpy as np

from ._constants import (
    _AB_STRIDE,
    _AB_TAYLOR,
    _AI_C1_HI,
    _AI_C1_LO,
    _AI_C2_HI,
    _AI_C2_LO,
    _AIRY_A,
    _C2M23_HI,
    _C2M23_LO,
    _C2P13_HI,
    _EULER,
    _LN2_HI,
    _LN2_LO,
    _MIN_SUBNORMAL,
    _NAN,
    _ORDER_LIMIT,
    _PI2_HI,
    _PI2_LO,
    _PI_HI,
    _PI_LO,
    _REANCHOR,
    _SQRT2_2_HI,
    _SQRT2_2_LO,
    _SQRT3_2_HI,
    _SQRT3_2_LO,
    _TERMS,
    _TILE,
    _TWOPI_0,
    _TWOPI_1,
    _TWOPI_2,
    _TWOPI_3,
    _U_FLAT,
    _U_OFFSETS,
    _ZERO,
    _ZETA,
    H1,
    H2,
    NUMERICAL_FAILURE,
    OK,
    OUT_OF_DOMAIN,
    RANGE_ERROR,
    SINGULAR,
    I,
    J,
    K,
    Y,
)


def _native_offset(first):
    return first


def _register_offset(overload, types):
    @overload(_native_offset)
    def type_offset(first):
        if isinstance(first, (types.Integer, types.Omitted)):
            return lambda first: first
        return lambda first: -1  # noqa: ARG005 (overload signature must match)


def _build(compile_fn, *, cuda_libdevice=None):
    """Bind the same Python bodies to CPU or CUDA device dispatchers."""

    @compile_fn
    def gamma_parts(mu):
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
    def sinhc(z):
        if abs(z.real) + abs(z.imag) <= 0.5:
            q = z * z
            s = 1.0 + 0.0j
            for k in range(8, 0, -1):
                s = 1.0 + q * s / ((2 * k) * (2 * k + 1))
            return s
        x, y = z.real, z.imag
        return complex(math.sinh(x) * math.cos(y), math.cosh(x) * math.sin(y)) / z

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
        if mu > 0.25:
            a = math.pi * (0.5 - mu)
            c, d = math.sin(a), float(s) * math.cos(a)
        elif mu < -0.25:
            a = math.pi * (0.5 + mu)
            c, d = math.sin(a), -float(s) * math.cos(a)
        else:
            angle = s * math.pi * mu
            c, d = math.cos(angle), math.sin(angle)
        if j % 2:
            c, d = -c, -d
        return complex(c, d)

    if cuda_libdevice is not None:

        @compile_fn
        def two_sum(a, b):
            af = float(a)
            bf = float(b)
            s = cuda_libdevice.dadd_rn(af, bf)
            v = cuda_libdevice.dadd_rn(s, -af)
            return s, cuda_libdevice.dadd_rn(
                cuda_libdevice.dadd_rn(af, -cuda_libdevice.dadd_rn(s, -v)),
                cuda_libdevice.dadd_rn(bf, -v),
            )

        @compile_fn
        def two_prod(a, b):
            af = float(a)
            bf = float(b)
            p = cuda_libdevice.dmul_rn(af, bf)
            return p, cuda_libdevice.fma_rn(af, bf, -p)

        @compile_fn
        def dd_add(ah, al, bh, bl):
            sh, sl = two_sum(ah, bh)
            th, tl = two_sum(al, bl)
            sl = cuda_libdevice.dadd_rn(sl, th)
            sh, sl = two_sum(sh, sl)
            sl = cuda_libdevice.dadd_rn(sl, tl)
            return two_sum(sh, sl)

        @compile_fn
        def dd_mul(ah, al, bh, bl):
            ph, pl = two_prod(ah, bh)
            pl = cuda_libdevice.fma_rn(
                float(ah), float(bl), cuda_libdevice.fma_rn(float(al), float(bh), pl)
            )
            return two_sum(ph, pl)

    else:

        @compile_fn
        def two_sum(a, b):
            s = a + b
            v = s - a
            return s, (a - (s - v)) + (b - v)

        @compile_fn
        def two_prod(a, b):
            p = a * b
            ca = 134217729.0 * a
            cb = 134217729.0 * b
            ah = ca - (ca - a)
            bh = cb - (cb - b)
            al = a - ah
            bl = b - bh
            return p, ((ah * bh - p) + ah * bl + al * bh) + al * bl

        @compile_fn
        def dd_add(ah, al, bh, bl):
            sh, sl = two_sum(ah, bh)
            th, tl = two_sum(al, bl)
            sl += th
            sh, sl = two_sum(sh, sl)
            sl += tl
            return two_sum(sh, sl)

        @compile_fn
        def dd_mul(ah, al, bh, bl):
            ph, pl = two_prod(ah, bh)
            pl += ah * bl + al * bh
            return two_sum(ph, pl)

    @compile_fn
    def dd_div(ah, al, bh, bl):
        q1 = ah / bh
        ph, pl = dd_mul(q1, 0.0, bh, bl)
        rh, rl = dd_add(ah, al, -ph, -pl)
        q2 = (rh + rl) / bh
        return two_sum(q1, q2)

    @compile_fn
    def dd_sqrt(ah, al):
        if ah <= 0.0:
            return 0.0, 0.0
        m, e = math.frexp(ah)
        sl = math.ldexp(al, -e)
        if e % 2 != 0:
            m *= 2.0
            sl *= 2.0
            e -= 1
        x = math.sqrt(m)
        ph, pl = two_prod(x, x)
        rh, rl = dd_add(m, sl, -ph, -pl)
        yh, yl = two_sum(x, (rh + rl) / (2.0 * x))
        half_e = e // 2
        return math.ldexp(yh, half_e), math.ldexp(yl, half_e)

    @compile_fn
    def dd_exp(ah, al):
        k = round(ah / _LN2_HI)
        kh, kl = dd_mul(float(k), 0.0, _LN2_HI, _LN2_LO)
        rh, rl = dd_add(ah, al, -kh, -kl)
        rh *= 0.0625
        rl *= 0.0625
        sh, sl = 1.0, 0.0
        th, tl = 1.0, 0.0
        for m in range(1, 16):
            th, tl = dd_mul(th, tl, rh, rl)
            th, tl = dd_div(th, tl, float(m), 0.0)
            sh, sl = dd_add(sh, sl, th, tl)
        for _ in range(4):
            sh, sl = dd_mul(sh, sl, sh, sl)
        ki = int(k)
        return math.ldexp(sh, ki), math.ldexp(sl, ki)

    @compile_fn
    def dd_log(ah, al):
        m, e = math.frexp(ah)
        ml = math.ldexp(al, -e)
        y = math.log(m)
        eh, el = dd_exp(-y, 0.0)
        ph, pl = dd_mul(m, ml, eh, el)
        dh, dl = dd_add(ph, pl, -1.0, 0.0)
        d2h, d2l = dd_mul(dh, dl, dh, dl)
        lh, ll = dd_add(dh, dl, -0.5 * d2h, -0.5 * d2l)
        lh, ll = dd_add(y, 0.0, lh, ll)
        kh, kl = dd_mul(float(e), 0.0, _LN2_HI, _LN2_LO)
        return dd_add(lh, ll, kh, kl)

    @compile_fn
    def dd_atan_unit(ah, al):
        # 0 <= a <= 1
        for _ in range(3):
            a2h, a2l = dd_mul(ah, al, ah, al)
            s1h, s1l = dd_add(1.0, 0.0, a2h, a2l)
            sh, sl = dd_sqrt(s1h, s1l)
            dh, dl = dd_add(1.0, 0.0, sh, sl)
            ah, al = dd_div(ah, al, dh, dl)
        a2h, a2l = dd_mul(ah, al, ah, al)
        sh, sl = ah, al
        th, tl = ah, al
        for m in range(1, 17):
            th, tl = dd_mul(th, tl, -a2h, -a2l)
            qh, ql = dd_div(th, tl, float(2 * m + 1), 0.0)
            sh, sl = dd_add(sh, sl, qh, ql)
        return sh * 8.0, sl * 8.0

    @compile_fn
    def dd_atan2(yh, yl, xh, xl):
        axh, axl = (-xh, -xl) if xh < 0.0 else (xh, xl)
        ayh, ayl = (-yh, -yl) if yh < 0.0 else (yh, yl)
        if axh == 0.0 and ayh == 0.0:
            return 0.0, 0.0
        if axh >= ayh:
            qh, ql = dd_div(ayh, ayl, axh, axl)
            th, tl = dd_atan_unit(qh, ql)
        else:
            qh, ql = dd_div(axh, axl, ayh, ayl)
            ph, pl = dd_atan_unit(qh, ql)
            th, tl = dd_add(_PI2_HI, _PI2_LO, -ph, -pl)
        if xh < 0.0:
            th, tl = dd_add(_PI_HI, _PI_LO, -th, -tl)
        if yh < 0.0:
            th, tl = -th, -tl
        return th, tl

    @compile_fn
    def dd_sincos_reduced(yh, yl):
        k = float(math.floor(yh / _TWOPI_0 + 0.5))
        p0h, p0l = two_prod(k, _TWOPI_0)
        p1h, p1l = two_prod(k, _TWOPI_1)
        p2h, p2l = two_prod(k, _TWOPI_2)
        p3 = k * _TWOPI_3
        rh, rl = dd_add(yh, yl, -p0h, -p0l)
        rh, rl = dd_add(rh, rl, -p1h, -p1l)
        rh, rl = dd_add(rh, rl, -p2h, -p2l)
        rh, rl = dd_add(rh, rl, -p3, 0.0)
        ang = rh + rl
        return math.cos(ang), math.sin(ang)

    @compile_fn
    def cdd_add(ar, arl, ai, ail, br, brl, bi, bil):
        rr, rrl = dd_add(ar, arl, br, brl)
        ri, ril = dd_add(ai, ail, bi, bil)
        return rr, rrl, ri, ril

    @compile_fn
    def cdd_mul(ar, arl, ai, ail, br, brl, bi, bil):
        p1h, p1l = dd_mul(ar, arl, br, brl)
        p2h, p2l = dd_mul(ai, ail, bi, bil)
        rr, rrl = dd_add(p1h, p1l, -p2h, -p2l)
        q1h, q1l = dd_mul(ar, arl, bi, bil)
        q2h, q2l = dd_mul(ai, ail, br, brl)
        ri, ril = dd_add(q1h, q1l, q2h, q2l)
        return rr, rrl, ri, ril

    @compile_fn
    def cdd_div(ar, arl, ai, ail, br, brl, bi, bil):
        scale = max(abs(br), abs(bi))
        _, e = math.frexp(scale)
        sar, sarl = math.ldexp(ar, -e), math.ldexp(arl, -e)
        sai, sail = math.ldexp(ai, -e), math.ldexp(ail, -e)
        sbr, sbrl = math.ldexp(br, -e), math.ldexp(brl, -e)
        sbi, sbil = math.ldexp(bi, -e), math.ldexp(bil, -e)
        d1h, d1l = dd_mul(sbr, sbrl, sbr, sbrl)
        d2h, d2l = dd_mul(sbi, sbil, sbi, sbil)
        dh, dl = dd_add(d1h, d1l, d2h, d2l)
        n1h, n1l = dd_mul(sar, sarl, sbr, sbrl)
        n2h, n2l = dd_mul(sai, sail, sbi, sbil)
        nr, nrl = dd_add(n1h, n1l, n2h, n2l)
        m1h, m1l = dd_mul(sai, sail, sbr, sbrl)
        m2h, m2l = dd_mul(sar, sarl, sbi, sbil)
        ni, nil = dd_add(m1h, m1l, -m2h, -m2l)
        rr, rrl = dd_div(nr, nrl, dh, dl)
        ri, ril = dd_div(ni, nil, dh, dl)
        return rr, rrl, ri, ril

    @compile_fn
    def cdd_sqrt(xr, xrl, xi, xil):
        if xr == 0.0 and xrl == 0.0 and xi == 0.0 and xil == 0.0:
            return 0.0, 0.0, 0.0, 0.0
        if xi == 0.0 and xil == 0.0:
            if xr >= 0.0:
                sr, srl = dd_sqrt(xr, xrl)
                return sr, srl, 0.0, 0.0
            si, sil = dd_sqrt(-xr, -xrl)
            return 0.0, 0.0, si, sil
        _, e = math.frexp(max(abs(xr), abs(xi)))
        ee = e - (e % 2)
        sxr, sxrl = math.ldexp(xr, -ee), math.ldexp(xrl, -ee)
        sxi, sxil = math.ldexp(xi, -ee), math.ldexp(xil, -ee)
        xr2h, xr2l = dd_mul(sxr, sxrl, sxr, sxrl)
        xi2h, xi2l = dd_mul(sxi, sxil, sxi, sxil)
        r2h, r2l = dd_add(xr2h, xr2l, xi2h, xi2l)
        mh, ml = dd_sqrt(r2h, r2l)
        if sxr >= 0.0:
            sh, sl = dd_add(mh, ml, sxr, sxrl)
            hh, hl = dd_mul(0.5, 0.0, sh, sl)
            ur, url = dd_sqrt(hh, hl)
            ui, uil = dd_div(sxi, sxil, 2.0 * ur, 2.0 * url)
        else:
            sh, sl = dd_add(mh, ml, -sxr, -sxrl)
            hh, hl = dd_mul(0.5, 0.0, sh, sl)
            u_abs, u_absl = dd_sqrt(hh, hl)
            if sxi < 0.0 or (sxi == 0.0 and sxil < 0.0):
                ui, uil = -u_abs, -u_absl
            else:
                ui, uil = u_abs, u_absl
            ur, url = dd_div(sxi, sxil, 2.0 * ui, 2.0 * uil)
        he = ee // 2
        return math.ldexp(ur, he), math.ldexp(url, he), math.ldexp(ui, he), math.ldexp(uil, he)

    @compile_fn
    def cdd_log(xr, xrl, xi, xil):
        _, e = math.frexp(max(abs(xr), abs(xi)))
        sxr, sxrl = math.ldexp(xr, -e), math.ldexp(xrl, -e)
        sxi, sxil = math.ldexp(xi, -e), math.ldexp(xil, -e)
        xr2h, xr2l = dd_mul(sxr, sxrl, sxr, sxrl)
        xi2h, xi2l = dd_mul(sxi, sxil, sxi, sxil)
        r2h, r2l = dd_add(xr2h, xr2l, xi2h, xi2l)
        lg_h, lg_l = dd_log(r2h, r2l)
        lrh, lrl = dd_mul(0.5, 0.0, lg_h, lg_l)
        eh, el = dd_mul(float(e), 0.0, _LN2_HI, _LN2_LO)
        reh, rel = dd_add(lrh, lrl, eh, el)
        imh, iml = dd_atan2(sxi, sxil, sxr, sxrl)
        return reh, rel, imh, iml

    @compile_fn
    def cdd_cbrt(xr, xrl, xi, xil):
        if xr == 0.0 and xrl == 0.0 and xi == 0.0 and xil == 0.0:
            return 0.0, 0.0, 0.0, 0.0
        _, e = math.frexp(max(abs(xr), abs(xi)))
        e3 = e // 3
        ee = 3 * e3
        sxr, sxrl = math.ldexp(xr, -ee), math.ldexp(xrl, -ee)
        sxi, sxil = math.ldexp(xi, -ee), math.ldexp(xil, -ee)
        ang = math.atan2(sxi, sxr) / 3.0
        mag = math.exp(math.log(math.hypot(sxr, sxi)) / 3.0)
        wr, wrl = mag * math.cos(ang), 0.0
        wi, wi_l = mag * math.sin(ang), 0.0
        for _ in range(3):
            w2r, w2rl, w2i, w2il = cdd_mul(wr, wrl, wi, wi_l, wr, wrl, wi, wi_l)
            qr, qrl, qi, qil = cdd_div(sxr, sxrl, sxi, sxil, w2r, w2rl, w2i, w2il)
            nr, nrl, ni, nil = cdd_add(2.0 * wr, 2.0 * wrl, 2.0 * wi, 2.0 * wi_l, qr, qrl, qi, qil)
            wr, wrl = dd_div(nr, nrl, 3.0, 0.0)
            wi, wi_l = dd_div(ni, nil, 3.0, 0.0)
        return math.ldexp(wr, e3), math.ldexp(wrl, e3), math.ldexp(wi, e3), math.ldexp(wi_l, e3)

    @compile_fn
    def i_series(v, mu, j, pref, count):
        term = 1.0 + 0.0j
        total = term
        corr = 0.0j
        for k in range(1, count):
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
            term = d * sinhc(mu * d)
            scale = h * math.exp(even)
            delta = scale * term - tc
            new = total + delta
            tc = (new - total) - delta
            total = new
            a, b = -mu * d.real, -mu * d.imag
            slope = math.exp(a) * complex(math.cos(b), math.sin(b))
            delta = scale * (2 * k * term + slope) - dc
            new = deriv + delta
            dc = (new - deriv) - delta
            deriv = new
        t = math.pi * mu
        sinc = (1.0 - t * t / 6.0) if abs(t) < 1e-4 else math.sin(t) / t
        k0 = -total / sinc
        r = max(abs(w.real), abs(w.imag))
        unit = complex(w.real / r, w.imag / r)
        if r < 2.0**-500:
            m_r, _ = math.frexp(r)
            d1 = (deriv / sinc) / (m_r * unit)
            return k0, d1
        d1 = (deriv / sinc) / unit
        return k0, complex(d1.real / r, d1.imag / r)

    @compile_fn
    def inv_gamma_small(a):
        shift = 0 if a <= 1.5 else 1
        mu = a - (1 + shift)
        e, o = gamma_parts(mu)
        g = math.exp(e + mu * o)
        if shift:
            g /= a - 1.0
        return g

    @compile_fn
    def k_integral_pair_scaled(w, inv, a0, a1):
        h = 0.20
        s0 = -20.0
        c1_0 = 0.5 * (a0 - 1.0) * inv - 1.0
        tot0 = complex(math.exp(a0 * s0) / (math.exp(a0 * h) - 1.0), 0.0) + c1_0 * (
            math.exp((a0 + 1.0) * s0) / (math.exp((a0 + 1.0) * h) - 1.0)
        )
        c1_1 = 0.5 * (a1 - 1.0) * inv - 1.0
        tot1 = complex(math.exp(a1 * s0) / (math.exp(a1 * h) - 1.0), 0.0) + c1_1 * (
            math.exp((a1 + 1.0) * s0) / (math.exp((a1 + 1.0) * h) - 1.0)
        )
        cor0 = cor1 = _ZERO
        unit_step = a1 == a0 + 1.0
        for k in range(-100, 23):
            s = h * k
            t = math.exp(s)
            p = 1.0 + (0.5 * t) * inv
            log_abs = math.log(math.hypot(p.real, p.imag))
            atan_p = math.atan2(p.imag, p.real)
            th0 = (a0 - 1.0) * atan_p
            m0 = math.exp(a0 * s - t + (a0 - 1.0) * log_abs)
            term0 = m0 * complex(math.cos(th0), math.sin(th0))
            if unit_step:
                term1 = term0 * (t * p)
            else:
                th1 = (a1 - 1.0) * atan_p
                m1 = math.exp(a1 * s - t + (a1 - 1.0) * log_abs)
                term1 = m1 * complex(math.cos(th1), math.sin(th1))
            d0 = term0 - cor0
            n0 = tot0 + d0
            cor0 = (n0 - tot0) - d0
            tot0 = n0
            d1 = term1 - cor1
            n1 = tot1 + d1
            cor1 = (n1 - tot1) - d1
            tot1 = n1
        phi = w.imag + 0.5 * math.atan2(w.imag, w.real)
        pref = (h * math.sqrt(math.pi / (2.0 * abs(w)))) * complex(math.cos(phi), -math.sin(phi))
        return (inv_gamma_small(a0) * pref) * tot0, (inv_gamma_small(a1) * pref) * tot1

    @compile_fn
    def continue_value(kind, iv, kv, mu, j, left, lip, turn, neg):
        if kind == H1 or kind == H2:
            sigma = 1 if kind == H1 else -1
            ph = phase(mu, j, -sigma)
            k_fac = complex(0.0, (-2.0 / math.pi) * float(sigma))
            if lip == sigma:
                return (k_fac * (ph.conjugate() if neg else ph)) * kv
            if not neg:
                return (2.0 * ph) * iv + (k_fac * ph.conjugate()) * kv
            ph_pos = ph.conjugate()
            return (2.0 * ph_pos) * iv + (k_fac * full_phase(mu, j, sigma) * ph_pos) * kv
        p = full_phase(mu, j, lip) if left else 1.0 + 0.0j
        if not neg:
            if kind == J or kind == Y:
                pr = phase(mu, j, turn)
                jv = pr * iv
                if kind == J:
                    return p * jv if left else jv
                yv = (turn * 1j) * jv - (2.0 / math.pi) * pr.conjugate() * kv
                return p.conjugate() * yv + complex(0.0, 2 * lip * p.real) * jv if left else yv
            if kind == I:
                return p * iv if left else iv
            return p.conjugate() * kv - (math.pi * lip * 1j) * iv if left else kv
        if kind == K:
            return p.conjugate() * kv - (math.pi * lip * 1j) * iv if left else kv
        fp1 = full_phase(mu, j, 1)
        if kind == I:
            ci = p.conjugate() if left else 1.0 + 0.0j
            return ci * (iv + ((2.0 / math.pi) * fp1.imag) * kv)
        pr = phase(mu, j, turn)
        if kind == J:
            bp = pr.conjugate() * (p.conjugate() if left else 1.0 + 0.0j)
            return bp * (iv + ((2.0 / math.pi) * fp1.imag) * kv)
        base = (lip * 1j) * iv if left else (turn * 1j) * iv
        y_comb = base - ((2.0 / math.pi) * fp1.real) * kv
        return pr.conjugate() * (p.conjugate() * y_comb if left else y_comb)

    @compile_fn
    def norm_scale(val, sh, sl):
        m = max(abs(val.real), abs(val.imag))
        if m == 0.0:
            return _ZERO, -1e9, 0.0
        _, ev = math.frexp(m)
        vn = complex(math.ldexp(val.real, -ev), math.ldexp(val.imag, -ev))
        nh, nl = dd_mul(float(ev), 0.0, _LN2_HI, _LN2_LO)
        sh2, sl2 = dd_add(sh, sl, nh, nl)
        return vn, sh2, sl2

    @compile_fn
    def continue_value_scaled(kind, iv, sih, sil, kv, skh, skl, mu, parity, left, lip, turn, neg):
        ci = continue_value(kind, 1.0 + 0.0j, 0.0j, mu, parity, left, lip, turn, neg)
        ck = continue_value(kind, 0.0j, 1.0 + 0.0j, mu, parity, left, lip, turn, neg)
        ti = ci * iv
        tk = ck * kv
        has_i = (ti.real != 0.0 or ti.imag != 0.0) and (
            math.isfinite(ti.real) and math.isfinite(ti.imag)
        )
        has_k = (tk.real != 0.0 or tk.imag != 0.0) and (
            math.isfinite(tk.real) and math.isfinite(tk.imag)
        )
        if not has_i and not has_k:
            return _ZERO, 0.0, 0.0, False
        if not has_k:
            vn, sh, sl = norm_scale(ti, sih, sil)
            return vn, sh, sl, False
        if not has_i:
            vn, sh, sl = norm_scale(tk, skh, skl)
            return vn, sh, sl, False
        ti_n, sih_n, sil_n = norm_scale(ti, sih, sil)
        tk_n, skh_n, skl_n = norm_scale(tk, skh, skl)
        ds_h, ds_l = dd_add(sih_n, sil_n, -skh_n, -skl_n)
        if ds_h > 64.0:
            return ti_n, sih_n, sil_n, False
        if ds_h < -64.0:
            return tk_n, skh_n, skl_n, False
        if ds_h >= 0.0:
            fac = math.exp(-(ds_h + ds_l))
            comb = ti_n + tk_n * fac
            mag = max(abs(comb.real), abs(comb.imag))
            ref = max(abs(ti_n.real), abs(ti_n.imag), abs(tk_n.real * fac), abs(tk_n.imag * fac))
            return comb, sih_n, sil_n, mag < 1e-3 * ref
        fac = math.exp(ds_h + ds_l)
        comb = tk_n + ti_n * fac
        mag = max(abs(comb.real), abs(comb.imag))
        ref = max(abs(tk_n.real), abs(tk_n.imag), abs(ti_n.real * fac), abs(ti_n.imag * fac))
        return comb, skh_n, skl_n, mag < 1e-3 * ref

    @compile_fn
    def finalize_scaled(kind, val, sh, sl, x_orig, y_orig):
        if not (math.isfinite(val.real) and math.isfinite(val.imag)):
            return _NAN, NUMERICAL_FAILURE
        val_n, sh_n, sl_n = norm_scale(val, sh, sl)
        if val_n.real == 0.0 and val_n.imag == 0.0:
            return _NAN, NUMERICAL_FAILURE
        if sh_n > 720.0:
            return _NAN, RANGE_ERROR
        if sh_n < -760.0:
            return _NAN, NUMERICAL_FAILURE
        k = int(round(sh_n / _LN2_HI))  # noqa: RUF046 (Numba returns float64)
        kh, kl = dd_mul(float(k), 0.0, _LN2_HI, _LN2_LO)
        rh, rl = dd_add(sh_n, sl_n, -kh, -kl)
        fac = math.exp(rh) * (1.0 + rl)
        re_out = math.ldexp(val_n.real * fac, k)
        im_out = math.ldexp(val_n.imag * fac, k)
        if not (math.isfinite(re_out) and math.isfinite(im_out)):
            return _NAN, RANGE_ERROR
        if re_out == 0.0 and im_out == 0.0:
            return _NAN, NUMERICAL_FAILURE
        if kind < H1 and x_orig > 0.0 and y_orig == 0.0:
            im_out = 0.0
        return complex(re_out, im_out), OK

    @compile_fn
    def eval_u(m, p):
        start = _U_OFFSETS[m]
        stop = _U_OFFSETS[m + 1]
        p2 = p * p
        acc = 0.0 + 0.0j
        for idx in range(start, stop):
            acc = acc * p2 + _U_FLAT[idx]
        return acc * (p**m)

    @compile_fn
    def airy_asymp_sector(z):
        rz = cmath.sqrt(z)
        z14 = cmath.sqrt(rz)
        zeta = (2.0 / 3.0) * z * rz
        inv = 1.0 / zeta
        s_ai = 1.0 + 0.0j
        s_aip = 1.0 + 0.0j
        p = 1.0 + 0.0j
        ak = 1.0
        for k in range(1, 24):
            ak *= ((6 * k - 5) * (6 * k - 3) * (6 * k - 1)) / (216.0 * k * (2 * k - 1))
            p *= -inv
            t_ai = ak * p
            t_aip = -((6 * k + 1) / (6 * k - 1)) * t_ai
            s_ai += t_ai
            s_aip += t_aip
            if abs(t_ai) < 1e-17 and abs(t_aip) < 1e-17:
                break
        c = 0.28209479177387814
        ph = complex(math.cos(zeta.imag), -math.sin(zeta.imag))
        ai = (c / z14) * ph * s_ai
        aip = -(c * z14) * ph * s_aip
        return ai, aip, -zeta.real

    @compile_fn
    def airy_maclaurin_dd(zr, zrl, zi, zil):
        z2r, z2rl, z2i, z2il = cdd_mul(zr, zrl, zi, zil, zr, zrl, zi, zil)
        z3r, z3rl, z3i, z3il = cdd_mul(z2r, z2rl, z2i, z2il, zr, zrl, zi, zil)
        fr, frl, fi, fil = 1.0, 0.0, 0.0, 0.0
        gr, grl, gi, gil = 1.0, 0.0, 0.0, 0.0
        fp_r, fp_rl, fp_i, fp_il = 0.0, 0.0, 0.0, 0.0
        gpr, gprl, gpi, gpil = 0.0, 0.0, 0.0, 0.0
        ur, url, ui, uil = 1.0, 0.0, 0.0, 0.0
        vr, vrl, vi, vil = 1.0, 0.0, 0.0, 0.0
        for k in range(1, 60):
            d1h, d1l = dd_div(1.0, 0.0, float(3 * k - 1), 0.0)
            d2h, d2l = dd_div(1.0, 0.0, float(3 * k), 0.0)
            d3h, d3l = dd_div(1.0, 0.0, float(3 * k + 1), 0.0)
            p1r, p1rl = dd_mul(ur, url, d1h, d1l)
            p1i, p1il = dd_mul(ui, uil, d1h, d1l)
            fp_r, fp_rl, fp_i, fp_il = cdd_add(fp_r, fp_rl, fp_i, fp_il, p1r, p1rl, p1i, p1il)
            p2r, p2rl = dd_mul(vr, vrl, d2h, d2l)
            p2i, p2il = dd_mul(vi, vil, d2h, d2l)
            gpr, gprl, gpi, gpil = cdd_add(gpr, gprl, gpi, gpil, p2r, p2rl, p2i, p2il)

            ffh, ffl = dd_mul(d1h, d1l, d2h, d2l)
            gfh, gfl = dd_mul(d2h, d2l, d3h, d3l)
            ur, url, ui, uil = cdd_mul(ur, url, ui, uil, z3r, z3rl, z3i, z3il)
            ur, url = dd_mul(ur, url, ffh, ffl)
            ui, uil = dd_mul(ui, uil, ffh, ffl)
            vr, vrl, vi, vil = cdd_mul(vr, vrl, vi, vil, z3r, z3rl, z3i, z3il)
            vr, vrl = dd_mul(vr, vrl, gfh, gfl)
            vi, vil = dd_mul(vi, vil, gfh, gfl)

            fr, frl, fi, fil = cdd_add(fr, frl, fi, fil, ur, url, ui, uil)
            gr, grl, gi, gil = cdd_add(gr, grl, gi, gil, vr, vrl, vi, vil)
            if abs(ur) + abs(ui) + abs(vr) + abs(vi) < 1e-34 * (
                abs(fr) + abs(fi) + abs(gr) + abs(gi)
            ):
                break
        gr, grl, gi, gil = cdd_mul(zr, zrl, zi, zil, gr, grl, gi, gil)
        fp_r, fp_rl, fp_i, fp_il = cdd_mul(z2r, z2rl, z2i, z2il, fp_r, fp_rl, fp_i, fp_il)
        gp3r, gp3rl, gp3i, gp3il = cdd_mul(z3r, z3rl, z3i, z3il, gpr, gprl, gpi, gpil)
        gpr, gprl, gpi, gpil = cdd_add(1.0, 0.0, 0.0, 0.0, gp3r, gp3rl, gp3i, gp3il)

        a1r, a1rl = dd_mul(_AI_C1_HI, _AI_C1_LO, fr, frl)
        a1i, a1il = dd_mul(_AI_C1_HI, _AI_C1_LO, fi, fil)
        a2r, a2rl = dd_mul(_AI_C2_HI, _AI_C2_LO, gr, grl)
        a2i, a2il = dd_mul(_AI_C2_HI, _AI_C2_LO, gi, gil)
        air, _, aii, _ = cdd_add(a1r, a1rl, a1i, a1il, -a2r, -a2rl, -a2i, -a2il)

        b1r, b1rl = dd_mul(_AI_C1_HI, _AI_C1_LO, fp_r, fp_rl)
        b1i, b1il = dd_mul(_AI_C1_HI, _AI_C1_LO, fp_i, fp_il)
        b2r, b2rl = dd_mul(_AI_C2_HI, _AI_C2_LO, gpr, gprl)
        b2i, b2il = dd_mul(_AI_C2_HI, _AI_C2_LO, gpi, gpil)
        aipr, _, aipi, _ = cdd_add(b1r, b1rl, b1i, b1il, -b2r, -b2rl, -b2i, -b2il)
        return complex(air, aii), complex(aipr, aipi), 0.0

    @compile_fn
    def airy_scaled(zr, zrl, zi, zil):
        z = complex(zr, zi)
        az = math.hypot(zr, zi)
        ang = abs(math.atan2(zi, zr))
        if az >= 9.0:
            if ang <= (2.0 / 3.0) * math.pi:
                return airy_asymp_sector(z)
            rot_p = complex(-0.5, _SQRT3_2_HI)
            rot_m = complex(-0.5, -_SQRT3_2_HI)
            a1 = ap1 = a2 = ap2 = _ZERO
            s1 = s2 = 0.0
            for b_idx in range(2):
                zb = z * rot_m if b_idx == 0 else z * rot_p
                ab, apb, sb = airy_asymp_sector(zb)
                if b_idx == 0:
                    a1, ap1, s1 = ab, apb, sb
                else:
                    a2, ap2, s2 = ab, apb, sb
            sm = max(s1, s2)
            w1 = math.exp(s1 - sm)
            w2 = math.exp(s2 - sm)
            ai = -rot_m * a1 * w1 - rot_p * a2 * w2
            aip = -rot_p * ap1 * w1 - rot_m * ap2 * w2
            return ai, aip, sm
        if ang <= math.pi / 3.0 and az > 5.5:
            rz = cmath.sqrt(z)
            w = (2.0 / 3.0) * z * rz
            inv = 1.0 / w
            s3 = math.sqrt(3.0)
            k56, k76 = k_integral_pair_scaled(w, inv, 5.0 / 6.0, 7.0 / 6.0)
            ai_h = (rz / (math.pi * s3)) * k56
            aip_h = -(z / (math.pi * s3)) * k76
            return ai_h, aip_h, -w.real
        return airy_maclaurin_dd(zr, zrl, zi, zil)

    @compile_fn
    def debye_sums(t_c, alpha_hi):
        sk = 1.0 + 0.0j
        si_sum = 1.0 + 0.0j
        inv_a = 1.0 / alpha_hi
        ak = inv_a
        sg = -1.0
        for k in range(1, 17):
            tm = eval_u(k, t_c) * ak
            sk += sg * tm
            si_sum += tm
            if abs(tm) < 1e-17:
                break
            ak *= inv_a
            sg = -sg
        return sk, si_sum

    @compile_fn
    def ab_poly(row, zeta_c):
        off = row * _AB_STRIDE
        acc = 0.0 + 0.0j
        for idx in range(off, off + _AB_STRIDE):
            acc = acc * zeta_c + _AB_TAYLOR[idx]
        return acc

    @compile_fn
    def stokes_add(i_hat, k_hat, s_hi, s_lo, mu, parity):
        e2 = math.exp(-2.0 * s_hi) * (1.0 - 2.0 * s_lo)
        return i_hat + (1j * full_phase(mu, parity, 1) / math.pi) * k_hat * e2

    @compile_fn
    def olver_ik(wq, alpha_hi, alpha_lo, mu, parity):
        r = max(wq.real, wq.imag)
        if r > 2.0 * alpha_hi:
            # Case 5A: large-argument Debye in u = alpha / wq, exact wq.imag carrier.
            ur, url, ui, uil = cdd_div(alpha_hi, alpha_lo, 0.0, 0.0, wq.real, 0.0, wq.imag, 0.0)
            u2r, u2rl, u2i, u2il = cdd_mul(ur, url, ui, uil, ur, url, ui, uil)
            o2r, o2rl, o2i, o2il = cdd_add(1.0, 0.0, 0.0, 0.0, u2r, u2rl, u2i, u2il)
            sur, surl, sui, suil = cdd_sqrt(o2r, o2rl, o2i, o2il)
            tr, _, ti, _ = cdd_div(ur, url, ui, uil, sur, surl, sui, suil)
            if abs(ur) + abs(ui) <= 0.1:
                g = 0.5
                sr, srl, si, sil = 0.5, 0.0, 0.0, 0.0
                pwr, pwrl, pwi, pwil = 1.0, 0.0, 0.0, 0.0
                for m in range(1, 18):
                    g *= -(2 * m - 1) / (2 * m + 2)
                    pwr, pwrl, pwi, pwil = cdd_mul(pwr, pwrl, pwi, pwil, u2r, u2rl, u2i, u2il)
                    c = g / (2 * m + 1)
                    sr, srl, si, sil = cdd_add(
                        sr, srl, si, sil, c * pwr, c * pwrl, c * pwi, c * pwil
                    )
                dr, drl, di, dil = cdd_mul(ur, url, ui, uil, sr, srl, si, sil)
                dr, drl, di, dil = cdd_mul(-alpha_hi, -alpha_lo, 0.0, 0.0, dr, drl, di, dil)
            else:
                denr, denrl, deni, denil = cdd_add(1.0, 0.0, 0.0, 0.0, sur, surl, sui, suil)
                f1r, f1rl, f1i, f1il = cdd_div(ur, url, ui, uil, denr, denrl, deni, denil)
                s_u_r, s_u_rl, s_u_i, s_u_il = cdd_add(ur, url, ui, uil, sur, surl, sui, suil)
                l_r, l_rl, l_i, l_il = cdd_log(s_u_r, s_u_rl, s_u_i, s_u_il)
                diff_r, diff_rl, diff_i, diff_il = cdd_add(
                    f1r, f1rl, f1i, f1il, -l_r, -l_rl, -l_i, -l_il
                )
                dr, drl, di, dil = cdd_mul(
                    alpha_hi, alpha_lo, 0.0, 0.0, diff_r, diff_rl, diff_i, diff_il
                )
            s_hi, s_lo = dd_add(wq.real, 0.0, dr, drl)
            carrier = complex(math.cos(wq.imag), math.sin(wq.imag))
            dc, ds = dd_sincos_reduced(di, dil)
            phase_tot = carrier * complex(dc, ds)
            ux, uy = wq.real / r, wq.imag / r
            m_u = math.hypot(ux, uy)
            ang_u = 0.5 * math.atan2(uy, ux)
            root_w = complex(math.cos(ang_u), -math.sin(ang_u)) / math.sqrt(m_u) / math.sqrt(r)
            pref = root_w / cmath.sqrt(complex(sur, sui))
            sk, si_sum = debye_sums(complex(tr, ti), alpha_hi)
            k_hat = math.sqrt(math.pi / 2.0) * pref * phase_tot.conjugate() * sk
            i_hat = (1.0 / math.sqrt(2.0 * math.pi)) * pref * phase_tot * si_sum
            ph_hi, ph_lo = dd_mul(_PI2_HI, _PI2_LO, alpha_hi, alpha_lo)
            im_tot_h, im_tot_l = dd_add(wq.imag, 0.0, di, dil)
            im_diff, _ = dd_add(im_tot_h, im_tot_l, -ph_hi, -ph_lo)
            if im_diff > 0.0 and -1e-9 <= s_hi < 40.0:
                i_hat = stokes_add(i_hat, k_hat, s_hi, s_lo, mu, parity)
            return i_hat, s_hi, s_lo, k_hat, -s_hi, -s_lo

        # Case 5B: r <= 2 * alpha
        if r < 2.0**-60 * alpha_hi:
            ux, uy = wq.real / r, wq.imag / r
            lr_h, lr_l = dd_log(r, 0.0)
            lu_h, lu_l = dd_log(math.hypot(ux, uy), 0.0)
            l2a_h, l2a_l = dd_log(2.0 * alpha_hi, 2.0 * alpha_lo)
            etar, etarl = dd_add(lr_h, lr_l, lu_h, lu_l)
            etar, etarl = dd_add(etar, etarl, -l2a_h, -l2a_l)
            etar, etarl = dd_add(etar, etarl, 1.0, 0.0)
            etai, etail = dd_atan2(uy, 0.0, ux, 0.0)
            s_hi, s_lo = dd_mul(alpha_hi, alpha_lo, etar, etarl)
            im_h, im_l = dd_mul(alpha_hi, alpha_lo, etai, etail)
            ph_c, ph_s = dd_sincos_reduced(im_h, im_l)
            car = complex(ph_c, ph_s)
            sk, si_sum = debye_sums(1.0 + 0.0j, alpha_hi)
            k_hat = math.sqrt(math.pi / (2.0 * alpha_hi)) * car.conjugate() * sk
            i_hat = (1.0 / math.sqrt(2.0 * math.pi * alpha_hi)) * car * si_sum
            return i_hat, s_hi, s_lo, k_hat, -s_hi, -s_lo

        # Moderate / turning-point argument 2^-60*alpha <= r <= 2*alpha
        nrh, nrl = dd_add(alpha_hi, alpha_lo, -wq.imag, 0.0)
        drh, drl, dih, dil = cdd_div(nrh, nrl, wq.real, 0.0, alpha_hi, alpha_lo, 0.0, 0.0)
        tmdr, tmdrl, tmdi, tmdil = cdd_add(2.0, 0.0, 0.0, 0.0, -drh, -drl, -dih, -dil)
        sigr, sigrl, sigi, sigil = cdd_mul(drh, drl, dih, dil, tmdr, tmdrl, tmdi, tmdil)
        sig_mag = math.hypot(sigr, sigi)
        sr, srl, si, sil = cdd_sqrt(sigr, sigrl, sigi, sigil)
        hh = hhl = hi = hil = 0.0
        if sig_mag <= 0.15:
            hh = 3.0 / 83.0
            for j in range(39, -1, -1):
                pr, prl, pi, pil = cdd_mul(hh, hhl, hi, hil, sigr, sigrl, sigi, sigil)
                ch, cl = dd_div(3.0, 0.0, float(2 * j + 3), 0.0)
                hh, hhl, hi, hil = cdd_add(ch, cl, 0.0, 0.0, pr, prl, pi, pil)
            s3r, s3rl, s3i, s3il = cdd_mul(sigr, sigrl, sigi, sigil, sr, srl, si, sil)
            s3r, s3rl = dd_div(s3r, s3rl, 3.0, 0.0)
            s3i, s3il = dd_div(s3i, s3il, 3.0, 0.0)
            wtpr, wtprl, wtpi, wtpil = cdd_mul(s3r, s3rl, s3i, s3il, hh, hhl, hi, hil)
        else:
            zor, zorl, zoi, zoil = cdd_div(
                wq.imag, 0.0, -wq.real, 0.0, alpha_hi, alpha_lo, 0.0, 0.0
            )
            numr, numrl, numi, numil = cdd_add(1.0, 0.0, 0.0, 0.0, sr, srl, si, sil)
            qr, qrl, qi, qil = cdd_div(numr, numrl, numi, numil, zor, zorl, zoi, zoil)
            lr, lrl, li, lil = cdd_log(qr, qrl, qi, qil)
            wtpr, wtprl, wtpi, wtpil = cdd_add(lr, lrl, li, lil, -sr, -srl, -si, -sil)

        Wtpr, Wtprl, Wtpi, Wtpil = cdd_mul(alpha_hi, alpha_lo, 0.0, 0.0, wtpr, wtprl, wtpi, wtpil)
        if math.hypot(Wtpr, Wtpi) < 24.0:
            # Subcase 5B-i: Olver Airy uniform expansion
            if sig_mag <= 0.15:
                h2r, h2rl, h2i, h2il = cdd_mul(hh, hhl, hi, hil, hh, hhl, hi, hil)
                h23r, h23rl, h23i, h23il = cdd_cbrt(h2r, h2rl, h2i, h2il)
                zh0r, zh0rl, zh0i, zh0il = cdd_mul(
                    sigr, sigrl, sigi, sigil, h23r, h23rl, h23i, h23il
                )
                zetar, zetarl, zetai, zetail = cdd_mul(
                    _C2M23_HI, _C2M23_LO, 0.0, 0.0, zh0r, zh0rl, zh0i, zh0il
                )
                h13r, h13rl, h13i, h13il = cdd_cbrt(hh, hhl, hi, hil)
                h16r, _, h16i, _ = cdd_sqrt(h13r, h13rl, h13i, h13il)
                pref_airy = _C2P13_HI * complex(h16r, h16i)
            else:
                w32r, w32rl, w32i, w32il = 1.5 * wtpr, 1.5 * wtprl, 1.5 * wtpi, 1.5 * wtpil
                rotr, rotrl, roti, rotil = cdd_mul(
                    w32r, w32rl, w32i, w32il, -_SQRT2_2_HI, -_SQRT2_2_LO, -_SQRT2_2_HI, -_SQRT2_2_LO
                )
                cbr, cbrl, cbi, cbil = cdd_cbrt(rotr, rotrl, roti, rotil)
                cb2r, cb2rl, cb2i, cb2il = cdd_mul(cbr, cbrl, cbi, cbil, cbr, cbrl, cbi, cbil)
                zetar, zetarl, zetai, zetail = -cb2i, -cb2il, cb2r, cb2rl
                qr, _, qi, _ = cdd_div(
                    4.0 * zetar, 4.0 * zetarl, 4.0 * zetai, 4.0 * zetail, sigr, sigrl, sigi, sigil
                )
                pref_airy = cmath.sqrt(cmath.sqrt(complex(qr, qi)))

            la_h, la_l = dd_log(alpha_hi, alpha_lo)
            la3_h, la3_l = dd_div(la_h, la_l, 3.0, 0.0)
            a13h, a13l = dd_exp(la3_h, la3_l)
            a23h, a23l = dd_mul(a13h, a13l, a13h, a13l)
            Z1r, Z1rl, Z1i, Z1il = cdd_mul(a23h, a23l, 0.0, 0.0, zetar, zetarl, zetai, zetail)

            zeta_c = complex(zetar, zetai)
            inv_a2 = 1.0 / (alpha_hi * alpha_hi)
            sumA = 1.0 + 0.0j
            sumB = 0.0 + 0.0j
            if abs(zeta_c) <= 0.65:
                apow = inv_a2
                for k in range(6):
                    sumA += ab_poly(k, zeta_c) * apow
                    apow *= inv_a2
                apow = 1.0
                for k in range(7):
                    sumB += ab_poly(6 + k, zeta_c) * apow
                    apow *= inv_a2
            else:
                p_inv = 1.0 / complex(sr, si)
                inv_w = 1.0 / complex(wtpr, wtpi)
                zh_c = 1.5 * complex(wtpr, wtpi) / zeta_c
                apow = 1.0
                for k in range(7):
                    if k > 0:
                        ak_val = 0.0 + 0.0j
                        iw = 1.0 + 0.0j
                        for s_i in range(2 * k + 1):
                            b_s = -((6 * s_i + 1) / (6 * s_i - 1)) * _AIRY_A[s_i]
                            ak_val += b_s * iw * eval_u(2 * k - s_i, p_inv)
                            iw *= inv_w
                        sumA += ak_val * apow
                    bk_val = 0.0 + 0.0j
                    iw = 1.0 + 0.0j
                    for s_i in range(2 * k + 2):
                        bk_val += _AIRY_A[s_i] * iw * eval_u(2 * k + 1 - s_i, p_inv)
                        iw *= inv_w
                    sumB += (-bk_val / zh_c) * apow
                    apow *= inv_a2

            tA = sumA / a13h
            tB = sumB / (alpha_hi * a23h)
            ai1 = aip1 = ai2 = aip2 = _ZERO
            s1 = s2 = 0.0
            zr, zrl, zi, zil = Z1r, Z1rl, Z1i, Z1il
            for branch in range(2):
                ai_b, aip_b, sb = airy_scaled(zr, zrl, zi, zil)
                if branch == 0:
                    ai1, aip1, s1 = ai_b, aip_b, sb
                    zr, zrl, zi, zil = cdd_mul(
                        Z1r, Z1rl, Z1i, Z1il, -0.5, 0.0, -_SQRT3_2_HI, -_SQRT3_2_LO
                    )
                else:
                    ai2, aip2, s2 = ai_b, aip_b, sb
            i_hat = phase(mu, parity, 1) * pref_airy * (ai1 * tA + aip1 * tB)
            rot_m = complex(-0.5, -_SQRT3_2_HI)
            k_pref = (math.pi * complex(_SQRT3_2_HI, -0.5)) * phase(mu, parity, -1) * pref_airy
            k_hat = k_pref * (ai2 * tA + rot_m * aip2 * tB)
            return i_hat, s1, 0.0, k_hat, s2, 0.0

        # Subcase 5B-ii: Olver Debye (|W_tp| >= 24)
        if wq.real == 0.0 and wq.imag > alpha_hi:
            z_im = wq.imag / alpha_hi
            s_z = complex(0.0, math.sqrt(z_im * z_im - 1.0))
        else:
            zc = complex(wq.real / alpha_hi, wq.imag / alpha_hi)
            s_z = cmath.sqrt(1.0 + zc * zc)
        pref_root = cmath.sqrt(1.0 / s_z)
        if wq.imag >= wq.real:
            s_hi, s_lo = -Wtpr, -Wtprl
            ph_c, ph_s = dd_sincos_reduced(Wtpi, Wtpil)
            car_i = phase(mu, parity, 1) * complex(ph_c, -ph_s)
            car_k = car_i.conjugate()
            stokes_on = (wtpi < 0.0) and not (wq.real == 0.0 and wq.imag <= alpha_hi)
        else:
            zr, zrl, zi, zil = cdd_div(wq.real, 0.0, wq.imag, 0.0, alpha_hi, alpha_lo, 0.0, 0.0)
            z2r, z2rl, z2i, z2il = cdd_mul(zr, zrl, zi, zil, zr, zrl, zi, zil)
            o2r, o2rl, o2i, o2il = cdd_add(1.0, 0.0, 0.0, 0.0, z2r, z2rl, z2i, z2il)
            szr, szrl, szi, szil = cdd_sqrt(o2r, o2rl, o2i, o2il)
            denr, denrl, deni, denil = cdd_add(1.0, 0.0, 0.0, 0.0, szr, szrl, szi, szil)
            qr, qrl, qi, qil = cdd_div(zr, zrl, zi, zil, denr, denrl, deni, denil)
            lr, lrl, li, lil = cdd_log(qr, qrl, qi, qil)
            etar, etarl, etai, etail = cdd_add(szr, szrl, szi, szil, lr, lrl, li, lil)
            s_hi, s_lo = dd_mul(alpha_hi, alpha_lo, etar, etarl)
            im_h, im_l = dd_mul(alpha_hi, alpha_lo, etai, etail)
            if wq.imag == 0.0:
                im_h, im_l = 0.0, 0.0
            ph_c, ph_s = dd_sincos_reduced(im_h, im_l)
            car_i = complex(ph_c, ph_s)
            car_k = complex(ph_c, -ph_s)
            stokes_on = False
        sk, si_sum = debye_sums(1.0 / s_z, alpha_hi)
        k_hat = math.sqrt(math.pi / (2.0 * alpha_hi)) * pref_root * car_k * sk
        i_hat = (1.0 / math.sqrt(2.0 * math.pi * alpha_hi)) * pref_root * car_i * si_sum
        if stokes_on and -1e-9 <= s_hi < 40.0:
            i_hat = stokes_add(i_hat, k_hat, s_hi, s_lo, mu, parity)
        return i_hat, s_hi, s_lo, k_hat, -s_hi, -s_lo

    @compile_fn
    def hankel_asymptotic(wq, mu, j, parity, terms):
        rw = max(wq.real, wq.imag)
        ux, uy = wq.real / rw, wq.imag / rw
        mu_u = math.hypot(ux, uy)
        den = mu_u * mu_u
        inv = complex((ux / den) / rw, (-uy / den) / rw)
        sk = 1.0 + 0.0j
        si = 1.0 + 0.0j
        tk = 1.0 + 0.0j
        ti = 1.0 + 0.0j
        for n in range(1, terms):
            lo = (j - n) + (mu + 0.5)
            if j == n - 1:
                lo = mu - 0.5
            hi = (j + n) + (mu - 0.5)
            fac = (inv * lo) * (hi / (2.0 * n))
            tk *= fac
            ti *= -fac
            sk += tk
            si += ti
            if n > j + 1 and abs(tk) < 1e-17 * abs(sk) and abs(ti) < 1e-17 * abs(si):
                break
        angle = 0.5 * math.atan2(uy, ux)
        root = complex(math.cos(angle), -math.sin(angle))
        carrier = complex(math.cos(wq.imag), math.sin(wq.imag))
        amp = math.sqrt(math.pi / (2.0 * mu_u)) / math.sqrt(rw)
        k_hat = amp * root * carrier.conjugate() * sk
        i_hat = (amp / math.pi) * root * carrier * si
        if wq.real < 40.0:
            i_hat = stokes_add(i_hat, k_hat, wq.real, 0.0, mu, parity)
        return i_hat, k_hat

    @compile_fn
    def eval_ik_scaled(mu, j, w, rw, rho, wq, conj_w, want_i, want_k):
        parity = int(j % 4)
        alpha_hi, alpha_lo = two_sum(float(j), mu)

        # Fast O(1) huge-argument shortcut when alpha^2 / rw < 2^-45.
        if rw >= 2.0**30 and (alpha_hi / rw) * alpha_hi < 2.0**-45:
            ih, kh = hankel_asymptotic(wq, mu, 0, parity, 0)
            if conj_w:
                ih, kh = ih.conjugate(), kh.conjugate()
            return ih, wq.real, 0.0, kh, -wq.real, 0.0, _ZERO, False, OK

        # Region 5: j >= 28 (alpha >= 27.5), all finite r > 0 and all angles.
        if j >= 28:
            ih, sih, sil, kh, skh, skl = olver_ik(wq, alpha_hi, alpha_lo, mu, parity)
            if conj_w:
                ih, kh = ih.conjugate(), kh.conjugate()
            return ih, sih, sil, kh, skh, skl, _ZERO, False, OK

        # Region 4: rho > 120, j <= 27
        if rho > 120.0:
            ih, kh = hankel_asymptotic(wq, mu, j, parity, 56)
            if conj_w:
                ih, kh = ih.conjugate(), kh.conjugate()
            return ih, wq.real, 0.0, kh, -wq.real, 0.0, _ZERO, False, OK

        # Region 3: 2.5 < rho <= 120, j <= 27
        if rw > 2.5 and rho > 2.5:
            inv = 1.0 / w
            if rho <= 22.0:
                k0, k1 = k_integral_pair_scaled(w, inv, abs(mu) + 0.5, mu + 1.5)
            else:
                _, k0 = hankel_asymptotic(wq, mu, 0, 0, 56)
                _, k1 = hankel_asymptotic(wq, mu, 1, 1, 56)
                if conj_w:
                    k0, k1 = k0.conjugate(), k1.conjugate()
            skh, skl = -w.real, 0.0
            if j == 0:
                kj, kj1 = k0, k1
            else:
                ka, kb = k0, k1
                for kk in range(1, j + 1):
                    kbn = ka + (2.0 * (kk + mu) * inv) * kb
                    ka, kb = kb, kbn
                    kmag = max(abs(ka.real), abs(ka.imag), abs(kb.real), abs(kb.imag))
                    if kmag > 2.0**400 or (0.0 < kmag < 2.0**-400):
                        _, ke = math.frexp(kmag)
                        ka = complex(math.ldexp(ka.real, -ke), math.ldexp(ka.imag, -ke))
                        kb = complex(math.ldexp(kb.real, -ke), math.ldexp(kb.imag, -ke))
                        eh, el = dd_mul(float(ke), 0.0, _LN2_HI, _LN2_LO)
                        skh, skl = dd_add(skh, skl, eh, el)
                kj, kj1 = ka, kb
            ih = 0.0j
            sih, sil = -skh, -skl
            if want_i:
                m_ceil = int(math.ceil(rho))  # noqa: RUF046 (Numba returns float64)
                m_stop = max(j, m_ceil) + int(max(65.0, 0.9 * rho + 45.0))
                yn = 0.0j
                yc = 1.0 + 0.0j
                for kk in range(m_stop, j, -1):
                    yp = (2.0 * (kk + mu) * inv) * yc + yn
                    yn, yc = yc, yp
                    ymag = max(abs(yc.real), abs(yc.imag), abs(yn.real), abs(yn.imag))
                    if ymag > 2.0**400 or (0.0 < ymag < 2.0**-400):
                        _, ye = math.frexp(ymag)
                        yc = complex(math.ldexp(yc.real, -ye), math.ldexp(yc.imag, -ye))
                        yn = complex(math.ldexp(yn.real, -ye), math.ldexp(yn.imag, -ye))
                wronsk = w * (yc * kj1 + yn * kj)
                if wronsk.real == 0.0 and wronsk.imag == 0.0:
                    return _ZERO, 0.0, 0.0, _ZERO, 0.0, 0.0, _ZERO, False, NUMERICAL_FAILURE
                ih = yc / wronsk
            return ih, sih, sil, kj, skh, skl, kj1, True, OK

        # Region 2: 0 < r <= 2.5, j <= 27 (covers the full small-argument disk uniformly).
        half = 0.5 * w
        v = half * half
        unit = complex(w.real / rw, w.imag / rw)
        lr_h, lr_l = dd_log(rw, 0.0)
        lu_h, lu_l = dd_log(0.5 * math.hypot(unit.real, unit.imag), 0.0)
        log_abs_h, log_abs_l = dd_add(lr_h, lr_l, lu_h, lu_l)
        ang_w = math.atan2(w.imag, w.real)
        log_half = complex(log_abs_h + log_abs_l, ang_w)
        even, odd = gamma_parts(mu)

        ih = 0.0j
        sih = sil = 0.0
        if want_i:
            p_ang = mu * ang_w
            pref_i = complex(math.cos(p_ang), math.sin(p_ang))
            mu_h, mu_l = dd_add(odd, 0.0, log_abs_h, log_abs_l)
            p_log_h, p_log_l = dd_mul(mu, 0.0, mu_h, mu_l)
            sih, sil = dd_add(even, 0.0, p_log_h, p_log_l)
            for kk in range(1, j + 1):
                pref_i *= (0.5 * unit) / (kk + mu)
                sih, sil = dd_add(sih, sil, lr_h, lr_l)
                pm = max(abs(pref_i.real), abs(pref_i.imag))
                if pm > 2.0**400 or (0.0 < pm < 2.0**-400):
                    _, pe = math.frexp(pm)
                    pref_i = complex(math.ldexp(pref_i.real, -pe), math.ldexp(pref_i.imag, -pe))
                    eh, el = dd_mul(float(pe), 0.0, _LN2_HI, _LN2_LO)
                    sih, sil = dd_add(sih, sil, eh, el)
            ih = i_series(v, mu, j, pref_i, _TERMS)

        kh = 0.0j
        kh1 = _ZERO
        has_k1 = False
        skh = skl = 0.0
        if want_k:
            k0, k1 = k_seeds(w, v, mu, even, log_half + odd)
            if j == 0:
                kh = k0
                if rw >= 2.0**-500:
                    kh1 = k1
                    has_k1 = True
            else:
                if rw < 2.0**-500:
                    m_r, e_r = math.frexp(rw)
                    skh, skl = dd_mul(float(-e_r), 0.0, _LN2_HI, _LN2_LO)
                else:
                    m_r, e_r = 1.0, 0
                if j == 1:
                    kh = k1
                else:
                    ka, kb = k0, k1
                    for kk in range(1, j):
                        if rw < 2.0**-500:
                            kbn = (
                                complex(math.ldexp(ka.real, 2 * e_r), math.ldexp(ka.imag, 2 * e_r))
                                + ((2.0 * (kk + mu) / m_r) / unit) * kb
                            )
                            eh, el = dd_mul(float(-e_r), 0.0, _LN2_HI, _LN2_LO)
                            skh, skl = dd_add(skh, skl, eh, el)
                        else:
                            kbn = ka + ((2.0 * (kk + mu) / rw) / unit) * kb
                        ka, kb = kb, kbn
                        kmag = max(abs(ka.real), abs(ka.imag), abs(kb.real), abs(kb.imag))
                        if kmag > 2.0**400 or (0.0 < kmag < 2.0**-400):
                            _, ke = math.frexp(kmag)
                            ka = complex(math.ldexp(ka.real, -ke), math.ldexp(ka.imag, -ke))
                            kb = complex(math.ldexp(kb.real, -ke), math.ldexp(kb.imag, -ke))
                            eh, el = dd_mul(float(ke), 0.0, _LN2_HI, _LN2_LO)
                            skh, skl = dd_add(skh, skl, eh, el)
                    kh = kb

        return ih, sih, sil, kh, skh, skl, kh1, has_k1, OK

    @compile_fn
    def need_ik(kind, mu, left, lip, neg):
        if kind == H1:
            return lip != 1, True
        if kind == H2:
            return lip != -1, True
        want_i = (kind != K) or left
        want_k = (
            (kind == K)
            or (kind == Y and not (neg and abs(mu) == 0.5))
            or (neg and (kind == J or kind == I) and mu != 0.0)
        )
        return want_i, want_k

    @compile_fn
    def eval_order(kind, mu, j, neg, w, rw, rho, wq, conj_w, left, lip, turn, x, y):
        want_i, want_k = need_ik(kind, mu, left, lip, neg)
        # Preserve exact half-ulp axis tie at integer order ±1 and subnormal input.
        if (
            want_i
            and not want_k
            and mu == 0.0
            and j == 1
            and rw < 2.0**-1022
            and (x == 0.0 or y == 0.0)
        ):
            units = int(rw / _MIN_SUBNORMAL)
            away = (kind == I) == (y == 0.0)
            sub = (units // 2 + int(away and units % 2 != 0)) * _MIN_SUBNORMAL
            if sub == 0.0:
                return _NAN, NUMERICAL_FAILURE
            value = (
                complex(math.copysign(sub, x), 0.0)
                if y == 0.0
                else complex(0.0, math.copysign(sub, y))
            )
            if neg and kind == J:
                value = -value
            return value, OK

        ih, sih, sil, kh, skh, skl, _, _, st = eval_ik_scaled(
            mu, j, w, rw, rho, wq, conj_w, want_i, want_k
        )
        if st != OK:
            return _NAN, st
        val_s, sh_s, sl_s, _ = continue_value_scaled(
            kind, ih, sih, sil, kh, skh, skl, mu, int(j % 4), left, lip, turn, neg
        )
        return finalize_scaled(kind, val_s, sh_s, sl_s, x, y)

    @compile_fn
    def eval_one(kind, nu, z):
        nu = np.float64(nu)
        x, y = np.float64(z.real), np.float64(z.imag)
        r = max(abs(x), abs(y))
        if (
            (kind < J or kind > H2)
            or not (abs(nu) < _ORDER_LIMIT)
            or not math.isfinite(x)
            or not math.isfinite(y)
        ):
            return _NAN, OUT_OF_DOMAIN
        m = int(round(nu))  # noqa: RUF046 (Numba returns float64)
        mu = nu - float(m)
        neg = m < 0 or (m == 0 and mu < 0.0)
        if r == 0.0:
            if kind == K or kind == Y or kind == H1 or kind == H2 or (neg and mu != 0.0):
                return _NAN, SINGULAR
            return complex(1.0 if m == 0 and mu == 0.0 else 0.0, 0.0), OK
        j = -m if neg else m
        mu_eff = -mu if neg else mu
        left = x < 0.0
        lip = -1 if math.copysign(1.0, y) < 0.0 else 1
        is_hankel = kind == H1 or kind == H2
        if not left and y == 0.0 and is_hankel:
            lip = 1 if kind == H1 else -1
        qx, qy = (-x, -y) if left else (x, y)
        ordinary = kind == J or kind == Y or is_hankel
        turn = (
            lip
            if (not left and y == 0.0 and is_hankel)
            else (-1 if math.copysign(1.0, qy) < 0.0 else 1)
        )
        w = complex(abs(qy), -turn * qx) if ordinary else complex(qx, qy)
        rw = max(w.real, abs(w.imag))
        rho = math.hypot(w.real, w.imag) if rw < 2.0**500 else rw
        return eval_order(
            kind,
            mu_eff,
            j,
            neg,
            w,
            rw,
            rho,
            complex(w.real, abs(w.imag)),
            w.imag < 0.0,
            left,
            lip,
            turn,
            x,
            y,
        )

    @compile_fn
    def fail(out, status):
        for col in range(out.shape[0]):
            out[col] = _NAN
        return status

    @compile_fn
    def rescale_pair(va, vb, sh, sl):
        mag = max(abs(va.real), abs(va.imag), abs(vb.real), abs(vb.imag))
        if mag > 2.0**400 or (0.0 < mag < 2.0**-400):
            _, ev = math.frexp(mag)
            va = complex(math.ldexp(va.real, -ev), math.ldexp(va.imag, -ev))
            vb = complex(math.ldexp(vb.real, -ev), math.ldexp(vb.imag, -ev))
            eh, el = dd_mul(float(ev), 0.0, _LN2_HI, _LN2_LO)
            sh, sl = dd_add(sh, sl, eh, el)
        return va, vb, sh, sl

    @compile_fn
    def align_pair(va, sha, sla, vb, shb, slb):
        va_n, sha_n, sla_n = norm_scale(va, sha, sla)
        vb_n, shb_n, slb_n = norm_scale(vb, shb, slb)
        ds_h, ds_l = dd_add(sha_n, sla_n, -shb_n, -slb_n)
        if abs(ds_h) > 650.0:
            return _ZERO, _ZERO, 0.0, 0.0, False
        if ds_h >= 0.0:
            fac = math.exp(-(ds_h + ds_l))
            return va_n, vb_n * fac, sha_n, sla_n, True
        fac = math.exp(ds_h + ds_l)
        return va_n * fac, vb_n, shb_n, slb_n, True

    @compile_fn
    def i_seed_top(j_hi, rho):
        if j_hi >= 28 and 10.0 <= rho <= 1024.0:
            r13 = rho ** (1.0 / 3.0)
            j_clear = int(rho + 6.0 * r13 + 18.0)
            if (
                float(j_hi) >= rho - 4.0 * r13 - 4.0
                and j_hi < j_clear
                and (j_clear - j_hi) <= 128
                and j_clear < 9007199254740992
            ):
                return j_clear
        return j_hi

    @compile_fn
    def fill_run(
        kind,
        mu,
        j_start,
        count,
        col_start,
        col_step,
        neg,
        w,
        rw,
        rho,
        wq,
        conj_w,
        left,
        lip,
        turn,
        x,
        y,
        out,
        buf_i,
        buf_sh,
        buf_sl,
    ):
        want_i, want_k = need_ik(kind, mu, left, lip, neg)
        inv = 1.0 / w
        mode = (
            0
            if count <= 3 or rw < 2.0**-400 or rw > 2.0**400
            else (1 if want_k and not want_i else (2 if want_i and not want_k else 3))
        )
        t = 0
        step = 0
        a = 0
        k = 0
        b = 0
        tlen = 0
        tile_ready = False
        need_k_anchor = True
        cancel_retry = False
        ka = kb = _ZERO
        skh = skl = 0.0
        ia = ib = _ZERO
        sih = sil = 0.0
        req_tag = 0
        req_count = 0
        req_j0 = 0
        req_j_target = 0
        req_wi = False
        req_wk = False

        while True:
            if mode == 0:
                if t >= count:
                    return OK
                jt = j_start + t
                if (
                    want_i
                    and not want_k
                    and mu == 0.0
                    and jt == 1
                    and rw < 2.0**-1022
                    and (x == 0.0 or y == 0.0)
                ):
                    units = int(rw / _MIN_SUBNORMAL)
                    away = (kind == I) == (y == 0.0)
                    sub = (units // 2 + int(away and units % 2 != 0)) * _MIN_SUBNORMAL
                    if sub == 0.0:
                        return fail(out, NUMERICAL_FAILURE)
                    val_sub = (
                        complex(math.copysign(sub, x), 0.0)
                        if y == 0.0
                        else complex(0.0, math.copysign(sub, y))
                    )
                    if neg and kind == J:
                        val_sub = -val_sub
                    out[col_start + col_step * t] = val_sub
                    t += 1
                    continue
                req_tag = 0
                req_count = 1
                req_j0 = jt
                req_j_target = jt
                req_wi = want_i
                req_wk = want_k
            elif mode == 1:
                req_tag = 1
                req_count = 2
                req_j0 = j_start + t
                req_j_target = req_j0
                req_wi = False
                req_wk = True
            elif mode == 2:
                t_cur = count - 1 - step
                j_hi = j_start + t_cur
                j_seed = i_seed_top(j_hi, rho)
                req_tag = 2
                req_count = 2
                req_j_target = j_hi
                req_j0 = j_seed - 1
                req_wi = True
                req_wk = False
            else:
                b = min(a + _TILE, count)
                tlen = b - a
                if not tile_ready:
                    req_tag = 3
                    req_wi = True
                    req_wk = False
                    if tlen == 1:
                        req_count = 1
                        req_j0 = j_start + a
                        req_j_target = req_j0
                    else:
                        j_hi = j_start + b - 1
                        j_seed = i_seed_top(j_hi, rho)
                        req_count = 2
                        req_j_target = j_hi
                        req_j0 = j_seed - 1
                elif cancel_retry:
                    req_tag = 5
                    req_count = 1
                    req_j0 = j_start + a + k
                    req_j_target = req_j0
                    req_wi = want_i
                    req_wk = want_k
                elif need_k_anchor:
                    t_cur = a + k
                    req_tag = 4
                    req_count = 2 if t_cur + 1 < count else 1
                    req_j0 = j_start + t_cur
                    req_j_target = req_j0
                    req_wi = False
                    req_wk = True
                else:
                    req_tag = 6
                    req_count = 0
                    req_j0 = 0
                    req_j_target = 0
                    req_wi = False
                    req_wk = False

            p_ih0 = p_kh0 = p_ih1 = p_kh1 = _ZERO
            p_sih0 = p_sil0 = p_skh0 = p_skl0 = 0.0
            p_sih1 = p_sil1 = p_skh1 = p_skl1 = 0.0
            for r_idx in range(req_count):
                r_ih, r_sih, r_sil, r_kh, r_skh, r_skl, r_kh1, r_has_k1, r_st = eval_ik_scaled(
                    mu, req_j0 + r_idx, w, rw, rho, wq, conj_w, req_wi, req_wk
                )
                if r_st != OK:
                    return fail(out, r_st)
                if r_idx == 0:
                    p_ih0, p_sih0, p_sil0, p_kh0, p_skh0, p_skl0 = (
                        r_ih,
                        r_sih,
                        r_sil,
                        r_kh,
                        r_skh,
                        r_skl,
                    )
                    if req_count == 2 and req_wk and not req_wi and r_has_k1:
                        p_kh1, p_skh1, p_skl1 = r_kh1, r_skh, r_skl
                        break
                else:
                    p_ih1, p_sih1, p_sil1, p_kh1, p_skh1, p_skl1 = (
                        r_ih,
                        r_sih,
                        r_sil,
                        r_kh,
                        r_skh,
                        r_skl,
                    )

            pa = pb = _ZERO
            psh = psl = 0.0
            pair_ok = True
            if req_count == 2:
                if req_wi:
                    a0, a0h, a0l, a1, a1h, a1l = (
                        p_ih0,
                        p_sih0,
                        p_sil0,
                        p_ih1,
                        p_sih1,
                        p_sil1,
                    )
                else:
                    a0, a0h, a0l, a1, a1h, a1l = (
                        p_kh0,
                        p_skh0,
                        p_skl0,
                        p_kh1,
                        p_skh1,
                        p_skl1,
                    )
                pa, pb, psh, psl, pair_ok = align_pair(a0, a0h, a0l, a1, a1h, a1l)
                j_seed = req_j0 + 1
                if req_wi and pair_ok and j_seed > req_j_target:
                    for jj in range(j_seed - 1, req_j_target - 1, -1):
                        ic = (2.0 * (float(jj) + mu) * inv) * pa + pb
                        pa, pb, psh, psl = rescale_pair(ic, pa, psh, psl)

            if req_tag == 0:
                jt = j_start + t
                val_s, sh_s, sl_s, _ = continue_value_scaled(
                    kind,
                    p_ih0,
                    p_sih0,
                    p_sil0,
                    p_kh0,
                    p_skh0,
                    p_skl0,
                    mu,
                    int(jt % 4),
                    left,
                    lip,
                    turn,
                    neg,
                )
                val, st_f = finalize_scaled(kind, val_s, sh_s, sl_s, x, y)
                if st_f != OK:
                    return fail(out, st_f)
                out[col_start + col_step * t] = val
                t += 1
                continue
            if req_tag == 1:
                if not pair_ok:
                    mode = 0
                    t = 0
                    continue
                ka, kb, skh, skl = pa, pb, psh, psl
                while t < count:
                    jt = j_start + t
                    val_s, sh_s, sl_s, _ = continue_value_scaled(
                        kind,
                        _ZERO,
                        0.0,
                        0.0,
                        ka,
                        skh,
                        skl,
                        mu,
                        int(jt % 4),
                        left,
                        lip,
                        turn,
                        neg,
                    )
                    val, st_f = finalize_scaled(kind, val_s, sh_s, sl_s, x, y)
                    if st_f != OK:
                        return fail(out, st_f)
                    out[col_start + col_step * t] = val
                    if t + 1 < count:
                        kbn = ka + (2.0 * (float(jt + 1) + mu) * inv) * kb
                        ka, kb, skh, skl = rescale_pair(kb, kbn, skh, skl)
                    t += 1
                    if (
                        t < count
                        and t % _REANCHOR == 0
                        and (float(j_start + t) + mu) < 1.05 * rho
                        and t + 1 < count
                    ):
                        break
                if t >= count:
                    return OK
                continue
            if req_tag == 2:
                if not pair_ok:
                    mode = 0
                    t = 0
                    continue
                ia, ib, sih, sil = pa, pb, psh, psl
                while step < count:
                    t_cur = count - 1 - step
                    jt = j_start + t_cur
                    val_s, sh_s, sl_s, _ = continue_value_scaled(
                        kind,
                        ib,
                        sih,
                        sil,
                        _ZERO,
                        0.0,
                        0.0,
                        mu,
                        int(jt % 4),
                        left,
                        lip,
                        turn,
                        neg,
                    )
                    val, st_f = finalize_scaled(kind, val_s, sh_s, sl_s, x, y)
                    if st_f != OK:
                        return fail(out, st_f)
                    out[col_start + col_step * t_cur] = val
                    if t_cur > 1:
                        ic = (2.0 * (float(jt - 1) + mu) * inv) * ia + ib
                        ia, ib, sih, sil = rescale_pair(ic, ia, sih, sil)
                    elif t_cur == 1:
                        ib = ia
                    step += 1
                    if (
                        step < count
                        and step % _REANCHOR == 0
                        and (count - 1 - step) >= 1
                        and (float(j_start + count - 1 - step) + mu) < 1.05 * rho
                    ):
                        break
                if step >= count:
                    return OK
                continue
            if req_tag == 3:
                if tlen == 1:
                    buf_i[0] = p_ih0
                    buf_sh[0] = p_sih0
                    buf_sl[0] = p_sil0
                else:
                    if not pair_ok:
                        mode = 0
                        t = 0
                        continue
                    buf_i[tlen - 1] = pb
                    buf_sh[tlen - 1] = psh
                    buf_sl[tlen - 1] = psl
                    buf_i[tlen - 2] = pa
                    buf_sh[tlen - 2] = psh
                    buf_sl[tlen - 2] = psl
                    hi = pb
                    cur = pa
                    sih_t = psh
                    sil_t = psl
                    for kk in range(tlen - 3, -1, -1):
                        j_mid = j_start + a + kk + 1
                        nxt = (2.0 * (float(j_mid) + mu) * inv) * cur + hi
                        cur, hi, sih_t, sil_t = rescale_pair(nxt, cur, sih_t, sil_t)
                        buf_i[kk] = cur
                        buf_sh[kk] = sih_t
                        buf_sl[kk] = sil_t
                tile_ready = True
                k = 0
                need_k_anchor = a == 0 or (
                    a % _REANCHOR == 0 and (float(j_start + a) + mu) < 1.05 * rho
                )
                if need_k_anchor:
                    continue
            elif req_tag == 4:
                if req_count == 2:
                    if not pair_ok:
                        mode = 0
                        t = 0
                        continue
                    ka, kb, skh, skl = pa, pb, psh, psl
                else:
                    ka, skh, skl = p_kh0, p_skh0, p_skl0
                need_k_anchor = False
            elif req_tag == 5:
                t_cur = a + k
                jt = j_start + t_cur
                val_s, sh_s, sl_s, _ = continue_value_scaled(
                    kind,
                    p_ih0,
                    p_sih0,
                    p_sil0,
                    p_kh0,
                    p_skh0,
                    p_skl0,
                    mu,
                    int(jt % 4),
                    left,
                    lip,
                    turn,
                    neg,
                )
                val, st_f = finalize_scaled(kind, val_s, sh_s, sl_s, x, y)
                if st_f != OK:
                    return fail(out, st_f)
                out[col_start + col_step * t_cur] = val
                if t_cur + 1 < count:
                    kbn = ka + (2.0 * (float(jt + 1) + mu) * inv) * kb
                    ka, kb, skh, skl = rescale_pair(kb, kbn, skh, skl)
                k += 1
                cancel_retry = False
                if k == tlen:
                    a += _TILE
                    tile_ready = False
                    if a >= count:
                        return OK
                    continue
                if (a + k) % _REANCHOR == 0 and (float(j_start + a + k) + mu) < 1.05 * rho:
                    need_k_anchor = True
                    continue

            while k < tlen:
                t_cur = a + k
                jt = j_start + t_cur
                val_s, sh_s, sl_s, cancelled = continue_value_scaled(
                    kind,
                    buf_i[k],
                    buf_sh[k],
                    buf_sl[k],
                    ka,
                    skh,
                    skl,
                    mu,
                    int(jt % 4),
                    left,
                    lip,
                    turn,
                    neg,
                )
                if cancelled:
                    cancel_retry = True
                    break
                val, st_f = finalize_scaled(kind, val_s, sh_s, sl_s, x, y)
                if st_f != OK:
                    return fail(out, st_f)
                out[col_start + col_step * t_cur] = val
                if t_cur + 1 < count:
                    kbn = ka + (2.0 * (float(jt + 1) + mu) * inv) * kb
                    ka, kb, skh, skl = rescale_pair(kb, kbn, skh, skl)
                k += 1
                if (
                    k < tlen
                    and (a + k) % _REANCHOR == 0
                    and (float(j_start + a + k) + mu) < 1.05 * rho
                ):
                    need_k_anchor = True
                    break

            if not cancel_retry and not need_k_anchor:
                a += _TILE
                tile_ready = False
                if a >= count:
                    return OK

    @compile_fn
    def fill(kind, nu, z, out, buf_i, buf_sh, buf_sl):
        nu = np.float64(nu)
        x, y = np.float64(z.real), np.float64(z.imag)
        n_out = out.shape[0]
        r = max(abs(x), abs(y))
        if (
            (kind < J or kind > H2)
            or not (abs(nu) < _ORDER_LIMIT)
            or not math.isfinite(x)
            or not math.isfinite(y)
        ):
            return fail(out, OUT_OF_DOMAIN)
        if n_out == 0:
            return OK
        m0 = int(round(nu))  # noqa: RUF046 (Numba returns float64)
        mu0 = nu - float(m0)
        if n_out - 1 >= 9007199254740992 - m0:
            return fail(out, OUT_OF_DOMAIN)
        if r == 0.0:
            neg0 = m0 < 0 or (m0 == 0 and mu0 < 0.0)
            if kind == K or kind == Y or kind == H1 or kind == H2 or (neg0 and mu0 != 0.0):
                return fail(out, SINGULAR)
            for col in range(n_out):
                out[col] = complex(1.0 if mu0 == 0.0 and m0 + col == 0 else 0.0, 0.0)
            return OK

        left = x < 0.0
        lip = -1 if math.copysign(1.0, y) < 0.0 else 1
        is_hankel = kind == H1 or kind == H2
        if not left and y == 0.0 and is_hankel:
            lip = 1 if kind == H1 else -1
        qx, qy = (-x, -y) if left else (x, y)
        ordinary = kind == J or kind == Y or is_hankel
        turn = (
            lip
            if (not left and y == 0.0 and is_hankel)
            else (-1 if math.copysign(1.0, qy) < 0.0 else 1)
        )
        w = complex(abs(qy), -turn * qx) if ordinary else complex(qx, qy)
        rw = max(w.real, abs(w.imag))
        rho = math.hypot(w.real, w.imag) if rw < 2.0**500 else rw
        conj_w = w.imag < 0.0
        wq = complex(w.real, abs(w.imag))

        if m0 > 0 or (m0 == 0 and mu0 >= 0.0):
            split = 0
        else:
            neg_len = -m0 if mu0 >= 0.0 else 1 - m0
            split = min(n_out, neg_len)

        for half in range(2):
            if half == 0:
                if split == 0:
                    continue
                mu_r = -mu0
                j_start = -(m0 + split - 1)
                count = split
                col_start = split - 1
                col_step = -1
                neg = True
            else:
                if split >= n_out:
                    continue
                mu_r = mu0
                j_start = m0 + split
                count = n_out - split
                col_start = split
                col_step = 1
                neg = False
            st_run = fill_run(
                kind,
                mu_r,
                j_start,
                count,
                col_start,
                col_step,
                neg,
                w,
                rw,
                rho,
                wq,
                conj_w,
                left,
                lip,
                turn,
                x,
                y,
                out,
                buf_i,
                buf_sh,
                buf_sl,
            )
            if st_run != OK:
                return st_run
        return OK

    @compile_fn
    def combine_deriv1(kind, a, b, x, y):
        ha = 0.5 * a
        hb = 0.5 * b
        if kind == I:
            val = ha + hb
        elif kind == K:
            val = -ha - hb
        else:
            val = ha - hb
        if kind < H1 and x > 0.0 and y == 0.0:
            val = complex(val.real, 0.0)
        if not (math.isfinite(val.real) and math.isfinite(val.imag)):
            return _NAN, RANGE_ERROR
        return val, OK

    @compile_fn
    def combine_deriv1_pair(kind, vm, stm, vp, stp, x, y):
        small_z = max(abs(x), abs(y)) <= 2.5
        if (
            stm == OK
            and stp == NUMERICAL_FAILURE
            and small_z
            and max(abs(vm.real), abs(vm.imag)) >= 2.0**-900
        ):
            vp = 0.0j
            stp = OK
        elif (
            stp == OK
            and stm == NUMERICAL_FAILURE
            and small_z
            and max(abs(vp.real), abs(vp.imag)) >= 2.0**-900
        ):
            vm = 0.0j
            stm = OK
        if stm != OK:
            return _NAN, stm
        if stp != OK:
            return _NAN, stp
        return combine_deriv1(kind, vm, vp, x, y)

    @compile_fn
    def eval_deriv1(kind, nu, z):
        vm = 0.0j
        stm = OK
        vp = 0.0j
        stp = OK
        for side in range(2):
            v, st = eval_one(kind, nu - 1.0 + 2.0 * float(side), z)
            if side == 0:
                vm, stm = v, st
            else:
                vp, stp = v, st
        return combine_deriv1_pair(kind, vm, stm, vp, stp, z.real, z.imag)

    return eval_one, fill, combine_deriv1, combine_deriv1_pair, eval_deriv1
