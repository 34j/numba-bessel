# Mathematical Foundations, Algorithm, and Literature Comparison

`numba-bessel` evaluates the four principal-sheet complex Bessel functions
$J_\alpha(z)$, $Y_\alpha(z)$, $I_\alpha(z)$, and $K_\alpha(z)$ for all
finite IEEE 754 `binary64` arguments $z = x + i y$ and exact split orders
$\alpha = \nu + n$, where $\nu \in [0, 1)$ is a `binary64` fractional part and
$n \in \{0, \dots, 2^{64}-1\}$ is an exact unsigned integer shift.

---

## 1. Mathematical Foundations and Theorems

### 1.1 Exact Split Order and Cut-Lip Analytic Continuation

Representing $\alpha = \nu + n$ as an unevaluated sum rather than a rounded
float $\operatorname{fl}(\nu + n)$ avoids rounding away $\nu$ above $n = 2^{53}$
(where a `binary64` unit in the last place is $\ge 2$) and preserves exact
half-turn and quarter-turn phases via $n \bmod 4$:

$$
e^{s i \pi \alpha / 2} = e^{s i \pi \nu / 2}\, (s i)^{n \bmod 4},
\qquad
e^{s i \pi \alpha} = (-1)^n e^{s i \pi \nu},
\qquad s \in \{-1, +1\}.
$$

On the negative real cut $(-\infty, 0)$, the sign bit $s = \operatorname{signbit}(\operatorname{Im} z)$
selects the upper ($+0 \implies s=+1$) or lower ($-0 \implies s=-1$) lip prior
to coordinate transformation.

**Theorem 1 (Right-Half-Plane Reduction and Cut Continuation, [DLMF 10.11](https://dlmf.nist.gov/10.11), [10.34](https://dlmf.nist.gov/10.34), [10.27.8](https://dlmf.nist.gov/10.27.E8)).**
*For $z$ in the closed left half-plane ($\operatorname{Re} z < 0$), let $q = -z = z e^{-s i\pi}$ lie in the right half-plane. Then across all complex $\alpha$ (by removable continuity at integers):*

$$
\begin{aligned}
I_\alpha(z) &= e^{s i \pi \alpha} I_\alpha(q), &
K_\alpha(z) &= e^{-s i \pi \alpha} K_\alpha(q) - s i \pi I_\alpha(q), \\
J_\alpha(z) &= e^{s i \pi \alpha} J_\alpha(q), &
Y_\alpha(z) &= e^{-s i \pi \alpha} Y_\alpha(q) + 2 s i \cos(\pi\alpha) J_\alpha(q).
\end{aligned}
$$

*Furthermore, for any $q$ in the closed right half-plane ($\operatorname{Re} q \ge 0$), let $t = \operatorname{sign}(\operatorname{Im} q) \in \{-1, +1\}$ (choosing $+1$ when $\operatorname{Im} q = +0$) and rotate $w = -t i q$ so $\operatorname{Re} w \ge 0$. Then:*

$$
J_\alpha(q) = e^{t i \pi \alpha / 2} I_\alpha(w), \qquad
Y_\alpha(q) = t i J_\alpha(q) - \frac{2}{\pi} e^{-t i \pi \alpha / 2} K_\alpha(w).
$$

**Proof.** On $-\pi < \arg q \le \pi$, $z = q e^{s i\pi}$ satisfies $J_\alpha(q e^{s i\pi}) = e^{s i\pi\alpha} J_\alpha(q)$ and $I_\alpha(q e^{s i\pi}) = e^{s i\pi\alpha} I_\alpha(q)$ ([DLMF 10.11.1](https://dlmf.nist.gov/10.11.E1), [10.34.1](https://dlmf.nist.gov/10.34.E1)). Writing $Y_\alpha(z) = \frac{J_\alpha(z)\cos(\pi\alpha) - J_{-\alpha}(z)}{\sin(\pi\alpha)}$ ([DLMF 10.2.3](https://dlmf.nist.gov/10.2.E3)) and $K_\alpha(z) = \frac{\pi}{2}\frac{I_{-\alpha}(z) - I_\alpha(z)}{\sin(\pi\alpha)}$ ([DLMF 10.27.4](https://dlmf.nist.gov/10.27.E4)) for noninteger $\alpha$, substituting $z = q e^{s i\pi}$ yields:

$$
\begin{aligned}
Y_\alpha(q e^{s i\pi}) - e^{-s i\pi\alpha} Y_\alpha(q) &= \frac{e^{s i\pi\alpha} - e^{-s i\pi\alpha}}{\sin(\pi\alpha)}\cos(\pi\alpha) J_\alpha(q) = 2 s i \cos(\pi\alpha) J_\alpha(q), \\
K_\alpha(q e^{s i\pi}) - e^{-s i\pi\alpha} K_\alpha(q) &= -\frac{\pi}{2}\frac{e^{s i\pi\alpha} - e^{-s i\pi\alpha}}{\sin(\pi\alpha)} I_\alpha(q) = -s i\pi I_\alpha(q),
\end{aligned}
$$

extending analytically to all integer $\alpha$ by continuity. In the right half-plane $\operatorname{Re} q \ge 0$, writing $w = -t i q = e^{-t i\pi/2} q$ preserves $\operatorname{Re} w = t \operatorname{Im} q \ge 0$. Substituting $w$ into $J_\alpha(i^t w) = e^{t i\pi\alpha/2} I_\alpha(w)$ and the Hankel relation $H_\alpha^{(t)}(q) = J_\alpha(q) + t i Y_\alpha(q) = \frac{2}{\pi} (-t i) e^{-t i\pi\alpha/2} K_\alpha(-t i q)$ ([DLMF 10.27.8](https://dlmf.nist.gov/10.27.E8)) yields $Y_\alpha(q)$ without dividing by $\sin(\pi\alpha)$ or differencing two exponentially growing Hankel functions for $J_\alpha$. $\blacksquare$

Thus every evaluation of all four families reduces to $(I_\alpha(w), K_\alpha(w))$ in the closed right half-plane $\operatorname{Re} w \ge 0$ (and by conjugation symmetrically to the closed first quadrant $w_q = \operatorname{Re} w + i|\operatorname{Im} w|$).

### 1.2 Small-Argument Series and Cancellation-Free $K_\mu$ Seed

For moderate orders $j = \alpha - \mu \ge 0$ with shifted base order $\mu = \nu - \mathbf{1}_{\nu > 1/2} \in [-1/2, 1/2]$, the Frobenius power series

$$
I_\alpha(w) = \frac{(w/2)^\alpha}{\Gamma(1+\alpha)} \sum_{k=0}^{\infty} \frac{(w^2/4)^k}{k!\,(\alpha+1)_k}
$$

converges everywhere on $\mathbb{C}$. By contrast, $K_\mu(w) = \frac{\pi}{2}\frac{I_{-\mu}(w) - I_\mu(w)}{\sin(\pi\mu)}$ suffers $O(|\mu|^{-1})$ catastrophic cancellation near integers $\mu \to 0$.

**Theorem 2 (Cancellation-Free $K_\mu$ Seed, [Temme 1975](https://doi.org/10.1016/0021-9991(75)90032-7), [DLMF 10.27.4](https://dlmf.nist.gov/10.27.E4)).**
*For $|\mu| \le 1/2$ and $\operatorname{Re} w \ge 0$, $w \ne 0$, let $B_k(\beta) = \frac{(w/2)^\beta (w^2/4)^k}{k!\,\Gamma(1+\beta+k)}$ and define $d_k = \ln(w/2) - \frac{\ln\Gamma(1+\beta+k) - \ln\Gamma(1+\beta-k)}{2\beta}$ at $\beta = \mu$. Then:*

$$
K_\mu(w) = -\frac{1}{\operatorname{sinc}(\pi\mu)} \sum_{k=0}^\infty \frac{(w^2/4)^k}{(k!)^2}\, e^{E_k(\mu)}\, d_k\, \operatorname{sinhc}(\mu d_k),
$$

*and differentiating in $w$ recovers $w K_{\mu+1}(w) = \mu K_\mu(w) - w K_\mu'(w)$, where the combined radial derivative term satisfies*

$$
\bigl(\mu - w\partial_w\bigr)\Bigl[\bigl(\tfrac{w^2}{4}\bigr)^k d_k \operatorname{sinhc}(\mu d_k)\Bigr]
= -\bigl(\tfrac{w^2}{4}\bigr)^k \Bigl[2k\, d_k \operatorname{sinhc}(\mu d_k) + e^{-\mu d_k}\Bigr]
$$

*by $\cosh(\mu d_k) - \sinh(\mu d_k) = e^{-\mu d_k}$, eliminating cancellation between $\mu K_\mu$ and $-w K_\mu'$.*

**Proof.** Writing $I_{-\mu}(w) - I_\mu(w) = \sum_{k=0}^\infty \frac{(w^2/4)^k}{(k!)^2}[e^{L_k(-\mu)} - e^{L_k(\mu)}]$ with $L_k(\beta) = \beta \ln(w/2) - \ln\Gamma(1+\beta+k)$, split $L_k(\mu)$ into its even and odd parts in $\mu$: $E_k(\mu) = \frac{1}{2}[L_k(\mu) + L_k(-\mu)]$ and $\mu d_k = \frac{1}{2}[L_k(\mu) - L_k(-\mu)]$. Then $e^{L_k(-\mu)} - e^{L_k(\mu)} = -2 e^{E_k(\mu)} \sinh(\mu d_k) = -2\mu e^{E_k(\mu)} d_k \operatorname{sinhc}(\mu d_k)$. Dividing by $\frac{2}{\pi}\sin(\pi\mu) = 2\mu\,\operatorname{sinc}(\pi\mu)$ cancels $\mu$ analytically across $\mu = 0$, where $\operatorname{sinc}(\pi\mu) \ge 2/\pi$. Computing $E_0(\mu)$ and $d_0$ at $k=0$ from the Maclaurin expansion $\ln\Gamma(1+\mu) = -\gamma\mu + \sum_{m=2}^\infty (-1)^m \frac{\zeta(m)}{m}\mu^m$ ($|\mu| \le 1/2$) and advancing $k \to k+1$ via

$$
E_{k+1} = E_k - \tfrac{1}{2}\ln\bigl(1 - (\mu/(k+1))^2\bigr),
\qquad
d_{k+1} = d_k - \frac{\operatorname{atanhc}(\mu/(k+1))}{k+1}
$$

eliminates all $0/0$ limits. Multiplying by $\pi/2$ matches the normalizing prefactor in $K_\mu(w) = \frac{1}{2}[I_{-\mu}(w)-I_\mu(w)]\Gamma(\mu)\Gamma(1-\mu)$ via Euler's reflection formula. $\blacksquare$

### 1.3 Integral Representation, Hankel Asymptotics, and Forward/Backward Recurrence

1. **Scaled Integral Representation ([DLMF 10.32.9](https://dlmf.nist.gov/10.32.E9)).** For $\operatorname{Re} w > 0$ (and analytically rotated $| \arg w | < \pi$), with $a = \alpha + 1/2 > 0$:

   $$
   e^w K_\alpha(w) = \frac{\sqrt{\pi/(2w)}}{\Gamma(\alpha + \tfrac{1}{2})} \int_0^\infty e^{-t} t^{\alpha - 1/2} \left(1 + \frac{t}{2w}\right)^{\alpha - 1/2} dt.
   $$

   Substituting $t = e^s$ makes the integrand doubly exponentially decaying as $s \to \pm\infty$, yielding trapezoidal quadrature convergence $O(e^{-c N / \ln N})$ across $\operatorname{Re} w \ge 0$ without cancellation.
2. **Three-Term Recurrences and Wronskian ([DLMF 10.28.2](https://dlmf.nist.gov/10.28.E2), [10.29](https://dlmf.nist.gov/10.29); [Olver 1967](https://doi.org/10.6028/jres.071B.010); [Sookne 1973](https://doi.org/10.6028/jres.077B.013)).** Both $I_\beta(w)$ and $D_\beta(w) = (-1)^k K_{\nu+k}(w)$ solve $f_{k+1} = -\frac{2(\nu+k)}{w} f_k + f_{k-1}$. In the right half-plane, $|K_{\nu+k}|$ grows monotonically in $k$ (dominant solution) while $|I_{\nu+k}|$ decays asymptotically (recessive solution). Hence:
   - Forward upward recurrence $K_{k+1} = K_{k-1} + \frac{2(\nu+k)}{w} K_k$ is numerically stable in $k$.
   - Backward Miller recurrence $V_{k-1} = \frac{2(\nu+k)}{w} V_k + V_{k+1}$ from $(V_{M+1}, V_M) = (0, 1)$ selects the recessive solution $I_{\nu+k}(w)$ up to a projective scalar, which is fixed against the computed dominant pair $(K_j, K_{j+1})$ using the exact Wronskian:

   $$
   I_j(w) K_{j+1}(w) + I_{j+1}(w) K_j(w) = \frac{1}{w}
   \implies
   I_j(w) = \frac{V_j}{w(V_j K_{j+1}(w) + V_{j+1} K_j(w))}.
   $$

3. **Hankel Large-Argument Asymptotics and Stokes Continuation ([DLMF 10.40](https://dlmf.nist.gov/10.40), [Nemes 2017](https://doi.org/10.1017/S0956792517000183)).** For $|\arg w| < \frac{3\pi}{2}$ and $|w| \gg \alpha^2 + 1$:

   $$
   K_\alpha(w) \sim \sqrt{\frac{\pi}{2w}} e^{-w} \sum_{n=0}^\infty \frac{a_n(\alpha)}{w^n}, \qquad
   I_\alpha(w) \sim \frac{e^w}{\sqrt{2\pi w}} \sum_{n=0}^\infty (-1)^n \frac{a_n(\alpha)}{w^n} + \frac{e^{-w \pm i\pi(\alpha+1/2)}}{\sqrt{2\pi w}} \sum_{n=0}^\infty \frac{a_n(\alpha)}{w^n},
   $$

   where $a_0(\alpha)=1$ and $a_n(\alpha) = \frac{4\alpha^2 - (2n-1)^2}{8n}\, a_{n-1}(\alpha)$. Across the imaginary axis ($\operatorname{Re} w \to 0^+$), both exponentials $e^{\pm w}$ become $O(1)$; retaining the Stokes companion $i e^{i\pi\alpha} \pi^{-1} K_\alpha(w)$ preserves continuity into the turning-free oscillatory regime.

### 1.4 Olver Uniform Large-Order Expansions

**Theorem 3 (Olver Uniform Asymptotics, [Olver 1954](https://doi.org/10.1098/rsta.1954.0021), [DLMF 10.41](https://dlmf.nist.gov/10.41)).**
*With $w = \alpha z_r$ ($\operatorname{Re} z_r \ge 0$, $|\arg z_r| \le \pi/2$), define $s = \sqrt{1 + z_r^2}$, the complex Debye exponent $\eta(z_r) = s + \ln\frac{z_r}{1 + s}$ (with $\eta(i) = i\pi/2$), and the turning-point variable*

$$
w_{\text{tp}}(z_r) = \frac{i\pi}{2} - \eta(z_r) = \ln\frac{1 + s}{-i z_r} - s \qquad \bigl(w_{\text{tp}}(i) = 0\bigr).
$$

*1. **Debye regime** ($|\alpha \eta| \gg 1$ away from $z_r = \pm i$, $p = 1/s$):*

$$
K_\alpha(\alpha z_r) \sim \sqrt{\frac{\pi}{2\alpha}} \frac{e^{-\alpha\eta}}{\sqrt{s}} \sum_{m=0}^\infty (-1)^m \frac{U_m(p)}{\alpha^m}, \qquad
I_\alpha(\alpha z_r) \sim \frac{e^{\alpha\eta}}{\sqrt{2\pi\alpha s}} \sum_{m=0}^\infty \frac{U_m(p)}{\alpha^m} + (\text{Stokes } e^{-\alpha\eta} \text{ term across } \operatorname{Im}(\alpha\eta) \text{ anti-Stokes/cut}),
$$

*where $U_0(p)=1$ and $U_{m+1}(p) = \frac{1}{2}p^2(1-p^2)U_m'(p) + \frac{1}{8}\int_0^p (1-5t^2)U_m(t)\,dt$.*

*2. **Uniform Airy turning-point regime** (including $z_r \to \pm i$ where $s \to 0$):* Setting $\frac{2}{3}\zeta^{3/2} = w_{\text{tp}}(z_r)$ analytically unwraps the square-root singularity at $z_r = i$, mapping $z_r = i$ conformally to $\zeta = 0$ where $\bigl(\frac{4\zeta}{1+z_r^2}\bigr)^{1/4}$ is holomorphic and nonzero:

$$
I_\alpha(\alpha z_r) \sim e^{i\pi\alpha/2} \left(\frac{4\zeta}{1+z_r^2}\right)^{1/4} \left[ \frac{\operatorname{Ai}(\alpha^{2/3}\zeta)}{\alpha^{1/3}} \sum_{k=0}^\infty \frac{A_k(\zeta)}{\alpha^{2k}} + \frac{\operatorname{Ai}'(\alpha^{2/3}\zeta)}{\alpha^{5/3}} \sum_{k=0}^\infty \frac{B_k(\zeta)}{\alpha^{2k}} \right],
$$

*and analogously $K_\alpha(\alpha z_r)$ via the rotated Airy branch $\operatorname{Ai}(e^{-2\pi i/3}\alpha^{2/3}\zeta)$ and $\operatorname{Ai}'$, using [DLMF 10.20](https://dlmf.nist.gov/10.20) connection coefficients $A_k(\zeta), B_k(\zeta)$.*

---

## 2. Algorithm and Regional Dispatch

Both CPU and CUDA share a single stateless evaluation kernel `eval_shift` operating exclusively on extended floating-point exponent-mantissa pairs $(v, s_{\text{hi}}, s_{\text{lo}})$ representing $v \cdot e^{s_{\text{hi}} + s_{\text{lo}}}$ with $v \in \mathbb{C}$, bypassing `binary64` intermediate overflow/underflow completely.

### 2.1 Canonicalization and Double-Double Phase Preservation

1. **Domain & Origin Guard:** Reject $\nu \notin [0,1)$, nonfinite $z$, negative/noninteger shifts ($n_{\text{hi}} < 0$), and out-of-range lengths with `OUT_OF_DOMAIN`; evaluate exact $z = 0$ analytically (`1+0j` if $\nu=n=0$ for $J/I$, `0j` for higher orders, `SINGULAR` for nonempty $Y/K$).
2. **Coordinate Transformation:** Record `left = x < 0`, `lip = copysign(1, y)`, reflect $q = (-x, -y)$ on the left half-plane, and rotate $w = (t q_y, -t q_x)$ for $J/Y$ or $w = (q_x, q_y)$ for $I/K$ without rounding.
3. **Extended Arithmetic (`dd` / `cdd`):** Maintain high/low `binary64` limbs via error-free transformations (`two_sum`, Dekker–Veltkamp `two_prod`, `dd_add`, `dd_mul`, `dd_div`, `dd_sqrt`, `dd_exp`, `dd_log`, `dd_atan2`, `cdd_sqrt`, `cdd_log`, `cdd_cbrt`). Preserve Payne–Hanek accuracy for huge imaginary arguments by feeding the unrounded coordinate `wq.imag` directly into `math.cos`/`math.sin` whenever $\alpha\eta$ splits as `wq + Δ`.

### 2.2 Six-Regime Dispatch Map

Let $r = \max(|x|, |y|)$, $r_w = \max(\operatorname{Re} w, |\operatorname{Im} w|)$, $\rho = |w|$ (saturated at $r_w$ above $2^{500}$), and $\alpha = \alpha_{\text{hi}} + \alpha_{\text{lo}} = \nu + n_{\text{hi}} 2^{32} + n_{\text{lo}}$.

| Regime | Selection Condition | Numerical Method |
| --- | --- | --- |
| **R1: Huge Argument $O(1)$** | $r_w \ge 2^{30}$ and $\alpha^2/r_w < 2^{-45}$ | Leading (`terms=0`) Hankel carrier (`wq.imag`) + scaled Stokes term |
| **R5A: Olver Debye (Large $r$)** | $n \ge 28$ and $r_w > 2\alpha$ | `cdd` Debye $\Delta(u)$, $u = \alpha/w_q$; $\le 16$ Debye $U_m$ polynomials; Stokes across $\operatorname{Im}(\alpha\eta) > \frac{\pi}{2}\alpha$ when $\operatorname{Re}(\alpha\eta) < 40$ |
| **R5B-i: Olver Airy Turning Point** | $n \ge 28$, $r_w \le 2\alpha$, $\|W_{\text{tp}}\| < 24$ | Regular series for $\sigma = \delta(2-\delta)$ ($\|\sigma\|\le 0.15$) or branch-safe `cdd_cbrt` before squaring ($\|\sigma\| > 0.15$); degree-22 `_AB_TAYLOR` ($\|\zeta\|\le 0.65$) or direct `_AIRY_A`/`U_m` sum ($\|\zeta\| > 0.65$); scaled `airy_scaled` (`k_integral_scaled` for $\|\arg Z\| \le \pi/3, \|Z\| > 5.5$, else 70-term `cdd` Maclaurin) |
| **R5B-ii: Olver Debye (Small $r$)** | $n \ge 28$, $r_w \le 2\alpha$, $\|W_{\text{tp}}\| \ge 24$ | Tiny-$r$ ($r_w < 2^{-60}\alpha$) Stirling-Debye at $t=1$; else `debye_sums` ($16$ terms) with branch-consistent $w_{\text{tp}}$ (for $\operatorname{Im} w_q \ge \operatorname{Re} w_q$) or direct `cdd` $\alpha\eta$, plus Stokes term when $\operatorname{Im} w_{\text{tp}} < 0$ |
| **R4: Moderate-Order Hankel** | $\rho > 120$ and $n \le 27$ | Conjugated first-quadrant scaled Hankel series ($\le 56$ terms) with exact split order factors $(\nu + n)$ and Stokes activation for $\operatorname{Re} w_q < 40$ |
| **R3: Intermediate Recurrence** | $2.5 < \rho \le 120$ and $n \le 27$ | Seed $(K_\mu, K_{\mu+1})$ via `k_integral_scaled` ($\rho \le 35$, $t=e^{s/8}$, $k\in[-576, 44]$) or Hankel ($\rho > 35$), advance $K$ upward with $2^{400}$ exponent normalization; recover $I_j$ (when `want_i`) by projective backward Miller recurrence normalized via Wronskian |
| **R2: Small-Argument Disk** | $0 < r \le 2.5$ and $n \le 27$ | 48-term compensated Frobenius `i_series` + cancellation-free `k_seeds` (normalized mantissa for $r_w < 2^{-500}$) + upward $K$ recurrence; subnormal half-ULP tie preservation at $(\nu=0, j=1, r_w < 2^{-1022})$ |

Finally, `continue_value_scaled` combines the normalized $(I, s_I)$ and $(K, s_K)$ terms according to Theorem 1 in `dd` log-scale before `finalize_scaled` multiplies via `math.ldexp`, returning `RANGE_ERROR` on Cartesian overflow, `NUMERICAL_FAILURE` on complete nonzero underflow, and forcing `im = 0.0` on exact positive real inputs.

---

## 3. Comparison with Existing Literature

| Method / Implementation | Exact Order $\nu + n$ ($n < 2^{64}$) | Branch Cut $\operatorname{Im} z = \pm 0$ | Architecture & GPU Suitability | Key Differences vs. `numba-bessel` |
| --- | --- | --- | --- | --- |
| **AMOS / ACM TOMS 644** ([Amos 1986](https://doi.org/10.1145/7921.214331), [SAND83-0086](https://doi.org/10.2172/6148453), [SAND83-0643](https://doi.org/10.2172/5903937)); **SciPy XSF** | Single `double` $\nu$ (loses bits above $2^{53}$) | Not consistently honored at $\pm 0$ | Fortran/C++ sequential CPU state machine (`zbesj`/`zbesk`) | AMOS couples all sequences/regions with `F64` dynamic range, conservative range exits, and rounded `fnu` |
| **Thompson–Barnett `BESSCC`** ([CPC 1987](https://doi.org/10.1016/0010-4655(87)90011-7)) | Rounded `double` $\nu$ | Complex cut only | Extended Steed CF2 + Temme sum + Miller | Work scales as $O(\|\alpha\| + \|z\|)$ with no uniform Airy/Debye large-order turning-point shortcut; CF2 tail uncertified near anti-Stokes |
| **Gil–Segura–Temme** ([CWI / TOMS](https://ir.cwi.nl/pub/4311)) | Focused ranges | Complex right/full | Quadrature + Chebyshev/uniform asymptotics | Targets high-reliability host $I_\nu/K_\nu$; lacks unified GPU SIMT kernel covering all $4$ families up to $n < 2^{64}$ |
| **Dunster–Gil–Segura** ([2017](https://arxiv.org/abs/1607.08269), [2021](https://arxiv.org/abs/2009.04666)) & **Dunster** ([2024](https://arxiv.org/abs/2412.12595)) | Real/large $\nu$ | Analytic continuation | Computable error bounds for Olver Airy $U_m, A_k, B_k$ | Provides rigorous turning-point error theory underlying Region 5B-i coefficients |
| **Zaghloul–Johnson** ([2025/2026](https://arxiv.org/abs/2505.09770), [Parts II–III](https://arxiv.org/abs/2606.14839)) | Rounded `double` / quad | Standard complex | Adaptive host CPU portfolio | Demonstrates AMOS over-conservative underflow/overflow exits; host-oriented without CUDA-MLIR Array-API single-kernel dispatch or exact split order |
| **Bremer** ([2017](https://arxiv.org/abs/1705.07820)) / **Hong et al. GPU Log-Bessel** | Restricted subsets | Real / specific $\log I_\nu$ | Phase functions / GPU log-Bessel | Specialized for real turning oscillations or $\log I_\nu$ rather than all four unscaled complex Bessel families |
| **Johansson / FLINT–Arb** ([2017](https://arxiv.org/abs/1606.06977)) | Arbitrary real balls | Rigorous interval branch | Arbitrary-precision CPU ball arithmetic (`acb`) | Serves as our **offline verification oracle**, not a fixed-width SIMT GPU `binary64` runtime |

---

## 4. Implementation Details, API, and Qualification

### 4.1 Package Layout and Dynamic CPU/CUDA Dispatch

The implementation uses four single-purpose modules in `src/numba_bessel/`:

- **`_constants.py`**: family/status enum codes, IEEE limits, double-double mathematical constants (`_LN2_HI/LO`, `_PI_HI/LO`, `_TWOPI_0..3`, `_SQRT2_2`, `_SQRT3_2`, `_AI_C1/C2`), and precomputed lookup tables (`_ZETA`, `_U_FLAT`/`_U_OFFSETS`, `_AIRY_A`, `_AB_TAYLOR`).
- **`_kernels.py`**: parameterized `_build(compile_fn)` generating identical device-safe numerical routines (`eval_one`, `fill`) for both `numba.njit(fastmath=False)` and `numba_cuda_mlir.cuda.jit(device=True, fastmath=False)`. Shift offsets exceeding signed `int64` are passed as `(n_hi, n_lo)` signed `int64` limbs to work around `uint64` division bugs and avoid double compilation in CUDA-MLIR 0.6.1. Kernels avoid `*args` unpacking (`ast.Starred`) and constant complex tuples in `co_consts` to satisfy CUDA-MLIR lowering constraints.
- **`_main.py`**: unified user API (`besselj`, `bessely`, `besseli`, `besselk`, and `*_all`) dispatching dynamically at runtime:
  - **Scalars:** call CPU `@njit` kernels (`_eval_cpu` / `_fill_cpu`) directly with zero batch overhead.
  - **CPU inside `@njit(fastmath=False)`:** registered via `@overload(..., prefer_literal=True)` across literal `return_status=False/True`, preserving `np.ndarray` sequences and exact scalar return types in nopython mode.
  - **Array-API arrays (CPU & CUDA):** via `array-api-compat` (`array_namespace`), inputs broadcast via `xp.broadcast_arrays`, flatten 1-D, and route either to parallel CPU `_batch_cpu` (`numba.prange`) or zero-copy CUDA via `cuda.as_cuda_array` into a **single lazily-compiled `@cuda.jit` kernel `_bessel_cuda`** when the array resides on CUDA (`"cuda"`/`"gpu"` device or `__cuda_array_interface__`). Both PyTorch CUDA / CuPy Array-API arrays and raw `numba_cuda_mlir` `DeviceNDArray`s execute on GPU without host fallback, returning arrays of the caller's namespace and device.
- **`__init__.py`**: exports the eight Bessel callables, five status codes (`OK = 0`, `OUT_OF_DOMAIN = 1`, `NUMERICAL_FAILURE = 2`, `RANGE_ERROR = 3`, `SINGULAR = 4`), and `__version__`.

### 4.2 Return Value Contract

- Default `return_status=False` returns `values` directly (`complex` scalar, `ndarray` / Array-API array, or `DeviceNDArray`), filling failed elements (`OUT_OF_DOMAIN`, `NUMERICAL_FAILURE`, `RANGE_ERROR`, `SINGULAR`) with complex `nan+nanj`.
- Setting `return_status=True` returns `(values, status)` where `status` is an `int` (scalar inputs) or an `int32` array of the broadcasted coordinate shape matching the input backend and device.
- Negative/noninteger `n_end` returns an empty `(*shape, 0)` sequence with `OUT_OF_DOMAIN`; `n_end` above native host address capacity raises `MemoryError`.

### 4.3 Empirical Qualification vs. FLINT 3.3.1

All gates compare outputs against exact-dyadic `python-flint` / `FLINT` `acb` enclosures under the derivative-scaled complex budget $2^{-40}\max\bigl(|F|, |z F'| / (16\max(1, |z|))\bigr) + 2^{-1074}$ (full-range) and $2^{-40}\max(|F|, |z F'|/16)$ (bounded corpus) on both CPU (`@njit`, NumPy, CPU Array-API) and real GPU (`numba-cuda-mlir 0.6.1`, RTX 4070 SUPER, `NUMBA_BESSEL_REQUIRE_GPU=1`):

- **Unified release suite (`NUMBA_BESSEL_SWEEP=1 pytest -s`):** **56 passed** (0 failed, 0 skipped, `213.27s` on RTX 4070 SUPER with `NUMBA_BESSEL_REQUIRE_GPU=1`), covering the 3 `README.md` Sybil doctest blocks, fixed/root/lip/cut corpora, $72 + 2048$ stratified random rows per family on CPU and CUDA, `@njit` overloads, Array-API CPU/GPU dispatch, per-element `DeviceNDArray` shifts up to $2^{64}-1$, full-range sequences through overflow and `n_end=0` edges, and FLINT oracle self-tests.
- **Extended strict gate (`pytest -s tests/full_range_gate.py`):** **46 passed** (0 failed, 0 skipped, `185.84s` on RTX 4070 SUPER with `NUMBA_BESSEL_REQUIRE_GPU=1`), verifying native `int64`/`uint64` shifts up to $2^{64}-1$ ($r = 2^{200}$), turning-angle stresses, all region seams, turning points up to $n = 5000$ and decidable $10^5, 10^9, 2^{53}+1$, adjacent range/underflow boundaries, a 480-case 6-regime stratified sweep, 5000-column sequences ($\max|\text{CPU}-\text{CUDA}| < 10^{-14}$), and turning-point Wronskians at $n=10^5$ and $n=2^{53}+1$ within $\le 10^{-13}$ relative accuracy.
