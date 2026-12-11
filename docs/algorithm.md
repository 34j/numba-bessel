# Mathematical Foundations, Algorithm, and Literature Comparison

`numba-bessel` evaluates the six principal-sheet complex Bessel and Hankel functions
$J_\nu(z)$, $Y_\nu(z)$, $I_\nu(z)$, $K_\nu(z)$, $H_\nu^{(1)}(z)$, and $H_\nu^{(2)}(z)$
across all finite IEEE 754 `binary64` arguments $z = x + i y$ and all real orders
$|\nu| < 2^{53}$, together with contiguous order sequences
$\nu, \nu+1, \dots, \nu+n_{\text{end}}-1$ computed by recurrence and first derivatives.

---

## 1. Mathematical Foundations and Theorems

### 1.1 Real-Order Splitting and Negative-Order Reflection

Every representable order $|\nu| < 2^{53}$ splits into an integer index
$m = \operatorname{round}(\nu) \in (-2^{53}, 2^{53})$ and a reduced base order
$\mu = \nu - m \in [-1/2, 1/2]$ (exact by Sterbenz's lemma on $|\nu| < 2^{52}$
with $\mu = 0$ on $|\nu| \ge 2^{52}$). Phases modulo $2\pi$ and $\pi$ follow from
$m \bmod 4$ and $\mu$ (`full_phase` uses Sterbenz reduction around $\pm 1/2$ via
$\sin(\pi(1/2 \mp \mu))$ so $\cos(\pi\mu)$ never loses digits near $|\mu| = 1/2$):

$$
e^{s i \pi \nu / 2} = e^{s i \pi \mu / 2}\, (s i)^{m \bmod 4},
\qquad
e^{s i \pi \nu} = (-1)^m e^{s i \pi \mu},
\qquad s \in \{-1, +1\}.
$$

On the negative real cut $(-\infty, 0)$, the sign bit $s = \operatorname{signbit}(\operatorname{Im} z)$
selects the upper ($+0 \implies s=+1$) or lower ($-0 \implies s=-1$) lip prior
to coordinate transformation. Negative orders $\nu = -\beta < 0$ ($\beta = j + \mu_{\text{eff}} > 0$)
reduce cleanly to positive order $\beta$ without dividing by $\sin(\pi\beta)$:

**Theorem 1 (Right-Half-Plane Reduction, Negative-Order Reflection, and Cut Continuation, [DLMF 10.2](https://dlmf.nist.gov/10.2), [10.11](https://dlmf.nist.gov/10.11), [10.27](https://dlmf.nist.gov/10.27), [10.34](https://dlmf.nist.gov/10.34)).**
*On the closed right half-plane ($\operatorname{Re} q \ge 0$), let $t = \operatorname{sign}(\operatorname{Im} q) \in \{-1, +1\}$ (`+1` when $\operatorname{Im} q = +0$) and rotate $w = -t i q$ so $\operatorname{Re} w \ge 0$. For $\beta > 0$:*

$$
\begin{aligned}
J_\beta(q) &= e^{t i \pi \beta / 2} I_\beta(w), &
Y_\beta(q) &= t i J_\beta(q) - \frac{2}{\pi} e^{-t i \pi \beta / 2} K_\beta(w), \\
K_{-\beta}(q) &= K_\beta(q), &
I_{-\beta}(q) &= I_\beta(q) + \frac{2}{\pi}\sin(\pi\beta)\, K_\beta(q), \\
J_{-\beta}(q) &= e^{-t i \pi \beta / 2}\!\left[I_\beta(w) + \frac{2}{\pi}\sin(\pi\beta)\,K_\beta(w)\right]\!, &
Y_{-\beta}(q) &= e^{-t i \pi \beta / 2}\!\left[t i\, I_\beta(w) - \frac{2}{\pi}\cos(\pi\beta)\,K_\beta(w)\right]\!.
\end{aligned}
$$

*For $\operatorname{Re} z < 0$, write $q = -z = z e^{-s i\pi}$ with cut lip $s \in \{-1, +1\}$ and propagate every term by analytic continuation $I_\alpha(z) = e^{s i\pi\alpha} I_\alpha(q)$, $K_\alpha(z) = e^{-s i\pi\alpha} K_\alpha(q) - s i\pi I_\alpha(q)$, $J_\alpha(z) = e^{s i\pi\alpha} J_\alpha(q)$, and $Y_\alpha(z) = e^{-s i\pi\alpha} Y_\alpha(q) + 2 s i \cos(\pi\alpha) J_\alpha(q)$ (exact at integers and half-integers by removable continuity). For Hankel functions ($\sigma \in \{+1, -1\}$ for $H^{(1)}, H^{(2)}$), set $s = \sigma$ on $(0, \infty)$ (no cut) so $\operatorname{Re} w \ge 0$ throughout $\mathbb{C}\setminus\{0\}$:*

$$
\begin{aligned}
s = \sigma:\quad H_\beta^{(\sigma)}(z) &= -\frac{2i\sigma}{\pi} e^{-\sigma i\pi\beta/2} K_\beta(w), &
H_{-\beta}^{(\sigma)}(z) &= -\frac{2i\sigma}{\pi} e^{+\sigma i\pi\beta/2} K_\beta(w), \\
s = -\sigma:\quad H_\beta^{(\sigma)}(z) &= 2 e^{-\sigma i\pi\beta/2} I_\beta(w) - \frac{2i\sigma}{\pi} e^{+\sigma i\pi\beta/2} K_\beta(w), &
H_{-\beta}^{(\sigma)}(z) &= 2 e^{+\sigma i\pi\beta/2} I_\beta(w) - \frac{2i\sigma}{\pi} e^{+3\sigma i\pi\beta/2} K_\beta(w).
\end{aligned}
$$

**Proof.** On $-\pi < \arg q \le \pi$, substituting $z = q e^{s i\pi}$ into $Y_\alpha(z) = \frac{J_\alpha(z)\cos(\pi\alpha) - J_{-\alpha}(z)}{\sin(\pi\alpha)}$ ([DLMF 10.2.3](https://dlmf.nist.gov/10.2.E3)) and $K_\alpha(z) = \frac{\pi}{2}\frac{I_{-\alpha}(z)-I_\alpha(z)}{\sin(\pi\alpha)}$ ([DLMF 10.27.4](https://dlmf.nist.gov/10.27.E4)) cancels $\sin(\pi\alpha)$ via $\frac{e^{s i\pi\alpha}-e^{-s i\pi\alpha}}{\sin(\pi\alpha)} = 2 s i$. For negative orders $\alpha = -\beta$ on $\operatorname{Re} q \ge 0$, combining $J_{-\beta}(q) = \cos(\pi\beta) J_\beta(q) - \sin(\pi\beta) Y_\beta(q)$ and $Y_{-\beta}(q) = \sin(\pi\beta) J_\beta(q) + \cos(\pi\beta) Y_\beta(q)$ with $J_\beta(q) = p_t I_\beta(w)$ and $Y_\beta(q) = t i\, p_t I_\beta(w) - \frac{2}{\pi} p_{-t} K_\beta(w)$ yields $(p_t \cos(\pi\beta) - t i \sin(\pi\beta)\, p_t) I_\beta(w) + \frac{2}{\pi}\sin(\pi\beta) p_{-t} K_\beta(w) = p_{-t}\!\left[I_\beta(w) + \frac{2}{\pi}\sin(\pi\beta) K_\beta(w)\right]$, and analogously $Y_{-\beta}(q)$ using $p_t \sin(\pi\beta) + t i \cos(\pi\beta) p_t = t i\, p_{-t}$. In particular, at negative integers ($\sin\pi\beta = 0$) $J_{-m}, I_{-m}$ need no $K_m$ term, and at negative half-integers ($\cos\pi\beta = 0$) $Y_{-m-1/2}$ needs no $K_{m+1/2}$ term. Applying cut continuation at $\alpha = -\beta$ rotates $p_s(\beta)^{-1} = e^{-s i\pi\beta}$ onto every amplitude. Forming $H_\alpha^{(\sigma)}(z) = J_\alpha(z) + i\sigma Y_\alpha(z)$ cancels $I_\beta(w)$ identically on the decaying half-plane and cut lip $s = \sigma$ (including $(0, \infty)$), while $s = -\sigma$ keeps both $I_\beta$ and $K_\beta$; negative orders satisfy $H_{-\beta}^{(\sigma)}(z) = e^{\sigma i\pi\beta} H_\beta^{(\sigma)}(z)$ ([DLMF 10.4.6](https://dlmf.nist.gov/10.4.E6)). $\blacksquare$

### 1.2 Small-Argument Series and Cancellation-Free $K_\mu$ Seed

For shifted base order $\mu \in [-1/2, 1/2]$ and nonnegative integer shift $j \ge 0$ ($\beta = j + \mu \ge 0$), the Frobenius power series

$$
I_\beta(w) = \frac{(w/2)^\beta}{\Gamma(1+\beta)} \sum_{k=0}^{\infty} \frac{(w^2/4)^k}{k!\,(\beta+1)_k}
$$

converges everywhere on $\mathbb{C}$. By contrast, $K_\mu(w) = \frac{\pi}{2}\frac{I_{-\mu}(w) - I_\mu(w)}{\sin(\pi\mu)}$ suffers $O(|\mu|^{-1})$ catastrophic cancellation near $\mu \to 0$.

**Theorem 2 (Cancellation-Free $K_\mu$ Seed, [Temme 1975](https://doi.org/10.1016/0021-9991(75)90032-7), [DLMF 10.27.4](https://dlmf.nist.gov/10.27.E4)).**
*For $|\mu| \le 1/2$ and $\operatorname{Re} w \ge 0$, $w \ne 0$, let $L_k(\beta) = \beta \ln(w/2) - \ln\Gamma(1+\beta+k)$, with even part $E_k(\mu) = \frac{1}{2}[L_k(\mu) + L_k(-\mu)]$ and odd quotient $d_k = \frac{L_k(\mu) - L_k(-\mu)}{2\mu}$. Then:*

$$
K_\mu(w) = -\frac{1}{\operatorname{sinc}(\pi\mu)} \sum_{k=0}^\infty \frac{(w^2/4)^k}{(k!)^2}\, e^{E_k(\mu)}\, d_k\, \operatorname{sinhc}(\mu d_k),
$$

*and differentiating in $w$ recovers $w K_{\mu+1}(w) = \mu K_\mu(w) - w K_\mu'(w)$ cleanly via*

$$
\bigl(\mu - w\partial_w\bigr)\Bigl[\bigl(\tfrac{w^2}{4}\bigr)^k d_k \operatorname{sinhc}(\mu d_k)\Bigr]
= -\bigl(\tfrac{w^2}{4}\bigr)^k \Bigl[2k\, d_k \operatorname{sinhc}(\mu d_k) + e^{-\mu d_k}\Bigr]
$$

*by $\cosh(\mu d_k) - \sinh(\mu d_k) = e^{-\mu d_k}$, eliminating cancellation across $|\mu| \le 1/2$.*

**Proof.** Expanding $I_{-\mu}(w) - I_\mu(w) = \sum_{k=0}^\infty \frac{(w^2/4)^k}{(k!)^2}[e^{L_k(-\mu)} - e^{L_k(\mu)}]$ and dividing by $\frac{2}{\pi}\sin(\pi\mu) = 2\mu\,\operatorname{sinc}(\pi\mu)$ cancels $\mu$ analytically via $\sinh(\mu d_k)/\mu = d_k\,\operatorname{sinhc}(\mu d_k)$, where $\operatorname{sinc}(\pi\mu) \ge 2/\pi$. Computing $E_0(\mu), d_0$ from the Maclaurin series $\ln\Gamma(1+\mu) = -\gamma\mu + \sum_{m=2}^\infty (-1)^m \frac{\zeta(m)}{m}\mu^m$ and advancing $E_{k+1} = E_k - \tfrac{1}{2}\ln(1 - (\mu/(k+1))^2)$ and $d_{k+1} = d_k - \frac{\operatorname{atanhc}(\mu/(k+1))}{k+1}$ eliminates every $0/0$ singularity. $\blacksquare$

### 1.3 Integral Representation, Hankel Asymptotics, and Recurrence Stability

1. **Scaled Integral Representation ([DLMF 10.32.9](https://dlmf.nist.gov/10.32.E9)).** For $\operatorname{Re} w \ge 0, w \ne 0$ and $a = \beta + 1/2 > 0$:

   $$
   e^w K_\beta(w) = \frac{\sqrt{\pi/(2w)}}{\Gamma(\beta + \tfrac{1}{2})} \int_0^\infty e^{-t} t^{\beta - 1/2} \left(1 + \frac{t}{2w}\right)^{\beta - 1/2} dt.
   $$

   Substituting $t = e^s$ gives doubly exponential decay as $s \to \pm\infty$ for fast fixed quadrature.
2. **Three-Term Recurrences and Wronskian ([DLMF 10.28.2](https://dlmf.nist.gov/10.28.E2), [10.29.1](https://dlmf.nist.gov/10.29.E1); [Olver 1967](https://doi.org/10.6028/jres.071B.010); [Sookne 1973](https://doi.org/10.6028/jres.077B.013)).** In $\operatorname{Re} w \ge 0$:

   $$
   K_{\beta+1}(w) = K_{\beta-1}(w) + \frac{2\beta}{w} K_\beta(w) \quad (\text{forward-dominant}),
   \qquad
   I_{\beta-1}(w) = I_{\beta+1}(w) + \frac{2\beta}{w} I_\beta(w) \quad (\text{backward-dominant}),
   $$

   with exact Wronskian $I_\beta(w) K_{\beta+1}(w) + I_{\beta+1}(w) K_\beta(w) = \frac{1}{w}$.
3. **Hankel Large-Argument Asymptotics and Stokes Continuation ([DLMF 10.40](https://dlmf.nist.gov/10.40), [Nemes 2017](https://doi.org/10.1017/S0956792517000183)).** For $|w| \gg \beta^2 + 1$, $K_\beta(w) \sim \sqrt{\frac{\pi}{2w}} e^{-w} \sum_n a_n(\beta) w^{-n}$ and $I_\beta(w) \sim \frac{e^w}{\sqrt{2\pi w}}\sum_n (-1)^n a_n(\beta) w^{-n} + \frac{i e^{i\pi\beta}}{\pi} K_\beta(w)$ across the imaginary axis ($\operatorname{Re} w < 40$).

### 1.4 Olver Uniform Large-Order Expansions

**Theorem 3 (Olver Uniform Asymptotics, [Olver 1954](https://doi.org/10.1098/rsta.1954.0021), [DLMF 10.41](https://dlmf.nist.gov/10.41)).**
*With $w = \beta z_r$ ($\operatorname{Re} z_r \ge 0$, $|\arg z_r| \le \pi/2$), define $s = \sqrt{1 + z_r^2}$, the complex Debye exponent $\eta(z_r) = s + \ln\frac{z_r}{1+s}$ (where $\eta(i) = i\pi/2$), and the turning-point variable*

$$
w_{\text{tp}}(z_r) = \frac{i\pi}{2} - \eta(z_r) = \ln\frac{1+s}{-i z_r} - s \qquad \bigl(w_{\text{tp}}(i) = 0\bigr).
$$

*Away from $z_r = \pm i$ ($|\beta w_{\text{tp}}| \ge 24$), $K_\beta(\beta z_r)$ and $I_\beta(\beta z_r)$ follow Debye expansions in $p = 1/s$ and $U_m(p)$ (with Stokes continuation for $I_\beta$ across $\operatorname{Im}(\beta\eta) > \frac{\pi}{2}\beta$ / $\operatorname{Im} w_{\text{tp}} < 0$). Near the turning point ($|\beta w_{\text{tp}}| < 24$), setting $\frac{2}{3}\zeta^{3/2} = w_{\text{tp}}(z_r)$ yields the uniform Airy representation in $\operatorname{Ai}(\beta^{2/3}\zeta)$ and $\operatorname{Ai}(e^{-2\pi i/3}\beta^{2/3}\zeta)$ with connection sums $A_k(\zeta), B_k(\zeta)$ ([DLMF 10.20](https://dlmf.nist.gov/10.20)).*

---

## 2. Algorithm and Regional Dispatch

### 2.1 Pointwise Canonical Evaluation (`eval_ik_scaled` / `eval_order`)

All single-point evaluations work on normalized scaled pairs $(v, s_{\text{hi}}, s_{\text{lo}})$ representing $v \cdot e^{s_{\text{hi}} + s_{\text{lo}}}$ with $v \in \mathbb{C}$, eliminating intermediate overflow/underflow across `binary64`, and compute double-double (`dd`/`cdd`) phases and turning maps to absorb $O(\beta)$ amplification and cancellation near $z_r = \pm i$.

| Regime | Selection Condition | Numerical Method |
| --- | --- | --- |
| **Origin** | $\|x\| = \|y\| = 0$ | Analytical: `SINGULAR` for $Y, K, H^{(1)}, H^{(2)}$ or negative noninteger $J, I$; `1+0j` at $\nu=0$, else `0j` |
| **R1: Huge Argument $O(1)$** | $r_w \ge 2^{30},\; \beta^2/r_w < 2^{-45}$ | Leading (`terms=0`) Hankel carrier (`wq.imag`) + scaled Stokes term |
| **R5A: Olver Debye (Large $r$)** | $j \ge 28,\; r_w > 2\beta$ | `cdd` Debye $\Delta(u)$, $u = \beta/w_q$; $\le 16$ $U_m(p)$ terms; Stokes continuation |
| **R5B-i: Olver Airy Turning Point** | $j \ge 28,\; r_w \le 2\beta,\; \|W_{\text{tp}}\| < 24$ | Regular $\sigma$-series ($\|\sigma\|\le 0.15$) or branch-safe `cdd_cbrt` before squaring; `_AB_TAYLOR` or `_AIRY_A`/`U_m`; `airy_scaled` ($\|Z\| \ge 9$ complex asymptotics `airy_asymp_sector`, $5.5 < \|Z\| < 9$ `k_integral_pair_scaled`, or $z^3$-recurrence `airy_maclaurin_dd`) |
| **R5B-ii: Olver Debye (Small $r$)** | $j \ge 28,\; r_w \le 2\beta,\; \|W_{\text{tp}}\| \ge 24$ | Tiny-$r$ Stirling-Debye or `debye_sums` ($16$ terms) with branch-consistent $w_{\text{tp}}$ + Stokes |
| **R4: Moderate-Order Hankel** | $\rho > 120,\; j \le 27$ | Conjugated first-quadrant scaled Hankel series ($\le 56$ terms) + Stokes for $\operatorname{Re} w_q < 40$ |
| **R3: Intermediate Recurrence** | $2.5 < \rho \le 120,\; j \le 27$ | $(K_\mu, K_{\mu+1})$ via `k_integral_pair_scaled` ($h = 0.20$, exact geometric left tail, $\rho \le 22$) or Hankel ($\rho > 22$) + upward $K$ reusing $(K_j, K_{j+1})$; Wronskian-normalized backward Miller $I_j$ when `want_i` |
| **R2: Small-Argument Disk** | $0 < r \le 2.5,\; j \le 27$ | 48-term compensated Frobenius `i_series` + cancellation-free `k_seeds` + upward $K$; subnormal half-ULP tie preservation at $(\|\beta\| = 1, r_w < 2^{-1022})$ |

`continue_value_scaled` combines the canonical $(I_\beta, s_I)$ and $(K_\beta, s_K)$ terms via Theorem 1 in `dd` log scale before `finalize_scaled` reconstructs Cartesian `complex128` via `math.ldexp`, reporting `RANGE_ERROR` on overflow, `NUMERICAL_FAILURE` on nonzero underflow, and forcing `im = 0.0` on $x > 0, y = 0$ for `J`, `Y`, `I`, `K`.

### 2.2 Full-Recurrence Sequence Evaluation (`fill` / `fill_run`)

For sequences $\nu, \nu+1, \dots, \nu+n_{\text{end}}-1$:

1. **Zero-crossing split:** If $\nu < 0$ and $\nu + n_{\text{end}} > 0$, `[0, n_end)` splits into a reflected negative run (computed at increasing reflected order $\beta = |\alpha|$ from right to left toward $\alpha = \nu$) and a positive run, keeping recurrences strictly on $\beta \ge 0$.
2. **Short/extreme guard:** Sequences with length $\le 3$ or extreme radii ($r_w < 2^{-400}$ or $r_w > 2^{400}$) evaluate columns pointwise via the shared `eval_ik_scaled` core.
3. **Three amortized paths via a single static call site (zero dynamic allocation):** To prevent CUDA-MLIR's aggressive inliner from duplicating the Olver/Airy/double-double engine across every seed, tile-anchor, re-anchor, and fallback site, `fill` calls `fill_run` once inside a 2-iteration loop and `fill_run` dispatches all paths around a single static `eval_ik_scaled` call site:
   - **Path 1 (`want_k and not want_i`, right-half-plane `K`, decaying half-plane and positive real axis for `H1`/`H2`):** Anchors $(K_{j_0}, K_{j_0+1})$ from a single `eval_ik_scaled` call via returned `(kh, kh1)` (skipping a second anchor call when `r_has_k1` holds) and steps **forward** with $2^{\pm 400}$ binary rescaling into `(skh, skl)`, re-anchoring every `_REANCHOR = 256` steps in the oscillatory regime ($\beta < 1.05\rho$).
   - **Path 2 (`want_i and not want_k`, positive or negative-integer `J`/`I`, negative half-integer `Y`):** Anchors the top pair via `eval_ik_scaled` — using `i_seed_top` ($10 \le \rho \le 1024$, $j_{\text{hi}} \ge 28$) to overshoot the turning band by $\approx 6\rho^{1/3} + 18$ when `j_clear - j_hi <= 128` and warm up backward — and marches **backward** $t = N-1 \to 0$ directly into `out[row, col]` in 1 pass using 2 scalar registers (no second normalization pass), re-anchoring every `256` steps while $\beta < 1.05\rho$.
   - **Path 3 (`want_i and want_k`, general `Y`, left-half-plane `K`, negative noninteger `J`/`I`, growing half-plane `H1`/`H2`):** Processes sequences in fixed compile-time tiles of `_TILE = 64` using caller-supplied local buffers `(buf_i, buf_sh, buf_sl)`: sweeps backward $I$ per tile (also using `i_seed_top` turning-point overshoot when cheaper than direct Airy), carries forward $K$ across tiles (reusing `(kh, kh1)` and re-anchoring every `256` oscillatory steps), combines via `continue_value_scaled`, and recomputes any single severely cancelled column (`|val| < 1e-3 max(|ti|, |tk|)`) directly through the shared `eval_ik_scaled` engine.

---

## 3. Comparison with Existing Literature

| Method / Implementation | Order Domain | Branch Cut $\operatorname{Im} z = \pm 0$ | Architecture & Sequences | Key Differences vs. `numba-bessel` |
| --- | --- | --- | --- | --- |
| **AMOS / ACM TOMS 644** ([Amos 1986](https://doi.org/10.1145/7921.214331), [SAND83-0086](https://doi.org/10.2172/6148453), [SAND83-0643](https://doi.org/10.2172/5903937)); **SciPy XSF** | $\nu \ge 0$ (`double`) | Not consistently honored at $\pm 0$ | Fortran/C++ sequential CPU state machine (`zbesj`/`zbesk`) | AMOS uses `double`-exponent scaling heuristics and over-conservative overflow/underflow exits |
| **Thompson–Barnett `BESSCC`** ([CPC 1987](https://doi.org/10.1016/0010-4655(87)90011-7)) | $\nu \in \mathbb{R}$ (`double`) | Complex cut only | Extended Steed CF2 + Temme sum + Miller | Work grows as $O(\|\nu\| + \|z\|)$ with no uniform Olver turning-point shortcut; CF2 tail uncertified near anti-Stokes |
| **Gil–Segura–Temme** ([CWI / TOMS](https://ir.cwi.nl/pub/4311)) | Focused $I_\nu, K_\nu$ | Complex cut | Quadrature + Chebyshev/uniform asymptotics | Targets host $I_\nu/K_\nu$; lacks unified GPU SIMT kernel covering all 4 families through $\pm 2^{53}$ |
| **Dunster–Gil–Segura** ([2017](https://arxiv.org/abs/1607.08269), [2021](https://arxiv.org/abs/2009.04666)) & **Dunster** ([2024](https://arxiv.org/abs/2412.12595)) | Large real $\nu$ | Analytic continuation | Computable error bounds for Olver Airy $U_m, A_k, B_k$ | Supplies theoretical bounds behind Region 5B-i uniform coefficients |
| **Zaghloul–Johnson** ([2025/2026](https://arxiv.org/abs/2505.09770), [Parts II–III](https://arxiv.org/abs/2606.14839)) | Real $\nu$ (`double`) | Standard complex | Adaptive host CPU portfolio | Host-oriented without Array-API GPU dispatch or shared single-kernel CUDA-MLIR execution |
| **Bremer** ([2017](https://arxiv.org/abs/1705.07820)) / **Hong et al. GPU Log-Bessel** | Restricted subsets | Real / $\log I_\nu$ | Phase functions / GPU log-Bessel | Specialized for real oscillations or $\log I_\nu$ rather than all four unscaled complex families |
| **Johansson / FLINT–Arb** ([2017](https://arxiv.org/abs/1606.06977)) | $(\nu, z) \in \mathbb{C}^2$ | Rigorous interval branch | Arbitrary-precision CPU ball arithmetic (`acb`) | Serves as our **offline verification oracle**, not a fixed-width SIMT GPU runtime |

---

## 4. Implementation Details, API, and Qualification

### 4.1 Package Layout and Dynamic CPU/CUDA Dispatch

Five modules under `src/numba_bessel/` (`_constants.py`, `_kernels.py`, `_main.py`, `cli.py`, `__init__.py`):

- **`_constants.py`**: family/status codes, recurrence tuning constants (`_TILE = 64`, `_REANCHOR = 256`, `_ORDER_LIMIT = 2.0**53`), `dd`/`cdd` constants, and lookup tables.
- **`_kernels.py`**: parameterized `_build(compile_fn, *, cuda_libdevice=None)` compiling shared `eval_one` and full-recurrence `fill` routines for both `numba.njit(fastmath=False)` and `numba_cuda_mlir.cuda.jit(device=True, fastmath=False)`. When `cuda_libdevice` is provided on CUDA, `two_sum`, `two_prod`, `dd_add`, and `dd_mul` invoke `cuda.libdevice.{dadd_rn, dmul_rn, fma_rn}` so PTX emits explicit `.rn` instructions immune to `ptxas` DFMA contraction. Kernels avoid `*args` unpacking (`ast.Starred`) and constant complex tuples in `co_consts` to satisfy CUDA-MLIR lowering constraints, funnel sequence anchors and fallbacks through one static `eval_ik_scaled` call site in `fill_run` (keeping post-inline GPU IR to a single engine copy), and use `cuda.local.array(_TILE, ...)` on GPU and `np.empty(_TILE, ...)` on CPU.
- **`_main.py`**: unified user API (`jv`, `yv`, `iv`, `kv`, `hankel1`, `hankel2`, `*_all`, plus derivatives `jvp`, `yvp`, `ivp`, `kvp`, `h1vp`, `h2vp`, and `*_all` up to `n=1`) with dynamic runtime dispatch:
  - **Scalars:** call CPU `@njit` kernels (`_eval_cpu` / `_fill_cpu` and `_eval_deriv1_cpu` / `_fill_deriv1_cpu`) directly.
  - **Inside CPU `@njit(fastmath=False)`:** registered via `@overload(..., prefer_literal=True)` over literal `return_status=False/True`.
  - **Array-API arrays (CPU & CUDA):** via `array-api-compat` (`array_namespace`), inputs broadcast via `xp.broadcast_arrays`, flatten 1-D, and route either to parallel CPU `_batch_cpu` (`numba.prange`) or zero-copy CUDA via `cuda.as_cuda_array` into ONE lazily compiled 5-argument kernel `_bessel_cuda(kind, nu, z, out, status)` when arrays reside on CUDA (`"cuda"`/`"gpu"` device or `__cuda_array_interface__`). Both PyTorch CUDA / CuPy Array-API arrays and custom Array-API CUDA wrappers execute on GPU with zero host fallback.
- **`__init__.py`**: exports the twenty-four Bessel and Hankel value/derivative callables (`{j,y,i,k}v`, `hankel{1,2}`, `*_all`, `{j,y,i,k,h1,h2}vp`, `*_all`), five status codes (`OK = 0`, `OUT_OF_DOMAIN = 1`, `NUMERICAL_FAILURE = 2`, `RANGE_ERROR = 3`, `SINGULAR = 4`), and `__version__`.

### 4.2 Return Value Contract

- `{j,y,i,k}v(nu, z, *, return_status=False)`, `hankel{1,2}(nu, z, *, return_status=False)`, their `*_all(nu, z, n_end, *, return_status=False)` sequence variants, `{j,y,i,k,h1,h2}vp(nu, z, n=1, *, return_status=False)`, and `{j,y,i,k,h1,h2}vp_all(nu, z, n_end, n=1, *, return_status=False)` return `values` by default (`complex` scalar or Array-API array matching input backend & device), filling failed entries with `nan+nanj`. Derivative order `n` accepts `0` or `1` (`NotImplementedError` for `n > 1`, `ValueError` for `n < 0`, `TypeError` for non-integer `n`).
- Setting `return_status=True` returns `(values, status)` with `int` or `int32` array status codes. Negative/noninteger `n_end` yields empty `(*shape, 0)` with `OUT_OF_DOMAIN`; `n_end` exceeding native allocation capacity raises `MemoryError`.

### 4.3 Empirical Qualification vs. FLINT 3.3.1

All gates compare outputs against exact-dyadic `python-flint` / `FLINT` `acb` enclosures under the derivative-scaled complex budget $2^{-40}\max\bigl(|F|, |z F'| / (16\max(1, |z|))\bigr) + 2^{-1074}$ (full-range) and $2^{-40}\max(|F|, |z F'|/16)$ (bounded corpus) on both CPU (`@njit`, NumPy, CPU Array-API) and real GPU (`numba-cuda-mlir 0.6.1`, RTX 4070 SUPER, `NUMBA_BESSEL_REQUIRE_GPU=1`):

- **Unified release suite (`NUMBA_BESSEL_SWEEP=1 NUMBA_BESSEL_REQUIRE_GPU=1 pytest -s`):** 116 passed, 0 failed, 0 skipped in 490.81 s (`README.md` Sybil doctests, CLI/lazy-import checks, first-derivative `jvp`/`yvp`/`ivp`/`kvp`/`h1vp`/`h2vp` & `*_all` gates, CPU & RTX 4070 SUPER suites across all 6 families, negative-order gates, recurrence-vs-pointwise parity, Hankel symmetry/analyticity/decay gates, Array-API dispatch, 2048-row sweep, and `test_oracle.py`).
- **Extended strict gate (`NUMBA_BESSEL_REQUIRE_GPU=1 pytest -s tests/full_range_gate.py`):** 82 passed, 0 failed, 0 skipped in 370.11 s (large orders, turning angles, seams, 6-regime sweeps, range boundaries, 5000-column sequences across all 6 families, extreme underflow contracts, single-row 4096-order turning sequences, near-half-integer small-$|z|$ regression gate on `yv`/`hankel1`/`hankel2`, and turning-point Wronskians on CPU and RTX 4070 SUPER).
