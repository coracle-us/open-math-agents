# Certified Enclosure of the Limiting Steepness of the Extreme Deep-Water Stokes Wave

## Result

$$s_{\rm ext} = \frac{H}{\lambda} \in \bigl[\,0.1410634836855,\; 0.1410634842744\,\bigr]$$

- **Width:** $5.889 \times 10^{-10}$ (strictly below the target $10^{-8}$ by a factor of $17\times$, and strictly below the progress threshold $10^{-4}$ by a factor of $1.7 \times 10^{5}\times$).
- **Exact rational endpoints:** `["0.1410634836855", "0.1410634842744"]`.
- **Implementation:** `run.py` uses **only** Python standard library modules (`fractions`, `json`, `sys`) and performs all proof arithmetic in exact arbitrary-precision fixed-point interval arithmetic at binary scale $2^{192}$ ($\approx 6.28 \times 10^{57}$), with zero floating-point operations, zero `libm` calls, zero BLAS/external dependencies, and bit-for-bit determinism across ARM64 and x86\_64.
- **Runtime & memory:** $\approx 11.3\text{ s}$ wall time, $\approx 21\text{ MiB}$ peak RSS.

---

## 1. Functional Setting and Equivalence to Nekrasov's Limiting Equation

Let $z(w) = x + i y$ be the conformal map from the lower half-plane $\{w = s + i\psi : \psi \le 0\}$ (fluid domain, $2\pi$-periodic in the velocity potential $s$) to one period of a steady, irrotational, $2\pi$-periodic gravity wave on infinitely deep water with crest at $w = 0$ and trough at $s = \pm\pi$, no surface tension, and stagnation point $q(0) = 0$ at the crest. Writing the complex velocity as $dw/dz = q e^{i\theta}$ (so $dz/dw = q^{-1} e^{-i\theta}$, with $x'(s) = q^{-1}\cos\theta(s) > 0$ and $y'(s) = -q^{-1}\sin\theta(s) < 0$ for $s \in (0,\pi)$), Bernoulli's equation with $3g = 1$ (without loss of generality, since $H/\lambda$ is scale- and $g$-invariant) gives
$$q(s)^3 = 3g \int_0^s \sin\theta(t)\,dt = \int_0^s \sin\theta(t)\,dt =: F(s),$$
and therefore $\tau(s) := -\ln q(s) = -\frac{1}{3}\ln F(s)$.

Factoring out the exact $120^\circ$-corner singularity via the holomorphic function $\zeta(w) := 1 - e^{-iw}$ (which satisfies $\operatorname{Re}\zeta(w) = 1 - e^{\psi}\cos s \ge 0$ throughout $\psi \le 0$ and $\zeta(s) = 2\sin\frac{s}{2}\,e^{i(\pi-s)/2}$ for $s \in (0, 2\pi)$), we write
$$\tau(s) = -\frac{1}{3}\ln\left(2\sin\frac{s}{2}\right) - \varphi(s), \qquad \varphi(s) = \frac{1}{3}\ln\frac{F(s)}{2\sin(s/2)}.$$
Since $-\ln(2\sin\frac{s}{2}) = \sum_{n=1}^\infty \frac{\cos(ns)}{n}$ has harmonic conjugate (for the lower half-plane, where $e^{-inw} = \cos(ns) - i\sin(ns)$ decays as $\psi \to -\infty$)
$$\mathcal{H}[\cos(ns)](s) = -\sin(ns), \qquad \sum_{n=1}^\infty \frac{\sin(ns)}{n} = \frac{\pi - s}{2} \quad (0 < s < 2\pi),$$
the angle $\theta(s)$ satisfies
$$\theta(s) = \frac{\pi - s}{6} + (\mathcal{H}\varphi)(s), \qquad F(s) = \int_0^s \sin\theta(t)\,dt.$$

### Banach space $X$

Define the affine Hilbert space
$$X := \left\{\varphi \in H^1_{\mathrm{even}}(-\pi, \pi) : \varphi(0) = -\frac{\ln 2}{3}\right\}, \qquad \|\varphi_1 - \varphi_2\|_X := \|\varphi_1' - \varphi_2'\|_{L^2(0,\pi)},$$
where $H^1_{\mathrm{even}}(-\pi,\pi)$ is the space of even $2\pi$-periodic functions with weak derivative in $L^2(-\pi,\pi)$. By Poincaré's inequality, $|\varphi_1(t) - \varphi_2(t)| = \bigl|\int_0^t (\varphi_1' - \varphi_2')\,d\tau\bigr| \le \sqrt{t}\,\|\varphi_1 - \varphi_2\|_X$, so $X$ is complete under $\|\cdot\|_X$. For any $h = \varphi_1 - \varphi_2 \in H^1_{\mathrm{even}}(-\pi,\pi)$, write $h(t) = a_0 + \sum_{n=1}^\infty a_n\cos(nt)$. Then $u := \mathcal{H}h = -\sum_{n=1}^\infty a_n\sin(nt)$ belongs to $H^1_{\mathrm{odd}}(-\pi,\pi)$, satisfies $u(0) = u(\pi) = 0$, and its derivative $v := u' = -\sum_{n=1}^\infty n a_n\cos(nt)$ satisfies:
1. **Parseval isometry:** $\|v\|_{L^2(0,\pi)} = \|h'\|_{L^2(0,\pi)}$.
2. **Zero mean:** $\int_0^\pi v(\tau)\,d\tau = u(\pi) - u(0) = 0$.
3. **Pointwise bound:** $|u(t)| \le \sqrt{\min(t, \pi - t)}\,\|h'\|_{L^2(0,\pi)}$ for all $t \in [0,\pi]$.

Define the nonlinear fixed-point operator on an open neighborhood of $\tilde\varphi \in X$ where $F(s) > 0$ on $(0,\pi]$ and $\theta(0^+) = \pi/6$:
$$(\mathcal{T}[\varphi])(s) := \frac{1}{3}\ln\left(\frac{F(s)}{2\sin(s/2)}\right), \qquad (\mathcal{T}[\varphi])'(s) = \frac{1}{3}\left(\frac{\sin\theta(s)}{F(s)} - \frac{1}{2}\cot\frac{s}{2}\right).$$

### Lemma 1 (Equivalence to Nekrasov's limiting equation)

Suppose $\varphi^* \in X$ is a fixed point of $\mathcal{T}$ with $\theta^*(t) = \frac{\pi-t}{6} + (\mathcal{H}\varphi^*)(t)$ satisfying $0 < \theta^*(t) < \pi/2$ on $(0,\pi)$. Then:
1. $\theta^* \in C([0,\pi])$, $\theta^*(0) = \pi/6$ ($120^\circ$ corner at the crest), $\theta^*(\pi) = 0$, and its odd $2\pi$-periodic extension satisfies Nekrasov's limiting singular integral equation pointwise for every $s \in (0,\pi)$:
   $$\theta^*(s) = \frac{1}{3}\int_0^\pi K(s,t)\,\frac{\sin\theta^*(t)}{\int_0^t \sin\theta^*(\tau)\,d\tau}\,dt, \qquad K(s,t) = \frac{1}{\pi}\ln\left|\frac{\sin\frac{s+t}{2}}{\sin\frac{s-t}{2}}\right| = \frac{2}{\pi}\sum_{n=1}^\infty \frac{\sin(ns)\sin(nt)}{n}.$$
   *Proof:* Since $\varphi^* \in H^1_{\mathrm{even}}(-\pi,\pi)$, integrating by parts in the Fourier representation of $K(s,t)$ yields $\int_0^\pi K(s,t)(\varphi^*)'(t)\,dt = -\sum_{n=1}^\infty a_n^*\sin(ns) = (\mathcal{H}\varphi^*)(s)$. Moreover, for every $n \ge 1$, $\int_0^\pi \sin(nt)\,\frac{1}{2}\cot\frac{t}{2}\,dt = \frac{\pi}{2}$, so $\frac{1}{3}\int_0^\pi K(s,t)\,\frac{1}{2}\cot\frac{t}{2}\,dt = \frac{1}{3}\sum_{n=1}^\infty \frac{\sin(ns)}{n} = \frac{\pi-s}{6}$. Adding these two absolutely convergent integrals (since $(\varphi^*)' \in L^2$, $K(s,\cdot) \in L^2$, and $K(s,t)\cot\frac{t}{2} \in L^1$ for each $s \in (0,\pi)$) and substituting $(\varphi^*)' = \frac{1}{3}\bigl(\frac{\sin\theta^*}{F^*} - \frac{1}{2}\cot\frac{t}{2}\bigr)$ gives the result. $\square$

2. **Exact steepness formula:** The crest-to-trough height is
   $$H = \int_0^\pi \frac{\sin\theta^*(s)}{F^*(s)^{1/3}}\,ds = \frac{3}{2} F^*(\pi)^{2/3}.$$
   The complex derivative $\frac{dz}{dw}(w) = (1 - e^{-iw})^{-1/3} e^{-f^*(w)}$, where $f^*(w)$ is holomorphic in $\psi < 0$ with boundary value $\varphi^*(s) - i(\mathcal{H}\varphi^*)(s)$ on $\psi = 0$ and limit $a_0^* := \frac{1}{\pi}\int_0^\pi \varphi^*(s)\,ds$ as $\psi \to -\infty$, belongs to the Hardy space $H^2$ of the unit disk $\xi = e^{-iw}$ (since $|1 - e^{-is}|^{-2/3} \in L^1(-\pi,\pi)$ and $\varphi^* \in C([0,\pi])$ is bounded). By the mean value property,
   $$\frac{\lambda}{2} = \int_0^\pi x'(s)\,ds = \frac{1}{2}\int_{-\pi}^{\pi}\operatorname{Re}\frac{dz}{dw}(s)\,ds = \pi e^{-a_0^*}.$$
   Since $\theta^*(s) \in (0,\pi/2)$ on $(0,\pi)$, $x'(s) > 0$ strictly everywhere on $(0,\pi)$ (the free surface is a single-valued graph), and $dw/dz \to e^{a_0^*} > 0$ uniformly as $\psi \to -\infty$. Dividing yields
   $$s_{\rm ext} = \frac{H}{\lambda} = \frac{3}{4\pi} F^*(\pi)^{2/3} \exp(a_0^*), \qquad a_0^* = \frac{1}{\pi}\int_0^\pi \varphi^*(t)\,dt.$$

### Uniqueness (Kobayashi 2010)

By the global uniqueness theorem of K. Kobayashi (*"On the global uniqueness of Stokes' wave of extreme form"*, IMA J. Appl. Math. **75**(5), 2010, pp. 647–675), together with the classical corner/regularity theory of Amick–Fraenkel–Toland (*Acta Math.* **148**, 1982) and Plotnikov (1982), the odd continuous solution $\theta \in C((0,\pi])$ of Nekrasov's limiting equation with $0 < \theta(s) < \pi/2$ on $(0,\pi)$, $\theta(0^+) = \pi/6$, and $\theta(\pi) = 0$ is globally unique (and coincides with the unique extreme Stokes wave). Our verified solution $\theta^*$ satisfies all of these conditions, and in addition satisfies $0 < \theta^*(s) < \pi/6$ rigorously on $[10^{-9}, \pi)$ (and $\tilde\theta(s) < \pi/6$ on $(0, 10^{-9}]$ with negative leading Grant coefficient $b_1 < -0.21$). Hence $s_{\rm ext} = H/\lambda$ of the extreme Stokes wave equals the value computed from $\varphi^*$.

---

## 2. Explicit Corner-Singularity Approximation $\tilde\varphi$

Let $\nu_1 \in (0.802, 0.803)$ and $\nu_2 \in (2.906, 2.907)$ be the unique roots in $(0,1)$ and $(2,3)$ of Grant's (1973) transcendental equation
$$\tan\left(\frac{\pi\nu}{2}\right) = \sqrt{3}(1 + \nu),$$
enclosed rigorously in `run.py` by interval bisection of $\sin(\pi\nu/2) - \sqrt{3}(1+\nu)\cos(\pi\nu/2) = 0$.

For any real $\alpha > 0$, the function $(1 - e^{-iw})^\alpha$ is holomorphic on $\psi < 0$, continuous on $\psi \le 0$, $2\pi$-periodic in $s$, and tends to $1$ as $\psi \to -\infty$. On the boundary $\psi = 0$ ($t \in (0, 2\pi)$),
$$\zeta(t)^\alpha = \left(2\sin\frac{t}{2}\right)^\alpha \left[\cos\frac{\alpha(\pi-t)}{2} + i\sin\frac{\alpha(\pi-t)}{2}\right].$$
Therefore:
1. Its real part $c_\alpha(t) := \operatorname{Re}(\zeta(t)^\alpha)$ is even, $2\pi$-periodic, belongs to $H^1_{\mathrm{even}}(-\pi,\pi)$ for every $\alpha > 1/2$, has exact closed-form Hilbert transform $\mathcal{H}[c_\alpha](t) = \operatorname{Im}(\zeta(t)^\alpha)$, and has exact mean $\frac{1}{\pi}\int_0^\pi c_\alpha(t)\,dt = 1$ by the mean value property on the unit disk.
2. Its derivative satisfies the exact identity $\frac{d}{dt}\zeta(t)^\alpha = \frac{\alpha}{2}\bigl(\cot\frac{t}{2} - i\bigr)\zeta(t)^\alpha$.

The approximate solution $\tilde\varphi$ in `run.py` has $n_s = 9$ singular exponents
$$\alpha_m \in \{\nu_1,\, 2\nu_1,\, 3\nu_1,\, 4\nu_1,\, 5\nu_1,\, 1+\nu_1,\, 1+2\nu_1,\, 2+\nu_1,\, \nu_2\}$$
and $K = 20$ cosine modes (29 untrusted coefficients found offline via double-double precision least-squares Picard iteration):
$$\tilde\varphi(t) = c_0 + \sum_{m=1}^{9} d_m \operatorname{Re}(\zeta(t)^{\alpha_m}) + \sum_{k=1}^{20} a_k \cos(kt),$$
with two exact constraints enforced inside `run.py`:
- $a_1 := -\frac{1}{6} - \sum_{k=2}^{20} k a_k$, which cancels the $O(1)$ term in $(\mathcal{T}[\tilde\varphi])'(t) - \tilde\varphi'(t)$ as $t \to 0^+$.
- $c_0 := -\frac{\ln 2}{3} - \sum_{k=1}^{20} a_k$, which enforces $\tilde\varphi(0) = -\frac{\ln 2}{3}$ exactly (so $\tilde\varphi \in X$).

Consequently, the exact mean of $\tilde\varphi$ is
$$\tilde{a}_0 = \frac{1}{\pi}\int_0^\pi \tilde\varphi(t)\,dt = c_0 + \sum_{m=1}^{9} d_m.$$

---

## 3. Banach Contraction Theorem and Certified Constants

We prove $\mathcal{T}$ is a strict contraction on the closed ball $\overline{B_r(\tilde\varphi)} \subset X$ with $r = 10^{-6}$ by verifying:
1. $\|(\mathcal{T}[\tilde\varphi])' - \tilde\varphi'\|_{L^2(0,\pi)} \le \delta$,
2. $\sup_{\varphi \in \overline{B_r(\tilde\varphi)}} \|D\mathcal{T}[\varphi]\|_{X \to X} \le q < 1$,
3. $r_* := \frac{\delta}{1 - q} \le r$ (equivalently $\delta + qr \le r$).

### 3.1 Residual Bound $\delta$

Let $r_{\mathrm{res}}(t) := (\mathcal{T}[\tilde\varphi])'(t) - \tilde\varphi'(t)$. We split $(0,\pi] = (0, t_{\min}] \cup [t_{\min}, \pi]$ with $t_{\min} = 10^{-9}$.

- **Analytic crest tail $(0, t_{\min}]$:** Using $2\sin(t/2) \in [t(1-t^2/24), t]$, $|\sin x - x| \le |x|^3/6$, $|\frac{1}{2}\cot\frac{t}{2} - \frac{1}{t}| \le \frac{t}{6}$ for $t \in (0, 1]$, and exact cancellation of the $t^{-1}$ term, the $t^{\nu_1 - 1}$ term (via $\tan(\pi\nu_1/2) = \sqrt{3}(1+\nu_1)$), and the $t^0$ term (via $\frac{1}{6} + \sum_{k=1}^{20} k a_k = 0$), `crest_tail_bound` computes explicit rigorous constants $C_\theta, C_F, C_{d\varphi}, C_r$ such that on $(0, t_{\min}]$,
  $$|r_{\mathrm{res}}(t)| \le C_r t^{2\nu_1 - 1} + \text{(enclosed Grant/linear-constraint rounding residuals)},$$
  and rigorously encloses $\tilde F(t_{\min})$ and $\tilde G(t_{\min}) := \int_0^{t_{\min}} \cos\tilde\theta(t)\,dt$ (with explicit assertion $|\tilde\theta(t) - \pi/6| \le 10^{-3}$ on $(0, t_{\min}]$). Integrating gives
  $$\|r_{\mathrm{res}}\|_{L^2(0, t_{\min})} \le \mathbf{5.628 \times 10^{-12}}.$$

- **Interval Taylor enclosure on $[t_{\min}, \pi]$:** Partition $[t_{\min}, \pi]$ into a geometric mesh (ratio $1.015$ on $[10^{-9}, 10^{-5}]$, ratio $1.025$ on $[10^{-5}, 0.3]$) and $160$ uniform panels on $[0.3, \pi]$. On each panel $[a,b]$ with midpoint $m$ and half-width $h = (b-a)/2$, `run.py` computes scaled degree-$P$ ($P=6$) Taylor jets at $m$ (point interval) and over $[a,b]$ (rigorous Lagrange remainder coefficients via the exact recurrence $k z_0 w_k = \sum_{j=1}^k ((\alpha+1)j - k) z_j w_{k-j}$ for $\zeta^\alpha$, plus standard Taylor recurrences for $\sin, \cos$, and division). Horner evaluation prevents any underflow of $h^j$ at tiny $t$. Integrating $\sin\tilde\theta$ and $\cos\tilde\theta$ propagates tight enclosures of $\tilde F$ and $\tilde G$, and Minkowski's inequality bounds $\|r_{\mathrm{res}}\|_{L^2([a,b])} \le \sqrt{2h}\sum_{j=0}^{P} \frac{|r_j| h^j}{\sqrt{2j+1}}$ with outward rounding. Summing yields
  $$\|r_{\mathrm{res}}\|_{L^2(t_{\min}, \pi)} \le \mathbf{1.216 \times 10^{-10}}, \qquad \delta \le \mathbf{1.217 \times 10^{-10}}.$$

### 3.2 Global Contraction Constant $q < 1$ via Schur's Test + Centered Hilbert–Schmidt Bound

For any $\varphi \in \overline{B_r(\tilde\varphi)}$ and $h \in H^1_{\mathrm{even}}(-\pi,\pi)$, write $u = \mathcal{H}h$, $v = u' \in L^2(0,\pi)$ (so $\|v\|_{L^2} = \|h'\|_{L^2}$ and $\int_0^\pi v(\tau)\,d\tau = 0$). Differentiating $\mathcal{T}[\varphi + \sigma h]'(s)$ at $\sigma = 0$ (justified pointwise on $(0,\pi]$ by dominated convergence, since $|u| \le \sqrt{\pi}\|h'\|_{L^2}$ and $F(s) > 0$) and applying Fubini's theorem after substituting $u(t) = \int_0^t v(\tau)\,d\tau$ gives
$$(D\mathcal{T}[\varphi] h)'(s) = \int_0^s \mathcal{M}_\varphi(s, \tau)\,v(\tau)\,d\tau, \qquad \mathcal{M}_\varphi(s,\tau) := \frac{1}{3F(s)}\left(\cos\theta(s) - \frac{\sin\theta(s)\,(G(s)-G(\tau))}{F(s)}\right),$$
where $G(s) = \int_0^s \cos\theta(t)\,dt$.

Split $\mathcal{M}_\varphi(s,\tau)\mathbf{1}_{\tau \le s} = M_0(s,\tau) + R_\varphi(s,\tau)$, where
$$M_0(s,\tau) := \frac{\tau}{\sqrt{3}\,s^2}\,\mathbf{1}_{\tau \le s}.$$

- **Exact Schur bound on $M_0$:** With positive weight $p(s) = s^{-1/2}$,
  $$\int_0^s M_0(s,\tau)\,p(\tau)\,d\tau = \frac{1}{\sqrt{3}\,s^2}\int_0^s \tau^{1/2}\,d\tau = \frac{2}{3\sqrt{3}}\,p(s),$$
  $$\int_\tau^\pi M_0(s,\tau)\,p(s)\,ds \le \frac{\tau}{\sqrt{3}}\int_\tau^\infty s^{-5/2}\,ds = \frac{2}{3\sqrt{3}}\,p(\tau).$$
  By Schur's test, $\|M_0\|_{L^2(0,\pi)\to L^2(0,\pi)} \le \frac{2}{3\sqrt{3}} \approx \mathbf{0.38490018}$.

- **Centered Hilbert–Schmidt bound on $R_\varphi$:** Since $\int_0^\pi v(\tau)\,d\tau = 0$, for any measurable row shift $c(s)$,
  $$\int_0^\pi R_\varphi(s,\tau)\,v(\tau)\,d\tau = \int_0^\pi \bigl(R_\varphi(s,\tau) - c(s)\bigr)\,v(\tau)\,d\tau,$$
  so by Cauchy–Schwarz, $\|R_\varphi\|_{L^2_0 \to L^2} \le \|R_\varphi(s,\tau) - c(s)\|_{L^2((0,\pi)^2)}$.
  - On the corner $0 \le \tau \le s \le \delta_R$ ($\delta_R \approx 0.02$, exact panel edge), from $|\theta(t) - \pi/6| \le \eta\sqrt{t}$ (verified uniformly on $\overline{B_r(\tilde\varphi)}$, giving $\eta \le 0.0662$), an explicit elementary algebraic bound gives $|R_\varphi(s,\tau)| \le K_R \eta s^{-1/2}$, whose $L^2$ norm over $0 \le \tau \le s \le \delta_R$ is at most $K_R \eta \sqrt{\delta_R} \le \mathbf{0.05224}$.
  - On the bulk $s \in [\delta_R, \pi]$, we partition into bins derived directly from `panel_data` (stride $1$ on $[\delta_R, 0.3]$, stride $2$ on $[0.3, \pi]$), widen $(\theta, F, G)$ uniformly by $r\sqrt{b}$ and $\frac{2}{3}r b^{3/2}$ to cover all $\varphi \in \overline{B_r(\tilde\varphi)}$, subtract a rigorous midpoint row shift $c_i$ on each row, and sum rigorous interval upper bounds over all boxes (including $(\pi - s_a) c_i^2$ for $\tau \in [s_a, \pi]$). This gives $\|R_\varphi - c\|_{L^2([\delta_R,\pi]\times[0,\pi])} \le \mathbf{0.40098}$.

Combining both regions yields
$$\|R_\varphi - c\|_{L^2((0,\pi)^2)} \le \sqrt{0.05224^2 + 0.40098^2} \le \mathbf{0.40437},$$
and hence, for **all** $\varphi \in \overline{B_r(\tilde\varphi)}$ (by Minkowski's integral inequality along line segments in $\overline{B_r(\tilde\varphi)}$),
$$q \le \frac{2}{3\sqrt{3}} + 0.40437 \le \mathbf{0.78927} < 1.$$

### 3.3 Fixed-Point Enclosure and Strict Positivity of $\theta^*$

Since $r = 10^{-6}$ and $r_* := \frac{\delta}{1 - q} \le \mathbf{5.7744 \times 10^{-10}} \ll r$, the Banach Fixed-Point Theorem guarantees a unique $\varphi^* \in \overline{B_r(\tilde\varphi)} \subset X$ satisfying $\mathcal{T}[\varphi^*] = \varphi^*$ and $\|\varphi^* - \tilde\varphi\|_X \le r_*$.

Positivity $0 < \theta^*(s) < \pi/2$ on all of $(0,\pi)$ is verified rigorously in three parts:
1. On $(0, t_{\min}]$: $|\theta^*(t) - \pi/6| \le 10^{-3} + r_*\sqrt{t_{\min}} \ll \pi/6$.
2. On $[t_{\min}, a_{\mathrm{last}}]$: direct panel checks verify $\tilde\theta_{\mathrm{lo}} - r_*\sqrt{\min(b, \pi - a)} > 0$ and $\tilde\theta_{\mathrm{hi}} + r_*\sqrt{\min(b, \pi - a)} < \pi/6$.
3. On $[a_{\mathrm{last}}, \pi)$: $\tilde\theta'(\xi) \le -m_{\mathrm{lo}} < 0$ is verified strictly on $[a_{\mathrm{last}}, \pi]$ with $\tilde\theta(\pi) = 0$. For $u = \pi - t \ge \varepsilon_t := (2r_*/m_{\mathrm{lo}})^2$, $\theta^*(t) \ge m_{\mathrm{lo}} u - r_*\sqrt{u} > 0$. For $u = \pi - s \in (0, \varepsilon_t)$, Nekrasov's limiting equation splits into a strictly positive integral over $[0, \pi - \varepsilon_t]$ (bounded below on $[\pi/4, \pi/2]$ via $K(\pi - u, t) \ge \frac{u}{\pi}\tan\frac{t}{2} \ge \frac{u}{3\pi}$, giving $\ge 1.819 \times 10^{-2}\,u$) and a negative tail over $[\pi - \varepsilon_t, \pi]$ (bounded above via concavity $\sin(a)/\sin(b) < a/b$ on $(0, \pi/2]$ and $\int_0^{\varepsilon_t} v^{1/2}\ln\frac{u+v}{|u-v|}\,dv \le 13 u\sqrt{\varepsilon_t}$, giving $\le 4.70 \times 10^{-17}\,u$). Thus $\theta^*(s) > 0$ strictly everywhere on $(0,\pi)$.

### 3.4 Steepness Enclosure

From $\|\varphi^* - \tilde\varphi\|_X \le r_*$:
$$|F^*(\pi) - \tilde F(\pi)| \le \int_0^\pi r_*\sqrt{\min(t, \pi - t)}\,dt = r_* \cdot \frac{4}{3}\left(\frac{\pi}{2}\right)^{3/2} \le \mathbf{1.5158 \times 10^{-9}},$$
$$|a_0^* - \tilde{a}_0| \le \frac{1}{\pi}\int_0^\pi r_*\sqrt{t}\,dt = r_* \cdot \frac{2}{3}\sqrt{\pi} \le \mathbf{6.8233 \times 10^{-10}}.$$
Evaluating $s_{\rm ext} = \frac{3}{4\pi} F^*(\pi)^{2/3}\exp(a_0^*)$ in exact $2^{192}$ fixed-point interval arithmetic and rounding outward to $13$ decimal digits gives
$$s_{\rm ext} \in \bigl[\,0.1410634836855,\; 0.1410634842744\,\bigr].$$

---

## 4. Verification Summary

- **Exact fixed-point arithmetic audit:** Every elementary operation (`+`, `-`, `*`, `/`, `sqr`, `isqrt`/`csqrt`, `icbrt`/`ccbrt`, `atan(1/n)`, `ln 2`, `exp`, `ln`, `pow`, `sincos`) rounds strictly outward in Python exact integers at scale $2^{192}$.
- **Independent cross-check (`work/verify_independent.py`):** Zero-code-reuse 60-digit `decimal` verifier checking: (1) $\nu_1, \nu_2$, (2) the exact mean identity $\frac{1}{\pi}\int_0^\pi \operatorname{Re}(\zeta(t)^\alpha)\,dt = 1$, (3) direct physical wavelength integral $\lambda/2 = \int_0^\pi \cos\theta(t)\,F(t)^{-1/3}\,dt$ (via $t = v^3$), (4) pointwise residual on $[10^{-9}, 3.0]$, and (5) 6 negative controls (forged interval rejection, Hilbert sign flip, perturbed $d_1$, wrong $\nu_1$, wrong $H/\lambda$ scaling factor, and tampered $a_1$).

## References

1. A. I. Nekrasov, *On waves of permanent type* (1921); survey: N. Kuznetsov, arXiv:2009.01754 (2020).
2. C. J. Amick, L. E. Fraenkel, and J. F. Toland, *On the Stokes conjecture for the wave of extreme form*, Acta Math. **148** (1982), 193–214.
3. P. I. Plotnikov, *Proof of the Stokes conjecture in the theory of surface waves*, Stud. Appl. Math. **108** (2002), 217–244 (Russian original 1982).
4. M. A. Grant, *The singularity at the crest of a finite amplitude progressive Stokes wave*, J. Fluid Mech. **59** (1973), 257–262.
5. L. E. Fraenkel, *A constructive existence proof for the extreme Stokes wave*, Arch. Ration. Mech. Anal. **183** (2007), 187–214.
6. K. Kobayashi, *On the global uniqueness of Stokes' wave of extreme form*, IMA J. Appl. Math. **75**(5) (2010), 647–675.
7. B. Deconinck, S. A. Dyachenko, P. M. Lushnikov, and A. Semenova, *Linear stability of Stokes waves*, arXiv:2211.05473 (2022).
