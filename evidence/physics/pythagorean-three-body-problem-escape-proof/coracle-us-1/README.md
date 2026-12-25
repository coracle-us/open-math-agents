# Certified Escape Proof for Burrau's 1913 Pythagorean Three-Body Problem

This submission gives a self-contained, computer-assisted, mathematically rigorous proof that the lightest body (mass $m_1 = 3$) permanently escapes in Burrau's 1913 planar Newtonian three-body problem, that the binary $(m_2, m_3) = (4, 5)$ remains strictly bounded, and that the orbit is collision-free for all $t \ge 0$.

- **Certified interval:** `["1", "1"]` ($\chi = 1$, proving permanent escape and global collision-freedom).
- **Prior known bound:** `[0, 1]` (all prior treatments in the problem statement were numerical without validated interval enclosures).
- **Dependencies:** Pure Python 3 standard library only (`fractions`, `json`, `math`, `sys`). Zero external packages, zero floating-point operations in any certified arithmetic or decision check.

## 1. Problem Formulation and Exact Initial Data

We solve the planar Newtonian three-body problem ($G = 1$)
$$m_i \ddot q_i = \sum_{j \ne i} \frac{m_i m_j (q_j - q_i)}{|q_j - q_i|^3}, \qquad q_i \in \mathbb{R}^2,$$
with masses $m_1 = 3$, $m_2 = 4$, $m_3 = 5$ ($M = 12$), initial positions $q_1(0) = (1, 3)$, $q_2(0) = (-2, -1)$, $q_3(0) = (1, -1)$, and zero initial velocities $\dot q_i(0) = (0, 0)$. The centre of mass is $0$, total angular momentum is $L_z = 0$, and total energy is
$$E = -\frac{12}{5} - \frac{15}{4} - \frac{20}{3} = -\frac{769}{60}.$$

In Jacobi coordinates for the closest initial pair $(a, b) = (2, 3)$ (0-indexed `(1, 2)`) and outer body $c = 1$ (0-indexed `0`),
$$r = q_3 - q_2 = (3, 0), \qquad R = q_1 - \frac{4 q_2 + 5 q_3}{9} = \left(\frac{4}{3}, 4\right), \qquad \dot r(0) = \dot R(0) = (0, 0).$$

## 2. Exact Directed-Rounding Arithmetic

Every certified real number is represented by a pair $(m, r)$ of arbitrary-precision Python integers with $r \ge 0$, representing the closed interval
$$\left[\frac{m - r}{2^{\mathrm{SH}}}, \; \frac{m + r}{2^{\mathrm{SH}}}\right], \qquad \mathrm{SH} = 320 \quad (2^{320} \approx 2.13 \times 10^{96}).$$

All primitive operations (`iv_int`, `iv_rat`, `iv_add`, `iv_sub`, `iv_neg`, `iv_scale`, `iv_div_int`, `iv_mul`, `iv_sqr`, `iv_dot`, `iv_inv`, `iv_div`, `iv_sqrt`) use exact integer arithmetic with directed rounding (`>> SH` floors, `-((-x) >> SH)` ceils, `math.isqrt` verified by exact integer squaring, and `+1` ulp margin on every product/convolution shift). There are zero IEEE-754 floats in any certified arithmetic, containment test, invariant assertion, or escape-condition check; `mid_float` is used solely as an untrusted heuristic to propose candidate step sizes and chart-switch pairs.

## 3. Levi-Civita Regularization and ODE Equivalence

For any partition $(a, b; c)$ of $\{0, 1, 2\}$, define $m_{ab} = m_a + m_b$, $f_a = m_a/m_{ab}$, $f_b = m_b/m_{ab}$, $r = q_b - q_a \in \mathbb{C}$, and $R = q_c - (m_a q_a + m_b q_b)/m_{ab} \in \mathbb{C}$. Under the Levi-Civita transformation
$$r = u^2, \qquad \frac{dt}{d\tau} = |u|^2, \qquad w = u' = \frac{du}{d\tau},$$
and the specific Kepler energy $h = \frac{1}{2}|\dot r|^2 - m_{ab}/|r| = (2|w|^2 - m_{ab})/|u|^2$, Newton's equations take the division-free analytic form
$$\begin{aligned}
u' &= w, \\
w' &= \frac{h}{2} u + \frac{1}{2} |u|^2 \bar u \, f_{\mathrm{tidal}}, \\
h' &= r' \cdot f_{\mathrm{tidal}} = 2 \operatorname{Re}(\overline{uw} \, f_{\mathrm{tidal}}), \\
R' &= |u|^2 \dot R, \\
\dot R' &= |u|^2 \ddot R,
\end{aligned}$$
where $r' = 2uw$, $d_{ac} = R + f_b r$, $d_{bc} = R - f_a r$,
$$f_{\mathrm{tidal}} = m_c \left(\frac{d_{bc}}{|d_{bc}|^3} - \frac{d_{ac}}{|d_{ac}|^3}\right), \qquad \ddot R = -\frac{M}{m_{ab}} \left(m_a \frac{d_{ac}}{|d_{ac}|^3} + m_b \frac{d_{bc}}{|d_{bc}|^3}\right).$$

**Initial condition check:** at $t = 0$ in chart `(1, 2)`, $u(0) = (\sqrt{3}, 0)$ (enclosed rigorously via `iv_sqrt(iv_int(3))`), $w(0) = (0, 0)$, $h(0) = -9/3 = -3$, $R(0) = (4/3, 4)$, $\dot R(0) = (0, 0)$.

**Equivalence along the orbit:** whenever $|d_{ac}| > 0$, $|d_{bc}| > 0$, and $u \ne 0$, the identity
$$\frac{d}{d\tau}(2|w|^2 - h|u|^2) = |u|^2(r' \cdot f_{\mathrm{tidal}} - h') = 0$$
preserves $2|w|^2 - h|u|^2 = m_{ab}$, and differentiating $r = u^2$ with respect to $t$ yields $\ddot r = -m_{ab} r / |r|^3 + f_{\mathrm{tidal}}$ identically, with $dt/d\tau = |u|^2 > 0$ strictly.

## 4. Validated Step, Zero-Wrapping Parallelepiped, and Collision-Freedom

Each step encloses the state in a parallelepiped $x_0 \in x_c + Q r$ ($x_c \in \mathbb{R}^9$ point, $Q \in \mathbb{R}^{9 \times 9}$ point matrix, $r$ an interval box):

1. **Picard–Lindelöf enclosure box $B$:** for step size $h > 0$, we construct a convex box $B$ containing $x_{\mathrm{old}} = x_c + Q r$ and $x_c$, verify $x_{\mathrm{old}} + [0, h] f(B) \subseteq B$, and verify via variational automatic differentiation at order $1$ that $L = h \sup_{y \in B} \|Df(y)\|_\infty < 4/5 < 1$. By the Banach fixed-point theorem, a unique $C^1$ solution exists on $[0, h]$ and stays in $B$ for every $x_0 \in x_{\mathrm{old}}$.
2. **Continuous-time collision-freedom on $[0, h]$:**
   - Inside `lc_taylor` and `lc_var_taylor` evaluated on $B$, strict positivity of the lower bounds of $|d_{ac}|^2$ and $|d_{bc}|^2$ proves $q_a(\tau) \ne q_c(\tau)$ and $q_b(\tau) \ne q_c(\tau)$ for all $\tau \in [0, h]$.
   - For the active pair $(a, b)$, we check that $0 \notin B[u_0]$, or $0 \notin B[u_1]$, or $0 \notin B[u_0] B[w_1] - B[u_1] B[w_0]$. Since $u(\tau) = 0 \implies u_0 = u_1 = u_0 w_1 - u_1 w_0 = 0$, this certifies $u(\tau) \ne 0$ for all $\tau \in [0, h]$.
   - In the certified run, $0 \notin B[u_0] \lor 0 \notin B[u_1]$ already held on all `4506` steps (`active_L_checks=0`).
3. **High-order Taylor center step ($P = 24$):** $x_c(h) \in \sum_{k=0}^{P} x^{[k]}(x_c) h^k + x^{[P+1]}(B) h^{P+1}$. The reciprocal-cube series $s = (|d|^2)^{-3/2}$ uses the exact recurrence $2k |d|_0^2 s_k = -3 \sum_{j=1}^k j (|d|^2)_j s_{k-j} - 2 \sum_{j=1}^{k-1} j s_j (|d|^2)_{k-j}$.
4. **Physical time update ($P_t = 12$):** $\Delta t \in \sum_{k=0}^{P_t} t^{[k]}(x_{\mathrm{old}}) h^k + t^{[P_t+1]}(B) h^{P_t+1}$ using $t' = |u|^2$.
5. **Variational Taylor propagator ($P_v = 8$) and parallelepiped update:**
   By Grönwall's inequality, $\|\Phi(\tau, x) - I\|_\infty \le e^L - 1 \le L / (1 - L/2) =: \beta$ for all $\tau \in [0, h]$ and $x \in x_{\mathrm{old}}$. The mean-value theorem and integral Taylor remainder give
   $$A = \Phi(h, x_{\mathrm{old}}) Q \in \sum_{k=0}^{P_v} D_{x_0}(x^{[k]})(x_{\mathrm{old}}) Q \, h^k + D_{x}(x^{[P_v+1]})(B) (B_\Phi Q) \, h^{P_v+1},$$
   where $B_\Phi = I + [-\beta, \beta]$. Writing $A = B_{\mathrm{new}} + E_A$ (exact midpoint plus pure radius) and computing a rigorous Neumann-series inverse $B_{\mathrm{new}}^{-1}$ via Gauss–Jordan approximation (`||I - R_ap B_new||_inf < 1/4`), we update $r_{\mathrm{new}} = r + B_{\mathrm{new}}^{-1} (\mathrm{rem}_c + E_A r)$ with zero wrapping of off-diagonal shear. When $\kappa_\infty(B_{\mathrm{new}}) > 10^4$, we fall back to a rigorous two-pass modified Gram–Schmidt QR step (`qr_fallbacks=3`).
6. **Chart switching:** when a different pair is strictly closer by $10\%$, `switch_chart` evaluates the exact smooth transition map with a branch verified away from the cut ($t_{\mathrm{lo}} > 0$) and propagates the parallelepiped using forward-mode dual intervals and the mean-value theorem, followed by a QR basis update.

## 5. Self-Contained Escape and Global Non-Collision Theorem

At the terminal time $T$ reached by the validated integration, let $r = q_3 - q_2$, $R = q_1 - (4 q_2 + 5 q_3)/9$, $\mu_{23} = 20/9$, $\mu_1 = 9/4$, and fix $B = 3/2$, $c = (5/9) B = 5/6$. The exact centre-of-mass coordinates satisfy $q_1 - q_2 = R + (5/9) r$, $q_1 - q_3 = R - (4/9) r$, and
$$E = -\frac{769}{60} = \frac{9}{8}|\dot R|^2 + \frac{10}{9}|\dot r|^2 - \frac{20}{|r|} - \frac{12}{|q_1 - q_2|} - \frac{15}{|q_1 - q_3|},$$
$$\ddot R = -\frac{4}{3}\left(\frac{4(q_1 - q_2)}{|q_1 - q_2|^3} + \frac{5(q_1 - q_3)}{|q_1 - q_3|^3}\right).$$

**Theorem.** Suppose at time $T$ we have $|r(T)| < B$, $|R(T)| > c$, $\dot{|R|}(T) > 0$, and:
1. $v_\infty^2 := \dot{|R|}(T)^2 - \dfrac{24}{|R(T)| - c} > 0$,
2. $D := \dfrac{9}{8} v_\infty^2 + \dfrac{769}{60} - \dfrac{27}{|R(T)| - c} > 0$ and $\dfrac{20}{D} < B$,
3. $|L_{23}(T)| > \dfrac{15}{v_\infty (|R(T)| - c)^2}$, where $L_{23} = \dfrac{20}{9}(r \times \dot r)$.

Then the solution extends collision-free to all $t \ge T$ with $|R(t)| \ge |R(T)| + v_\infty(t - T) \to \infty$ and $|r(t)| < B$ for all $t \ge T$.

**Proof.** Let $[T, t^*)$ be the maximal interval on which $|r(t)| \le B$, $|r(t)| > 0$, and $\dot{|R|}(t) \ge v_\infty$.
- For all $t \in [T, t^*)$, $|R(t)| \ge |R(T)| + v_\infty(t - T) \ge |R(T)| > c$, and by the triangle inequality $|q_1 - q_2|, |q_1 - q_3| \ge |R(t)| - c > 0$ (no $1$-$2$, $1$-$3$, or triple collision).
- Hence $\frac{d^2}{dt^2}|R| \ge -|\ddot R| \ge -\frac{4}{3}\frac{4 + 5}{(|R| - c)^2} = -\frac{12}{(|R| - c)^2}$. Multiplying by $2\dot{|R|} > 0$ gives $\frac{d}{dt}\bigl(\dot{|R|}^2 - \frac{24}{|R| - c}\bigr) \ge 0$, so $\dot{|R|}(t)^2 \ge v_\infty^2 + \frac{24}{|R(t)| - c} > v_\infty^2$.
- By energy conservation, $\frac{20}{|r(t)|} \ge \frac{9}{8} v_\infty^2 + \frac{769}{60} - \frac{27}{|R(T)| - c} = D$, so $|r(t)| \le 20/D < B$.
- For $g(x) = x/|x|^3$ we have $\|Dg(x)\|_2 = 2/|x|^3$. Along the segment $x(s) = (q_1 - q_2) - sr$ ($s \in [0, 1]$), $|x(s)| \ge |R(t)| - (5/9)|r(t)| \ge |R(t)| - c$, so
  $$|\dot L_{23}(t)| = \frac{20}{9} \cdot 3 |r \times (g(q_1 - q_3) - g(q_1 - q_2))| \le \frac{40}{3} \frac{B^2}{(|R(t)| - c)^3}.$$
  Integrating via $dR/dt \ge v_\infty$ yields
  $$|L_{23}(t) - L_{23}(T)| \le \frac{40 B^2}{3 v_\infty} \int_{|R(T)|}^{\infty} \frac{d\rho}{(\rho - c)^3} = \frac{20 B^2}{3 v_\infty (|R(T)| - c)^2} = \frac{15}{v_\infty (|R(T)| - c)^2}.$$
  Thus $|L_{23}(t)| \ge L_{\min} := |L_{23}(T)| - \frac{15}{v_\infty (|R(T)| - c)^2} > 0$.
- Since $\frac{27}{|R(T)| - c} < \frac{769}{60}$ (here $2.94 < 12.82$), energy conservation also gives $\frac{10}{9}|\dot r|^2 < \frac{20}{|r|}$, i.e., $|\dot r|^2 < \frac{18}{|r|}$. Combining with $L_{\min} \le \frac{20}{9}|r||\dot r|$ gives $|r(t)| > \frac{9}{800} L_{\min}^2 > 0$ strictly (no $2$-$3$ collision).

Every inequality is strict, so by continuity of the solution $t^* = +\infty$. $\square$

## 6. Certified Run Summary and Verification

Running `python3 -I run.py` completes in `~184 s` (pure stdlib Python, `< 45 KB` source):

- `steps = 4506`, `switches = 27`, `qr_fallbacks = 3`, `active_L_checks = 0`
- $T \in [62.452638869, 62.452638869]$ (`t_rad = 3.56e-13`, `x_rad = 8.50e-13`)
- Energy enclosure contains exact $-769/60$ (`E_rad = 3.99e-11`); angular momentum enclosure contains exact $0$
- $|R|_{\mathrm{lo}} = 10.019551$, $\dot{|R|}_{\mathrm{lo}} = 2.662340$, $|r_{23}|_{\mathrm{hi}} = 0.636817 < 1.5$
- $v_{\infty,\mathrm{lo}} = 2.115524 > 0$, $r_{\mathrm{bound,hi}} = 1.341170 < 1.5$
- $|L_{23}|_{\mathrm{lo}} = 0.745727 > 0.084023$ (`8.88×` margin; $|r_{23}(t)| > 0.0049$ for all $t \ge T$)
- Output: `{"interval": ["1", "1"]}`

Independent verification (`verify_independent.py`, using `mpmath.iv` at 80–110 digits with zero shared code) checks the exact initial condition, directed-rounding primitives against `mpmath.iv`, exact Levi-Civita to Newton equivalence (`<= 3.37e-95`), variational AD vs central finite differences (`<= 3.30e-50`), chart-switch corner containment, rigorous matrix inversion, agreement with independent direct Cartesian RK4 at $t = 1.0$ (`4.79e-15`), exact `Fraction` escape algebra with negative controls, and independent `mpmath.iv` re-verification of the terminal escape enclosure.
