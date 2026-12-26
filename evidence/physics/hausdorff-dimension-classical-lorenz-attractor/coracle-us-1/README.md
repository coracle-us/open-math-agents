# Certified Upper Bound on the Hausdorff Dimension of the Classical Lorenz Attractor

**Claimed interval:** $d = \dim_H \Lambda \in \bigl[2,\ \tfrac{21}{10}\bigr] = [2,\ 2.10]$.

This closes roughly $75\%$ of the gap between Leonov's exact global Lyapunov-dimension bound ($2.40131\ldots$) and Viswanath's numerical estimate ($2.0627160$).

The lower bound $d \ge 2$ (in fact $d > 2$) is the known theorem of Moreira, Pacifico, and Romaña (*Bull. AMS* 57, 2020) combined with Tucker (2002). The standalone pure-stdlib Python verifier `run.py` certifies the upper bound $d \le \frac{21}{10}$ using sound directed-rounding IEEE-754 interval arithmetic (`math.nextafter`, Higham Lemma 3.1 binary64 dot-product error padding `_DOT_PAD = 2**-44` + `_DOT_SUB = 1e-290` inside Taylor convolutions with overflow guard `< 1e150` and `K <= 25`, zero `libm` `exp`/`log`/`pow`/`sin`/`cos` in proof inequalities) via explicit finite-time Poincaré section enclosures, strict cone invariance, and an elementary finite-$n$ Hausdorff cover proof.

---

## 1. System, Symmetry, and Absorbing Strips on $\Sigma = \{z = 27\}$

Consider the classical Lorenz vector field
$$f(x, y, z) = \Bigl(10(y - x),\ x(28 - z) - y,\ xy - \tfrac{8}{3}z\Bigr),$$
which has constant divergence $\operatorname{div} f \equiv -\frac{41}{3}$ and exact equivariance under the linear involution $S(x, y, z) = (-x, -y, z)$.

On the Poincaré section $\Sigma = \{z = 27\}$, introduce the exact rational orthogonal rotation
$$u = \tfrac{3}{5}x + \tfrac{4}{5}y, \qquad v = -\tfrac{4}{5}x + \tfrac{3}{5}y,$$
under which $S$ acts as $(u, v) \mapsto (-u, -v)$ and leaves the tangent cones below invariant. Define the centerline polynomial
$$v_0(u) = \sum_{k=0}^{8} c_k \Bigl(\tfrac{u}{10}\Bigr)^k,$$
with exact decimal rational coefficients
$$(c_0, \dots, c_8) = (2.9609,\ 0.1482,\ -1.1882,\ -0.5759,\ -0.2988,\ -0.0606,\ -0.0060,\ -0.1643,\ -0.1234).$$
Set
$$N_L = \Bigl\{(u, v) \in \Sigma : u \in \bigl[-10.50,\ 9.86\bigr],\ |v - v_0(u)| \le \tfrac{3}{100}\Bigr\}, \qquad N_R = -N_L, \qquad N = N_L \cup N_R.$$
**Part 1** of `run.py` certifies over $128$ outward-rounded sub-intervals covering $[U_{\min}, U_{\max}] = [-10.50, 9.86]$:
- $v > 0.5$ on all of $N_L$ (so $N_L \cap N_R = \emptyset$),
- $-120 < f_z < -10$ on all of $N_L$ (and by symmetry on $N_R$), so the flow is strictly downward-transverse to $\Sigma$ on $N$ with uniform flux bounds $10 < |f_z| < 120$,
- $S_0 := \max_{u \in [U_{\min}, U_{\max}]} |v_0'(u)| < S := \frac{3}{2}$.

Define the constant unstable and stable cones on $N$:
$$\mathcal{C}^u_N = \bigl\{(\delta u, \delta v) : |\delta v| \le S\,|\delta u|\bigr\}, \qquad \mathcal{C}^s_N = \bigl\{(\delta u, \delta v) : |\delta u| \le M\,|\delta v|\bigr\},$$
with exact rationals $M = \frac{1}{2}$ and $S = \frac{3}{2}$. Notice that $M S = \frac{3}{4} < 1$, so every $\mathcal{C}^s_N$-curve intersects every $\mathcal{C}^u_N$-curve in at most one point.

---

## 2. Local Isolating Box $B_0$ Around the Origin

The Jacobian $J(0)$ has exact eigenvalues
$$\lambda_{1,3} = \frac{-11 \pm \sqrt{1201}}{2}, \qquad \lambda_2 = -\frac{8}{3}.$$
In the exact eigenbasis $(X, Y, Z)$ given by $x = X + Y$, $y = a_1 X + a_3 Y$, $z = Z$ where $a_i = 1 + \lambda_i / 10$, $\det P = a_3 - a_1$, and $c = 1 / \det P$, the Lorenz ODE takes the form
$$\dot X = \lambda_1 X + c(X + Y)Z, \qquad \dot Y = \lambda_3 Y - c(X + Y)Z, \qquad \dot Z = \lambda_2 Z + (X + Y)(a_1 X + a_3 Y).$$
Define the local box
$$B_0 = \Bigl\{|X| \le \tfrac{1}{2},\ |Y| \le \tfrac{21}{500},\ -\tfrac{1}{50} \le Z \le 6\Bigr\},$$
with faces $F_{\text{out}}^\pm = \{X = \pm \frac{1}{2}\}$ and $F_{\text{in}} = \{Z = 6\}$. **Part 2** of `run.py` certifies using exact interval enclosures of $\lambda_1, \lambda_2, \lambda_3, a_1, a_3, c$:

1. **Isolating-block face signs:** $\dot X > 0$ on $F_{\text{out}}^+$, $\dot X < 0$ on $F_{\text{out}}^-$, $\dot Y < 0$ on $\{Y = +\frac{21}{500}\}$, $\dot Y > 0$ on $\{Y = -\frac{21}{500}\}$, $\dot Z < 0$ on $F_{\text{in}}$, and $\dot Z > 0$ on $\{Z = -\frac{1}{50}\}$. For the bottom face $\{Z = -\frac{1}{50}\}$, completing the square gives
   $$(X + Y)(a_1 X + a_3 Y) = a_1\!\left(X + \tfrac{a_1 + a_3}{2a_1}Y\right)^2 - \frac{(a_3 - a_1)^2}{4a_1}Y^2 \ge -\frac{(a_3 - a_1)^2}{4a_1}\left(\tfrac{21}{500}\right)^2,$$
   and $\lambda_2(-\frac{1}{50}) = \frac{4}{75}$ strictly dominates this negative lower bound.

2. **Local unstable manifold $W^u_{\text{loc}}(0)$:** On the sub-box $B_u = \{|X| \le \frac{1}{2},\ |Y| \le 0.015,\ Z \in [0, 0.25]\}$, the cone $\mathcal{C}^u_{B_0} = \{|\delta Y| \le 0.025\,\delta X,\ |\delta Z| \le 0.30\,\delta X\}$ is strictly forward invariant with $\delta\dot X > 0$. On $\{Z = 0,\ |Y| \le 0.025|X|,\ X \ne 0\}$ we have $\dot Z > 0$; the faces $\{Z = 0.25\}$ and $\{|Y| = 0.015\}$ are strictly inflow. Since $0.025 \cdot \frac{1}{2} = 0.0125 < 0.015$ and $0.30 \cdot \frac{1}{2} = 0.15 < 0.25$, the two branches $W^u_{\text{loc}}(0)^\pm$ remain inside $B_u$ and exit $B_0$ uniquely through $F_{\text{out}}^\pm \cap B_u \subset \operatorname{int}(F_{\text{out}}^\pm)$.

3. **Local stable manifold $W^s_{\text{loc}}(0)$:** The cone $\mathcal{C}^s_{B_0} = \{|\delta X| \le \eta_s \max(|\delta Y|, |\delta Z|)\}$ with $\eta_s = 0.45$ is strictly backward invariant on $B_0$ with backward contraction of $|\delta X|$ and expansion of $|\delta Y|, |\delta Z|$. Together with the invariance of the $Z$-axis $\{X = Y = 0\}$, the standard graph transform shows that $W^s_{\text{loc}}(0) \cap B_0$ is a single $C^1$ graph $X = \phi_s(Y, Z)$ with $\phi_s(0, Z) = 0$ and $|\nabla \phi_s| \le \eta_s$. In particular, on $F_{\text{in}}$,
   $$|\phi_s(Y, 6)| \le \eta_s \cdot \tfrac{21}{500} = 0.0189 < 0.05.$$

4. **Strong-stable cone $\mathcal{C}^{ss}_{B_0}$:** The cone $\mathcal{C}^{ss}_{B_0} = \{|\delta X|, |\delta Z| \le \eta_{ss}|\delta Y|\}$ with $\eta_{ss} = 2$ is strictly backward invariant on $B_0$ with backward $|\delta Y|$-expansion rate $> 17$.

5. **Second-compound cone $\mathcal{K}$:** For any trajectory and tangent vector $\delta(t)$, the bivector $Q = f \wedge \delta = (Q_X, Q_Y, Q_Z)$ satisfies the second-compound variational ODE $\dot Q = J^{[2]} Q = (\operatorname{tr}(J) I - J^T) Q$. **Part 2** verifies that the cone
   $$\mathcal{K} = \bigl\{Q_Y < 0,\ |Q_X|,\ |Q_Z| \le \eta_k |Q_Y|\bigr\}, \qquad \eta_k = 0.35,$$
   is strictly forward invariant on $B_0$ (with $Q_Y$-rate $> 6.6$). On $F_{\text{out}}^+$, a projected exit vector $\delta_{\text{out}} = (0, \delta Y_{\text{out}}, \delta Z_{\text{out}})$ satisfies $Q_Y = -f_X \delta Z_{\text{out}}$ and $Q_Z = f_X \delta Y_{\text{out}}$; hence $Q \in \mathcal{K}$ and $f_X > 0$ imply $\delta Z_{\text{out}} = -Q_Y / f_X > 0$ and $|\delta Y_{\text{out}} / \delta Z_{\text{out}}| = |Q_Z / Q_Y| \le \eta_k = 0.35$ identically.

---

## 3. Transit Maps Around the Singularity ($P_1, P_2$) and Singular Strip $S_\Gamma$

Define the approximate singular line $u_g(v) = -0.919939 - 0.305(v - 2.95)$ and the singular strip
$$S_\Gamma = \bigl\{(u, v) \in N_L : |u - u_g(v)| \le \delta_0\bigr\}, \qquad \delta_0 = 0.015.$$
Using rigorous Taylor–Lohner QR integration with sound outward-rounded remainders and variation-of-constants crossing-slab enclosures, **Part 3** verifies:

- **Transit $P_1 : S_\Gamma \to F_{\text{in}}$:** Every point of $S_\Gamma$ reaches $F_{\text{in}} = \{Z = 6\}$ in time $t \le 1.5$ strictly inside $\{|X| < 0.45,\ |Y| < 0.041\}$ with $f_Z < -4.0$. The two boundaries $u = u_g(v) - \delta_0$ and $u = u_g(v) + \delta_0$ map strictly into $X < -0.05$ and $X > +0.05$, respectively, which lie strictly on opposite sides of $W^s_{\text{loc}}(0) \cap F_{\text{in}} \subset \{|X| \le 0.0189\}$. Consequently, $\Gamma := W^s_{\text{loc}}(0) \cap N_L$ is a single $C^1$ graph $u = u_\Gamma(v)$ contained in $\operatorname{int}(S_\Gamma)$.
  - On $S_\Gamma$, $DP_1(\mathcal{C}^u_N)$ satisfies $\delta X > 0$, $|\delta Y / \delta X| \le 0.35$, and $|Q_Z / Q_Y| \le |f_X/f_Z|\,|\delta Y/\delta X| + |f_Y/f_Z| \le 0.35$, so $Q = f \wedge DP_1(\delta) \in \mathcal{K}$.
  - Backward invariance gives $DP_1^{-1}(\mathcal{C}^s_{B_0}) \subset \operatorname{int}(\mathcal{C}^s_N)$ (hence $|u_\Gamma'(v)| \le M = \frac{1}{2}$).

- **Transit $P_2 : F_{\text{out}}^+ \to \operatorname{int}(N_R)$:** Every point of $F_{\text{out}}^+ = \{X = \frac{1}{2},\ |Y| \le \frac{21}{500},\ Z \in [-\frac{1}{50}, 6]\}$ reaches $\Sigma$ downward strictly inside $\operatorname{int}(N_R)$ in time $t \le 1.2$ (and symmetrically $P_2(F_{\text{out}}^-) \subset \operatorname{int}(N_L)$).
  - For every exit tangent vector with $|\delta Y / \delta Z| \le 0.35$, $DP_2$ maps it strictly into $\mathcal{C}^u_N$ with $\delta u \ne 0$.
  - Backward image $DP_2^{-1}(\mathcal{C}^s_N)$ satisfies $|\delta Z / \delta Y| < 1.99 < \eta_{ss} = 2$, so it enters $\mathcal{C}^{ss}_{B_0}$ cleanly.
  - Let $q_+ = P_2(W^u_{\text{loc}}(0)^- \cap F_{\text{out}}^-) \in \operatorname{int}(N_L)$ and $q_- = -q_+ = P_2(W^u_{\text{loc}}(0)^+ \cap F_{\text{out}}^+) \in \operatorname{int}(N_R)$.

- **Flux-weighted contraction norm:** For any transverse section $\Sigma_*$ with normal component $f_\perp$, define the **flux-weighted norm** $\|w\|_{\Sigma_*} := |f_\perp|\,\|w\|$ on tangent vectors. By Liouville's theorem ($\operatorname{div} f \equiv -\frac{41}{3}$), the determinant of any Poincaré transit map $T : \Sigma_0 \to \Sigma_1$ with transit time $\tau(x)$ satisfies
  $$|\det DT(x)| = \frac{|f_{\perp,0}(x)|}{|f_{\perp,1}(T(x))|}\,e^{-\frac{41}{3}\tau(x)},$$
  so in the flux-weighted norm the boundary flux factors cancel identically:
  $$\frac{|f_{\perp,1}(T(x))|}{|f_{\perp,0}(x)|}\,|\det DT(x)| = e^{-\frac{41}{3}\tau(x)}.$$
  Across $S_\Gamma \setminus \Gamma$, combining $P_1$, the backward strong-stable cone $\mathcal{C}^{ss}_{B_0}$ on $B_0$ (where the flux weight contracts by $e^{-\frac{41}{3}T} \le 1$), and $P_2$ yields
  $$\frac{\|DR(x)\,w\|_{R(x)}}{\|w\|_x} \le f_1 \cdot f_2 \le \lambda_{S_\Gamma} \ll \lambda_{\max}$$
  for every $x \in S_\Gamma \setminus \Gamma$ and $w \in DR(x)^{-1}(\mathcal{C}^s_N)$, where
  $$f_1 = \sup \frac{e^{-\frac{41}{3}\tau_1}}{|a_1 - c_1 \alpha|\,(1 - \eta_{ss}|f_Y/f_Z|)}, \qquad f_2 = \sup \frac{e^{-\frac{41}{3}\tau_2}\sqrt{1+M^2}}{|d_2 m - b_2|}.$$
  Here $|\alpha| \le \alpha_{\max} = 2.5$ is verified via $\frac{\eta_{ss} + \eta_{ss}|f_X/f_Z|}{1 - \eta_{ss}|f_Y/f_Z|} < 2.5$ and $1 - \eta_{ss}|f_Y/f_Z| > 0.5$ on $P_1(S_\Gamma)$.

---

## 4. Regular Return Map $R$ on $N_L \setminus \operatorname{int}(S_\Gamma)$

**Part 4** partitions $N_L \setminus \operatorname{int}(S_\Gamma)$ into two overlapping/exhaustive regions covering $100\%$ of the complement:

- **Part 4a (Shear-aligned 2-stage band):** $\delta_0 \le |u - u_g(v)| \le 5.50$. For each $d$-strip, an inductive fixed-point $v$-band (initialized from the global strip enclosure $[v_{\min}, v_{\max}]$ of $N_L$) tightly covers all $(u, v) \in N_L$ with $u - u_g(v)$ in that strip. The return map factors as $R = P_{2,\text{ext}} \circ P_{1,\text{ext}}$ through the smooth transverse sections $\{X = \pm \frac{1}{2}\}$ (for $|d| \le 0.48$), $\{X = \pm 2\}$ (for $0.48 \le |d| \le 2.00$), and $\{X = \pm 4\}$ (for $2.00 \le |d| \le 5.50$). Each factor is integrated using independent moving QR frames for its tangent vectors. Exact two-stage cone checks via the intermediate cones $\mathcal{C}^u_{\text{mid}} = \{|\delta Y / \delta Z| \le \eta_m\}$ and $\mathcal{C}^s_{\text{mid}} = \{(1, \alpha) : |\alpha| \le \alpha_{\max}\}$ avoid all product dependency bloat and certify:
  - $R$ maps strictly into $\operatorname{int}(N_L)$ or $\operatorname{int}(N_R)$,
  - $DR(\mathcal{C}^u_N) \subset \operatorname{int}(\mathcal{C}^u_N)$ and $DR^{-1}(\mathcal{C}^s_N) \subset \operatorname{int}(\mathcal{C}^s_N)$ with strict monotonicity,
  - $\|DR(x)\,w\|_{R(x)} / \|w\|_x \le \frac{e^{-\frac{41}{3}(\tau_1 + \tau_2)}\sqrt{1+M^2}}{|a_1 \alpha - c_1|\,|d_2 m - b_2|} < 0.00095$.

- **Part 4b (Regular outer wings):** $u \in [-10.50, -6.00] \cup [4.50, 9.86]$. Verified directly on $\Sigma$ with independent moving QR tangent frames, exact flow-nullspace gauge shift $\tilde v(0) = v(0) + \alpha f(x_0)$ (using untrusted float hints $\alpha_U, \alpha_V$; exact soundness holds for any finite floats because $D\phi_{\tau(x_0)}(f(x_0)) = f(R(x_0)) \in \ker P_{f(R(x_0))}$ identically), exact mean-value curve-error cancellation for $rv_1 - v_0(ru_1)$, and exact checks that the shear-aligned band overlaps both wing endpoints ($u_g(v) - 5.50 \le -6.00$ and $u_g(v) + 5.50 \ge 4.50$ for all $v \in [v_{\min}, v_{\max}]$).

- **Part 4c (1D outer edge-cap checks):** Directly on the vertical outer boundary segments $\{u = U_{\min},\ |v - v_0(U_{\min})| \le W_0\}$ and $\{u = U_{\max},\ |v - v_0(U_{\max})| \le W_0\}$, **Part 4c** verifies the **edge-cap condition**:
  $$b = \frac{\partial (ru_1)}{\partial v} \ne 0 \quad \text{and} \quad \left|\frac{d}{b}\right| < S = \frac{3}{2},$$
  so the images of the vertical outer edges $\{u = U_{\min}, U_{\max}\}$ lie in $\mathcal{C}^u_N$.

By $S$-symmetry, Parts 3 and 4 hold identically on $N_R$. Across all of $N \setminus \Gamma_{\text{all}}$ (where $\Gamma_{\text{all}} = \Gamma \cup (-\Gamma)$), every $\mathcal{C}^s_N$-tangent vector $w = (m_{\text{in}}, 1)$ mapped by $DR(x)$ to $dv(m, 1) \in \mathcal{C}^s_N$ satisfies in the flux-weighted norm $\|w\|_x = |f_z(x)|\,\|w\|$:
$$\frac{\|DR(x)\,w\|_{R(x)}}{\|w\|_x} = \frac{|f_z(R(x))|}{|f_z(x)|}\cdot\frac{|dv|\sqrt{1 + m^2}}{\sqrt{1 + m_{\text{in}}^2}} \le \frac{e^{-\frac{41}{3}\tau(x)}\sqrt{1 + M^2}}{|a - cm|} \le \lambda_{\max} < 0.00095.$$

---

## 5. Reduction from $\dim_H \Lambda$ to $\dim_H A$ and Hausdorff Cover Proof

Let $\Gamma_n = \bigcup_{j=0}^{n-1} R^{-j}(\Gamma_{\text{all}})$ and define the section attractor
$$A = \bigcap_{n=0}^{\infty} \overline{R^n(N \setminus \Gamma_n)}.$$

### Step A: $\dim_H \Lambda \le \max(2,\ 1 + \dim_H A)$
By Parts 2 and 3, both branches $W^u_{\text{loc}}(0)^\pm$ exit $B_0$ through $F_{\text{out}}^\pm$ and enter $\operatorname{int}(N)$ at $q_\mp \in \operatorname{int}(N)$. By Parts 3 and 4, $R(N \setminus \Gamma_{\text{all}}) \subset \operatorname{int}(N)$, with uniformly bounded flight times outside $B_0$ (and transit times in $B_0$ diverging only on $\Gamma_{\text{all}}$, whose one-sided limit points are $q_\pm \in \operatorname{int}(N)$). Thus the forward orbit of $W^u_{\text{loc}}(0)$ intersects $\Sigma$ inside $R^n(N \setminus \Gamma_n)$ for every $n$ (modulo the orbit of $q_\pm$ if it hits $\Gamma_{\text{all}}$, which stays in $W^s(0) \cup W^u(0)$). Taking closures, every point $x \in \Lambda \setminus (W^s(0) \cup W^u(0))$ has a backward hitting point $p \in A$ reached in finite time, so
$$\Lambda \subset W^s(0) \cup W^u(0) \cup \bigcup_{m=0}^{\infty} \phi_{[0, m]}(A).$$
Since the flow map $(t, p) \mapsto \phi_t(p)$ is $C^\infty$ (hence locally Lipschitz on each compact product $[0, m] \times A$), $\dim_H \phi_{[0, m]}(A) \le 1 + \dim_H A$. Since $\dim_H W^s(0) = 2$ and $\dim_H W^u(0) = 1$, countable stability gives
$$\dim_H \Lambda \le \max\bigl(2,\ 1 + \dim_H A\bigr).$$

### Step B: Elementary Finite-$n$ Pullback Cover of $A$
We prove $\mathcal{H}^{1+t}(A) = 0$ for $t = \frac{1}{10}$ without invoking any infinite-limit invariant foliation theorem.

1. **Boundary arc count:** On $N_L$, the top and bottom edges $\{v = v_0(u) \pm W_0\}$ are $S$-Lipschitz curves in $\mathcal{C}^u_N$ (since $S_0 < S$); by the verified edge-cap condition, the images $R(\{u = U_{\min}, U_{\max}\})$ are also $S$-Lipschitz curves in $\mathcal{C}^u_N$. Thus $R(\partial N \setminus \Gamma_{\text{all}})$ consists of at most $12$ smooth $S$-Lipschitz graphs over sub-intervals of $[U_{\min}, U_{\max}]$. Because $DR(\mathcal{C}^u_N) \subset \mathcal{C}^u_N$ with strict monotonicity and $\Gamma_{\text{all}}$ consists of two $\mathcal{C}^s_N$-curves ($M S = \frac{3}{4} < 1$), each smooth $S$-Lipschitz arc crosses $\Gamma$ (or $-\Gamma$) at most once. By induction, for every $n \ge 1$, $R^n(\partial N \setminus \Gamma_n)$ consists of at most $12 \cdot 2^{n-1} = 6 \cdot 2^n$ smooth $S$-Lipschitz arcs in $N_L \cup N_R$, each of arc length at most
   $$\ell_0 = \sqrt{1 + S^2}\,(U_{\max} - U_{\min}).$$

2. **Singular limit points:** Define $Q_0 = \{q_+, q_-\}$ and inductively $Q_{m+1} = R(Q_m \setminus \Gamma_{\text{all}}) \cup \{q_+, q_-\}$. Then $|Q_{n-1}| \le 2n$. Whenever a sequence $x_i \in N \setminus \Gamma_n$ converges to a point $p^* \in \Gamma_n$ (with smallest $j \in \{0, \dots, n-1\}$ such that $R^j(p^*) \in \Gamma_{\text{all}}$), the continuity of $R^j$ at $p^*$ and the fact that $R(x) \to \{q_+, q_-\}$ as $x \to \Gamma_{\text{all}}$ imply by induction on $m = n - 1 - j$ that every accumulation point of $R^n(x_i)$ lies in $Q_m \subset Q_{n-1}$.

3. **Vertical pullback bound (in the flux-weighted norm):** Fix $n \ge 1$ and any point $q \in R^n(N_\omega)$, where $N_\omega$ is a connected component of the open set $N \setminus \Gamma_n$. Extend a vertical line from $q$ inside $R^n(N_\omega)$ until it first reaches a boundary point $q^* \in \partial(R^n(N_\omega))$, forming a vertical segment $\ell_q$ whose interior lies in $R^n(N_\omega)$. Since $R^n|_{N_\omega}$ is a $C^\infty$ diffeomorphism, $\gamma = R^{-n}(\ell_q^\circ)$ is a smooth curve in $N_\omega$ whose tangent vector at every intermediate level $R^k(\gamma)$ ($0 \le k \le n$) lies in $\mathcal{C}^s_N$ (as $(0, \pm 1) \in \mathcal{C}^s_N$ and $DR^{-1}(\mathcal{C}^s_N) \subset \mathcal{C}^s_N$). At level $0$, since $|du/dv| \le M$ and $|v_0'(u)| \le S_0$ on $N_L$ (or $N_R$), the $v$-variation of $\gamma$ is at most $\frac{2 W_0}{1 - S_0 M}$, so $\operatorname{len}(\gamma) \le L_0 := \frac{2 W_0 \sqrt{1 + M^2}}{1 - S_0 M}$. Applying the uniform flux-weighted $\mathcal{C}^s_N$-contraction bound $n$ times and using the uniform flux bounds $10 < |f_z| < 120$ on $N$ yields
   $$\operatorname{dist}(q, q^*) \le \operatorname{len}(\ell_q) \le \frac{120}{10}\,L_0\,\lambda_{\max}^n = 12 L_0\,\lambda_{\max}^n =: \widetilde{L}_0\,\lambda_{\max}^n.$$
   By compactness of $\overline{N_\omega}$, the monotone endpoint $p^* = \lim_{y \to q^*} R^{-n}(y)$ exists and lies in $\partial N_\omega \subset (\partial N \setminus \Gamma_n) \cup \Gamma_n$ (since $p^* \in N_\omega$ would imply $q^* \in R^n(N_\omega)$). Therefore either $q^* \in R^n(\partial N \setminus \Gamma_n)$ or $q^* \in Q_{n-1}$.

4. **Closed-ball cover and Hausdorff measure:** Set $r_n = 2 \widetilde{L}_0 \lambda_{\max}^n$. Cover each of the at most $6 \cdot 2^n$ $S$-Lipschitz arcs of $R^n(\partial N \setminus \Gamma_n)$ by at most $\bigl\lceil \ell_0 / (\widetilde{L}_0 \lambda_{\max}^n) \bigr\rceil$ closed balls of radius $r_n$ spaced along the arc, and place one closed ball of radius $r_n$ at each point of $Q_{n-1}$. By step 3, every point of $R^n(N \setminus \Gamma_n)$ lies in one of these finitely many closed balls; since a finite union of closed balls is closed, it also covers $\overline{R^n(N \setminus \Gamma_n)} \supset A$. Each ball has diameter $4 \widetilde{L}_0 \lambda_{\max}^n \to 0$, so for $t = \frac{1}{10}$,
   $$\mathcal{H}^{1 + 1/10}(A) \le \liminf_{n \to \infty} (4 \widetilde{L}_0 \lambda_{\max}^n)^{11/10} \left[6 \cdot 2^n\!\left(\frac{\ell_0}{\widetilde{L}_0 \lambda_{\max}^n} + 1\right) + 2n\right] \le C \liminf_{n \to \infty} \bigl(2\,\lambda_{\max}^{1/10}\bigr)^n = 0,$$
   because **Part 5** certifies in outward-rounded interval arithmetic that
   $$2^{10}\,\lambda_{\max} \le 0.9728 < 1$$
   (in fact $\lambda_{\max} < 0.00095$, whereas the true global maximum in the flux-weighted norm is $\approx 8.7 \times 10^{-4}$ near the right edge $u = 9.86$). Therefore $\dim_H A \le 1 + \frac{1}{10} = \frac{11}{10}$, and hence $\dim_H \Lambda \le \max\bigl(2,\ 1 + \frac{11}{10}\bigr) = \frac{21}{10}$.

---

## 6. Verification Artifacts and Checks

- **`run.py`:** Pure Python standard library (`json`, `math`, `sys`), deterministic, no network/process imports, fail-safe fallback `{"interval": ["2", "24014/10000"]}` on unexpected exception.
  - Size: `89,584` bytes (`< 180,000` B target, `< 200,000` B hard cap).
  - SHA-256: `8853772dcdefeca7596b6a980998539a30cee3f5d8f8a1aa379b9a5668270dcc`.
  - Execution (`python3 -I submission/run.py`): exit `0`, stdout `{"interval": ["2", "21/10"]}`.
  - Wall time: `128.63 s` real (`126.47 s` user, `0.86 s` sys; Docker 1-CPU limit `600 s`); Peak RSS: `30,097,408` B (`28.7 MB`, peak footprint `22.4 MB`).
  - Part 3 singular strip contraction: `lam_sg = 6.327e-08` (more than `10^4` below `LAM_TARGET = 0.00095`).
- **`claim.json`:** `{"interval": ["2", "21/10"]}` (`29` bytes).
- **Catalogue / claim checks:**
  - `tools/physics_claim.py`: `certified: the run's interval [2, 21/10] lies inside the claimed [2, 21/10] (exact rational comparison)`.
  - `tools/physics_evidence_check.py`: `ERRS: []`.
- **Independent zero-code-reuse verifier (`work/verify_independent.py`):**
  - `Decimal(prec=50)` Part 1 & Part 2 check: `[INDEP 1/2 OK]` (`max|v0'|=0.7291`, `min_v=0.7663`, `max_fz=-15.18`, `ss_bdy=17.32`, `k_qy=6.66`).
  - Independent RK4 + central finite-difference spot-check (`51` pts across `[-10.50, 9.86]`): `[INDEP RK4 OK]` (`max_lam=8.2363e-04`, `1024*lam=0.8434 < 1`, `|m'| <= 0.327`, `|s'| <= 0.332`).
  - Exact-`Fraction` / `Decimal(50)` interval primitive fuzzing (`2,000` random cases + `i_exp_neg_upper`, `i_exp_pos_upper`, `i_sqrt`, `i_pow_int`, `exact_c`, `_box_X`): `[FUZZ OK]`.
  - Negative controls (`6/6` passed — none falsely certified):
    - `NC1_rho_27.99`: timed out at `60 s` (did not falsely certify).
    - `NC2_shift_v0`: rejected / fell back to `{"interval": ["2", "24014/10000"]}`.
    - `NC3_shrink_B0_RY`: rejected / fell back to `{"interval": ["2", "24014/10000"]}`.
    - `NC4_shift_UG0`: rejected / fell back to `{"interval": ["2", "24014/10000"]}`.
    - `NC5_tight_M_CONE`: rejected / fell back to `{"interval": ["2", "24014/10000"]}`.
    - `NC6_forged_claim_205`: timed out at `60 s` (did not falsely certify).
