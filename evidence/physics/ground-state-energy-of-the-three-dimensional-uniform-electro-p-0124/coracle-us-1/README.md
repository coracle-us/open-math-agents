# Ground-State Energy of the 3D Spin-Unpolarised Uniform Electron Gas at $r_s = 1$

**Claimed rigorous enclosure (Hartree per electron, thermodynamic limit):**
$$0.20517908 \le \varepsilon \le 0.64678528.$$

This strictly narrows **both** ends of the elementary enclosure $[0.2049, 0.6468]$ recorded in the problem statement:
- **Lower end:** $0.20517908$ improves on $0.2049$ by $+2.7908 \times 10^{-4}\ \mathrm{Ha}$, and improves on the exact Lieb–Narnhofer + free-kinetic value $t_{\mathrm{HF}} - \frac{9}{10} = \frac{3}{10}(9\pi/4)^{2/3} - \frac{9}{10} \approx 0.20495057$ by $+2.2851 \times 10^{-4}\ \mathrm{Ha}$ (more than twice the problem's $10^{-4}$ precision scale).
- **Upper end:** $0.64678528$ improves on $0.6468$ by $-1.472 \times 10^{-5}\ \mathrm{Ha}$ via certified rational bounds on the exact plane-wave Hartree–Fock energy $t_{\mathrm{HF}} + e_x = \frac{3}{10}(9\pi/4)^{2/3} - \frac{3}{4}(9/(4\pi^2))^{1/3} \approx 0.6467852724$.

Every step of the proof below is completely self-contained, and every numerical inequality used in the proof is verified in exact rational arithmetic (`fractions.Fraction`) inside `run.py` with no floating-point assumptions.

---

## 1. Setup and Periodic Box Representation

Fix $n = \frac{3}{4\pi}$ (so $r_s = (3/(4\pi n))^{1/3} = 1$) and $k_F = (3\pi^2 n)^{1/3} = (9\pi/4)^{1/3}$. For even $N = 2M \ge 2$, let $L = (N/n)^{1/3}$, $V = L^3$, $\Lambda = \mathbb{R}^3 / L\mathbb{Z}^3$, and $\Lambda^* = \frac{2\pi}{L}\mathbb{Z}^3$. We consider $N$ spin-$\frac12$ electrons with $N_\uparrow = N_\downarrow = M$ and periodic Ewald jellium Hamiltonian
$$H = T + U_{\mathrm{Ew}}, \qquad T = -\frac12 \sum_{i=1}^N \nabla_i^2,$$
$$U_{\mathrm{Ew}}(X) = \frac{1}{2V} \sum_{\mathbf{q} \in \Lambda^* \setminus \{0\}} \frac{4\pi}{|\mathbf{q}|^2} \bigl(|\hat\rho(\mathbf{q})|^2 - N\bigr) + \frac{N}{2}\xi_M(L),$$
where $X = (\mathbf{r}_1, \dots, \mathbf{r}_N) \in \Lambda^N$, $\hat\rho(\mathbf{q}) = \sum_{i=1}^N e^{-i\mathbf{q}\cdot\mathbf{r}_i}$, and $\xi_M(L) = c_M / L$ ($c_M \approx -2.837297479$) is the cubic Madelung constant.

Throughout, let $d_\Lambda(\mathbf{x}, \mathbf{y})$ denote the periodic geodesic distance on $\Lambda = \mathbb{R}^3 / L\mathbb{Z}^3$. We take $N$ sufficiently large that $L > 2 a^* = 4.29 > 4$.

---

## 2. Proof of the Lower Bound $\varepsilon \ge 0.20517908$

The proof couples kinetic energy and the **exact residual terms dropped in the classical Lieb–Narnhofer bound** at smearing radius $R = r_s = 1$, without invoking any external correlation theorem.

### Step 2.1. Exact periodic Lieb–Narnhofer decomposition at $R = 1$

Let $\chi_1(\mathbf{x}) = n\,\mathbf{1}_{|\mathbf{x}| \le 1}$ be the normalized uniform charge density on the unit ball $B_1$ ($\int_{\mathbb{R}^3} \chi_1(\mathbf{x})\,d^3x = 1$). Its Fourier transform is $\hat\chi_1(\mathbf{q}) = 3(\sin q - q\cos q)/q^3$ ($q = |\mathbf{q}|$), and the Coulomb interaction between two uniform unit balls separated by distance $r \ge 0$ is given by Newton's shell theorem (verified by exact differentiation and Fourier integral in `work/verify_independent.py`):
$$F_1(r) = (\chi_1 * v * \chi_1)(r) = \begin{cases} \dfrac{6}{5} - \dfrac{r^2}{2} + \dfrac{3r^3}{16} - \dfrac{r^5}{160}, & 0 \le r \le 2, \\[6pt] \dfrac{1}{r}, & r \ge 2. \end{cases}$$
Define the compactly supported short-range remainder potential
$$w_1(r) := \frac{1}{r} - F_1(r), \qquad r > 0,$$
which vanishes identically for $r \ge 2$ and satisfies
- $w_1(2) = 0$;
- $-r^2 w_1'(r) = 1 - r^3 + \frac{9}{16} r^4 - \frac{1}{32} r^6 \ge 0$ for all $r \in [0, 2]$ (certified in `run.py` by nonnegativity of all 7 Bernstein coefficients on $[0, 2]$), so $w_1$ is nonincreasing and nonnegative on $(0, \infty)$;
- $\hat w_1(\mathbf{q}) = \frac{4\pi}{q^2}(1 - |\hat\chi_1(q)|^2)$ for $\mathbf{q} \neq 0$, and
  $$\hat w_1(0) = \int_{\mathbb{R}^3} w_1(|\mathbf{r}|)\,d^3r = 4\pi \int_0^2 r^2 \bigl(r^{-1} - F_1(r)\bigr)\,dr = \frac{4\pi}{5}.$$

For any configuration $X = (\mathbf{r}_1, \dots, \mathbf{r}_N) \in \Lambda^N$, let $\rho_1(\mathbf{x}) = \sum_{i=1}^N \chi_1(\mathbf{x} - \mathbf{r}_i)$ be the periodized smeared charge density on $\Lambda$ (well-defined since $L > 2$). Since $\rho_1 - n \in L^\infty(\Lambda)$ has zero mean, there is a unique zero-mean periodic potential $\Phi \in H^2(\Lambda) \cap W^{2,p}(\Lambda)$ ($p < \infty$) solving $-\Delta \Phi = 4\pi(\rho_1 - n)$, with periodic electric field $\mathbf{E} = -\nabla \Phi \in H^1(\Lambda; \mathbb{R}^3) \cap C^{0,\alpha}(\Lambda; \mathbb{R}^3)$ satisfying
$$\frac{1}{8\pi} \int_\Lambda |\mathbf{E}(\mathbf{x})|^2\,d^3x = \frac{1}{2V} \sum_{\mathbf{q} \in \Lambda^* \setminus \{0\}} \frac{4\pi}{q^2} |\hat\chi_1(q)|^2 |\hat\rho(\mathbf{q})|^2.$$

Writing $\frac{4\pi}{q^2} = \frac{4\pi}{q^2}|\hat\chi_1(q)|^2 + \hat w_1(q)$ in the Ewald sum (using an Ewald convergence factor $e^{-q^2/(4\alpha^2)}$ and letting $\alpha \to \infty$) and applying exact Poisson summation to the compactly supported function $w_1$ (valid since $L > 4 = 2\,\mathrm{diam}(B_2)$), we obtain for every $X \in \Lambda^N$:
$$U_{\mathrm{Ew}}(X) = \frac{1}{8\pi} \int_\Lambda |\mathbf{E}(\mathbf{x})|^2\,d^3x + \sum_{1 \le i < j \le N} w_1\bigl(d_\Lambda(\mathbf{r}_i, \mathbf{r}_j)\bigr) - N\,c_1(N, L), \tag{1}$$
where
$$c_1(N, L) := \frac{1}{2}\!\left(\frac{1}{V}\sum_{\mathbf{q}\in\Lambda^*\setminus\{0\}} \frac{4\pi}{q^2}|\hat\chi_1(q)|^2 - \xi_M(L)\right) + \frac{N-1}{2V}\cdot\frac{4\pi}{5}.$$
*(Remark on the exact value of $c_1(N, L)$: the sum $\frac{1}{V}\sum_{\mathbf{q}\neq 0}\frac{4\pi}{q^2}|\hat\chi_1(q)|^2$ is the exact periodic Ewald self-interaction of a uniform unit ball, which equals $D(\chi_1, \chi_1) + \xi_M(L) + \hat w_1(0)/V$ for all $L > 2$: writing $h(\mathbf{x}) := v_{\mathrm{Ew}}(\mathbf{x}) - 1/|\mathbf{x}|$ on $B_2$, $h$ is smooth with constant Laplacian $\Delta h = +4\pi/V$ and $h(0) = \xi_M(L)$, so $h(\mathbf{z}) - \frac{\Delta h}{6}|\mathbf{z}|^2$ is harmonic; since $\chi_1 * \chi_1$ is radial with second moment $2\langle r^2\rangle_{\chi_1} = \frac{6}{5}$, the spherical mean-value property gives $\iint \chi_1(\mathbf{x})\chi_1(\mathbf{y}) h(\mathbf{x}-\mathbf{y})\,d^3x\,d^3y = h(0) + \frac{1}{3}(\Delta h)\langle r^2\rangle_{\chi_1} = \xi_M(L) + \frac{4\pi}{5V} = \xi_M(L) + \hat w_1(0)/V$. Substituting $D(\chi_1, \chi_1) = F_1(0) = \frac{6}{5}$ and $\frac{n}{2}\cdot\frac{4\pi}{5} = \frac{3}{10}$, the $1/V$ terms cancel **identically**:)*
$$c_1(N, L) = \frac{1}{2}\!\left(\frac{6}{5} + \frac{4\pi}{5V}\right) + \frac{N-1}{2V}\cdot\frac{4\pi}{5} = \frac{3}{5} + \frac{3}{10} = \frac{9}{10} \qquad (\text{exact for all } L > 4). \tag{2}$$
In particular, dropping both nonnegative terms in (1) recovers the classical Lieb–Narnhofer bound $U_{\mathrm{Ew}}(X) \ge -\frac{9}{10}N$.

### Step 2.2. Isolated-ball electrostatic lower bound

For any $X \in \Lambda^N$ and each $i \in \{1, \dots, N\}$, let $d_i(X) := \min_{j \neq i} d_\Lambda(\mathbf{r}_i, \mathbf{r}_j)$ and define the ball radius
$$\rho_i(X) := \min\!\left(\frac{d_i(X)}{2},\, d_i(X) - 1,\, \frac{L}{4}\right).$$
Define for $\rho \ge 0$:
$$e_{\mathrm{iso}}(\rho) := \begin{cases} 0, & \rho \le 1, \\[4pt] \displaystyle\frac{1}{2}\int_1^\rho \frac{(s^3 - 1)^2}{s^2}\,ds = \frac{1}{2}\left(\frac{\rho^5}{5} - \rho^2 - \frac{1}{\rho} + \frac{9}{5}\right), & \rho > 1. \end{cases}$$

**Lemma 1.** *For every $X \in \Lambda^N$ (with $L > 4$),*
$$\frac{1}{8\pi} \int_\Lambda |\mathbf{E}(\mathbf{x})|^2\,d^3x \ge \sum_{i=1}^N e_{\mathrm{iso}}(\rho_i(X)). \tag{3}$$

*Proof.* Only indices $i$ with $\rho_i := \rho_i(X) > 1$ contribute. For each such $i$, let $B_i = \{\mathbf{x} \in \Lambda : d_\Lambda(\mathbf{x}, \mathbf{r}_i) < \rho_i\}$.
1. **Embedded Euclidean balls:** Since $\rho_i \le L/4$, $B_i$ is isometric to an open Euclidean ball of radius $\rho_i$ in $\mathbb{R}^3$.
2. **Pairwise disjointness:** For any distinct $i, j$, $d_\Lambda(\mathbf{r}_i, \mathbf{r}_j) \ge \max(d_i, d_j) \ge \frac{d_i + d_j}{2} \ge \rho_i + \rho_j$, so $B_i \cap B_j = \emptyset$.
3. **Charge isolation:** For any $j \neq i$ and $\mathbf{x} \in B_i$, $d_\Lambda(\mathbf{x}, \mathbf{r}_j) \ge d_\Lambda(\mathbf{r}_i, \mathbf{r}_j) - d_\Lambda(\mathbf{x}, \mathbf{r}_i) > d_i - \rho_i \ge 1$, so $\chi_1(\mathbf{x} - \mathbf{r}_j) = 0$ on $B_i$. Thus on $B_i$, $\rho_1(\mathbf{x}) - n = n(\mathbf{1}_{d_\Lambda(\mathbf{x},\mathbf{r}_i) \le 1} - 1)$.
4. **Divergence-theorem orthogonality:** In radial distance $s = d_\Lambda(\mathbf{x}, \mathbf{r}_i) \in [0, \rho_i]$, the enclosed charge is $Q(s) = \int_0^s 4\pi t^2 (\chi_1(t) - n)\,dt$, which equals $0$ on $[0, 1]$ and $1 - s^3$ on $[1, \rho_i]$. Define $\phi_0(s) = \int_s^{\rho_i} Q(t) t^{-2}\,dt$ and $\mathbf{E}_0 = -\nabla \phi_0$ on $B_i$. Then $\phi_0 \in C^1(\overline{B_i})$, $\phi_0|_{\partial B_i} = 0$, and $\nabla \cdot \mathbf{E}_0 = 4\pi(\rho_1 - n)$ on $B_i$. Setting $\mathbf{h} = \mathbf{E} - \mathbf{E}_0 \in H^1(B_i; \mathbb{R}^3)$, we have $\nabla \cdot \mathbf{h} = 0$ in $B_i$, so by the divergence theorem
   $$\int_{B_i} \mathbf{E}_0 \cdot \mathbf{h}\,d^3x = -\int_{\partial B_i} \phi_0 (\mathbf{h}\cdot\hat{\mathbf{n}})\,dS + \int_{B_i} \phi_0 (\nabla\cdot\mathbf{h})\,d^3x = 0.$$
   Hence
   $$\frac{1}{8\pi}\int_{B_i} |\mathbf{E}|^2\,d^3x = \frac{1}{8\pi}\int_{B_i} |\mathbf{E}_0|^2\,d^3x + \frac{1}{8\pi}\int_{B_i} |\mathbf{h}|^2\,d^3x \ge \frac{1}{2}\int_1^{\rho_i} \frac{(s^3 - 1)^2}{s^2}\,ds = e_{\mathrm{iso}}(\rho_i).$$
Summing over the pairwise disjoint balls $\{B_i\}$ yields (3). $\square$

### Step 2.3. Single-particle Voronoi reduction and radial Neumann bound

Fix any splitting parameter $\varepsilon_0 \in (0, 1)$. Combining (1) and (3), and writing $\sum_{i<j} w_1(d_{ij}) = \frac12 \sum_{i=1}^N \sum_{j\neq i} w_1(d_{ij})$:
$$H \ge (1 - \varepsilon_0) T - N\,c_1(N, L) + \sum_{k=1}^N \left( -\frac{\varepsilon_0}{2}\nabla_k^2 + \frac12 \sum_{j \neq k} w_1\bigl(d_\Lambda(\mathbf{r}_k, \mathbf{r}_j)\bigr) + e_{\mathrm{iso}}\bigl(\rho_k(X)\bigr) \right). \tag{4}$$

Define the radial effective potential $V_{\mathrm{eff}} : (0, \infty) \to [0, \infty)$ by
$$V_{\mathrm{eff}}(r) := \frac{1}{2} w_1(r) + e_{\mathrm{iso}}\!\left(\min\!\left(\frac{r}{2},\, r - 1\right)\right) = \begin{cases} \dfrac{1}{2} w_1(r), & 0 < r \le 2, \\[6pt] e_{\mathrm{iso}}(r/2), & r \ge 2. \end{cases}$$
Notice $V_{\mathrm{eff}}$ is continuous on $(0, \infty)$ with $V_{\mathrm{eff}}(2) = 0$.

For any $k \in \{1, \dots, N\}$ and any fixed configuration $X'_k = (\mathbf{r}_j)_{j \neq k} \in \Lambda^{N-1}$ of the other $N - 1$ particles, consider the 1-body potential on $\Lambda$:
$$W_{X'_k}(\mathbf{x}) := \frac{1}{2}\sum_{j \neq k} w_1\bigl(d_\Lambda(\mathbf{x}, \mathbf{r}_j)\bigr) + e_{\mathrm{iso}}\!\left(\min\!\left(\frac{d_\Lambda(\mathbf{x}, X'_k)}{2},\, d_\Lambda(\mathbf{x}, X'_k) - 1,\, \frac{L}{4}\right)\right).$$
Lift $X'_k$ to the periodic set $\widetilde X'_k = \{\mathbf{r}_j + L\mathbf{m} : j \neq k,\, \mathbf{m} \in \mathbb{Z}^3\} \subset \mathbb{R}^3$. For each $j \neq k$, let $V_j \subset \mathbb{R}^3$ be the open Euclidean Voronoi cell of $\mathbf{r}_j$ in $\widetilde X'_k$. Then:
1. $V_j$ is a bounded convex open polytope containing $\mathbf{r}_j$ (in fact $V_j \subset \mathbf{r}_j + (-L/2, L/2)^3$);
2. the quotient images of $\{V_j\}_{j \neq k}$ are pairwise disjoint and cover $\Lambda$ up to measure zero;
3. for every $\mathbf{x} \in V_j$, $d_\Lambda(\mathbf{x}, X'_k) = |\mathbf{x} - \mathbf{r}_j|$ and (since $w_1 \ge 0$) $\frac12 \sum_{l \neq k} w_1(d_\Lambda(\mathbf{x}, \mathbf{r}_l)) \ge \frac12 w_1(|\mathbf{x} - \mathbf{r}_j|)$.

Now fix parameters $E_0 > 0$, $0 < r_0 < 2 < a^*$, and take $L > 2 a^*$. Then $\frac{L}{4} > \frac{a^*}{2}$, so for every $\mathbf{x} \in V_j$ with $r = |\mathbf{x} - \mathbf{r}_j|$:
- if $r \le a^*$: $\min(\frac{r}{2}, r-1, \frac{L}{4}) = \min(\frac{r}{2}, r-1)$, so $W_{X'_k}(\mathbf{x}) \ge V_{\mathrm{eff}}(r)$;
- if $r > a^*$: $\min(\frac{r}{2}, r-1, \frac{L}{4}) \ge \frac{a^*}{2}$, so by monotonicity of $e_{\mathrm{iso}}$, $W_{X'_k}(\mathbf{x}) \ge e_{\mathrm{iso}}(a^*/2) = V_{\mathrm{eff}}(a^*)$.

Hence if $V_{\mathrm{eff}}(a^*) \ge E_0$, then on $V_j$ we have $W_{X'_k}(\mathbf{x}) \ge \widetilde V(r)$, where $\widetilde V(r) = V_{\mathrm{eff}}(r)$ for $r \le a^*$ and $\widetilde V(r) = E_0$ for $r > a^*$.

Because $V_j$ is convex and contains $\mathbf{r}_j$, in spherical coordinates $(r, \Omega)$ centered at $\mathbf{r}_j$ we have $V_j = \{\mathbf{r}_j + r\Omega : \Omega \in S^2,\, 0 \le r < r_{\max}(\Omega)\}$. For any $\psi \in H^1(\Lambda)$, dropping the nonnegative angular kinetic energy on each $V_j$ gives:
$$\int_{V_j} \left(\frac{\varepsilon_0}{2}|\nabla \psi|^2 + W_{X'_k}|\psi|^2\right) d^3x \ge \int_{S^2} \left[\int_0^{r_{\max}(\Omega)} \left(\frac{\varepsilon_0}{2}|\partial_r \psi|^2 + \widetilde V(r)|\psi|^2\right) r^2\,dr\right] d\Omega. \tag{5}$$

### Step 2.4. Exact 3-line Riccati–Barta certification on $[0, a]$ for all $a > 0$

**Lemma 2.** *Let $0 < r_0 < 2 < a^*$ and $E_0 > 0$. Suppose:*
1. *$V_{\mathrm{eff}}(r) \ge E_0$ for all $r \in (0, r_0]$ and $V_{\mathrm{eff}}(a^*) \ge E_0$;*
2. *there is a continuous, piecewise-linear function $z : [r_0, a^*] \to [0, \infty)$ with $z(r_0) = z(a^*) = 0$ such that on every open piece $(r_m, r_{m+1})$,*
   $$V_{\mathrm{eff}}(r) - E_0 - \frac{\varepsilon_0}{2}\!\left(z'(r) + \frac{2}{r} z(r) + z(r)^2\right) \ge 0. \tag{6}$$
*Then for every $a \in (0, \infty)$ and every $f \in H^1_{\mathrm{loc}}((0, a))$ with $\int_0^a (|f'|^2 + |f|^2) r^2\,dr < \infty$,*
$$\int_0^a \left(\frac{\varepsilon_0}{2}|f'(r)|^2 + \widetilde V(r)|f(r)|^2\right) r^2\,dr \ge E_0 \int_0^a |f(r)|^2 r^2\,dr. \tag{7}$$

*Proof.* Split $[0, a]$ into at most three regions:
- On $(0, \min(a, r_0)]$: $\widetilde V(r) = V_{\mathrm{eff}}(r) \ge E_0$ pointwise, and $\frac{\varepsilon_0}{2}|f'|^2 \ge 0$.
- On $[a^*, a]$ (if $a > a^*$): $\widetilde V(r) = E_0$ pointwise, and $\frac{\varepsilon_0}{2}|f'|^2 \ge 0$.
- On $[r_0, b]$ with $b := \min(a, a^*)$ (if $a > r_0$): since $r_0 > 0$, $f \in H^1(r_0, b) \hookrightarrow C([r_0, b])$. Because $z$ is continuous and piecewise $C^1$ on $[r_0, b]$, integration by parts across all subintervals (with all interior knot boundary terms cancelling) yields:
  $$0 \le \int_{r_0}^b \frac{\varepsilon_0}{2}\bigl|f' - z f\bigr|^2 r^2\,dr = \int_{r_0}^b \frac{\varepsilon_0}{2}\!\left(|f'|^2 + \Bigl(z' + \frac{2}{r}z + z^2\Bigr)|f|^2\right) r^2\,dr - \frac{\varepsilon_0}{2} b^2 z(b)|f(b)|^2 + \frac{\varepsilon_0}{2} r_0^2 \underbrace{z(r_0)}_{=0}|f(r_0)|^2.$$
  Since $z(b) \ge 0$, rearranging and applying (6) gives
  $$\int_{r_0}^b \left(\frac{\varepsilon_0}{2}|f'|^2 + V_{\mathrm{eff}}(r)|f|^2\right) r^2\,dr \ge \int_{r_0}^b \left[V_{\mathrm{eff}}(r) - \frac{\varepsilon_0}{2}\!\left(z' + \frac{2}{r}z + z^2\right)\right]|f|^2 r^2\,dr \ge E_0 \int_{r_0}^b |f|^2 r^2\,dr.$$
Adding the three region inequalities establishes (7). $\square$

### Step 2.5. Exact rational Bernstein certificate and thermodynamic limit

We choose the exact rationals
$$\varepsilon_0 = \frac{3}{10000}, \qquad E_0 = \frac{7}{12500} = 0.000560, \qquad r_0 = \frac{23}{20} = 1.15, \qquad a^* = \frac{429}{200} = 2.145,$$
and a continuous piecewise-linear $z(r)$ on $189$ subintervals ($160$ uniform subintervals on $[r_0, 2]$ and $29$ uniform subintervals of step $1/200$ on $[2, a^*]$), with knot values $z_k \in 10^{-6}\mathbb{Z}_{\ge 0}$ stored explicitly in `run.py` and $z_0 = z_{189} = 0$.

On each subinterval $[r_m, r_{m+1}]$, writing $z(r) = \alpha_m + s_m r$ and multiplying (6) by $2r > 0$ produces an exact **degree-6 polynomial** $P_m(r) = 2r(V_{\mathrm{eff}}(r) - E_0) - \varepsilon_0(r s_m + 2z(r) + r z(r)^2)$ (with distinct polynomial forms on $[r_0, 2]$ and $[2, a^*]$). `run.py` converts every $P_m$ to the Bernstein basis on $[r_m, r_{m+1}]$ in exact `fractions.Fraction` arithmetic and verifies that **all $7$ Bernstein coefficients are nonnegative** on all $189$ subintervals. By nonnegativity of Bernstein basis polynomials on $[0, 1]$, this proves (6) pointwise on all of $[r_0, a^*]$. It also verifies:
- $-r^2 w_1'(r) = 1 - r^3 + \frac{9}{16} r^4 - \frac{1}{32} r^6 \ge 0$ on $[0, 2]$ (all 7 Bernstein coefficients $\ge 0$), so $V_{\mathrm{eff}}(r) = \frac12 w_1(r) \ge \frac12 w_1(r_0) = V_{\mathrm{eff}}(r_0) \ge E_0$ on $(0, r_0]$;
- $V_{\mathrm{eff}}(a^*) = e_{\mathrm{iso}}(a^*/2) \ge E_0$ (exact rational margin $+1.275 \times 10^{-5} > 0$).

Combining (4), (5), and Lemma 2, and applying Pauli exclusion to $(1 - \varepsilon_0) T$ in the sector $N_\uparrow = N_\downarrow = M$ (whose ground-state kinetic energy per electron converges to $t_{\mathrm{HF}} = \frac{3}{10}(9\pi/4)^{2/3}$ as $N, V \to \infty$ at fixed $n$):
$$\frac{E_0(N, V)}{N} \ge (1 - \varepsilon_0)\frac{T_0(N, V)}{N} - c_1(N, L) + E_0 \xrightarrow{N,V\to\infty} (1 - \varepsilon_0) t_{\mathrm{HF}} - \frac{9}{10} + E_0.$$
Using exact Machin rational bounds for $\pi$ and integer-Newton certified cube roots for $k_F = (9\pi/4)^{1/3}$, `run.py` verifies
$$(1 - \varepsilon_0) t_{\mathrm{HF}} - \frac{9}{10} + E_0 > 0.20517908.$$

---

## 3. Proof of the Upper Bound $\varepsilon \le 0.64678528$

Let $|\mathrm{FS}\rangle$ be the normalized Slater determinant occupying the $M = N/2$ lowest-momentum plane waves $\mathbf{k}_1, \dots, \mathbf{k}_M \in \Lambda^*$ for each spin $\sigma \in \{\uparrow, \downarrow\}$. By the variational principle and exact evaluation of $\langle \mathrm{FS} | \hat\rho(\mathbf{q})\hat\rho(-\mathbf{q}) - N | \mathrm{FS} \rangle$ (Wick's theorem):
$$\frac{E_0(N, V)}{N} \le \frac{\langle \mathrm{FS} | H | \mathrm{FS} \rangle}{N} = \frac{1}{N}\sum_{j=1}^M |\mathbf{k}_j|^2 - \frac{1}{N V} \sum_{1 \le i < j \le M} \frac{4\pi}{|\mathbf{k}_i - \mathbf{k}_j|^2} \cdot 2 + \frac{1}{2}\xi_M(L).$$
As $N, V \to \infty$ at fixed $n = \frac{3}{4\pi} = \frac{k_F^3}{3\pi^2}$, the Madelung term $\frac12 \xi_M(L) = O(L^{-1}) \to 0$, the kinetic term converges to
$$t_{\mathrm{HF}} = \frac{2}{n}\int_{|\mathbf{k}| \le k_F} \frac{d^3k}{(2\pi)^3}\frac{|\mathbf{k}|^2}{2} = \frac{3}{10} k_F^2 = \frac{3}{10}\left(\frac{9\pi}{4}\right)^{2/3},$$
and the exchange term converges to
$$e_x = -\frac{1}{n} \iint_{|\mathbf{k}|,\,|\mathbf{k}'| \le k_F} \frac{d^3k\,d^3k'}{(2\pi)^6} \frac{4\pi}{|\mathbf{k} - \mathbf{k}'|^2} = -\frac{k_F^4}{16\pi^5 n} \cdot 4\pi^2 = -\frac{3 k_F}{4\pi} = -\frac{3}{4}\left(\frac{9}{4\pi^2}\right)^{1/3},$$
using the exact identity $\iint_{|\mathbf{x}|,|\mathbf{y}|\le 1} |\mathbf{x}-\mathbf{y}|^{-2}\,d^3x\,d^3y = 4\pi^2$. (Independently checked numerically in `work/verify_independent.py`.) Using the certified rational upper bound on $k_F$ and certified rational lower bound on $(9/(4\pi^2))^{1/3}$, `run.py` verifies
$$\varepsilon \le t_{\mathrm{HF}} + e_x < 0.64678528.$$

---

## 4. Verification Summary

- `python3 -I submission/run.py` runs purely in the Python standard library in under $1\ \mathrm{s}$, verifying all $189$ degree-6 Bernstein certificates, monotonicity of $w_1$, endpoint inequalities, Machin $\pi$ bounds, and integer cube-root bounds in exact `fractions.Fraction` arithmetic.
- `work/verify_independent.py` performs independent zero-code-reuse checks: Fourier-space quadrature check of $F_1(r)$, direct Ewald-sum verification of identity (1)–(2) on cubic and random configurations, direct verification of Lemma 1 on a periodic charge configuration, 2D quadrature check of $\iint_{|\mathbf{x}|,|\mathbf{y}|\le 1} |\mathbf{x}-\mathbf{y}|^{-2}\,d^3x\,d^3y = 4\pi^2$, de Casteljau / power-basis re-verification of the Riccati certificate, and negative controls.
