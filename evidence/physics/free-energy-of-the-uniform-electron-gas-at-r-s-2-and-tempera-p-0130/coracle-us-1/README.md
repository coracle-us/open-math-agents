# Certified Two-Sided Enclosure for the Free Energy of the Spin-Unpolarized 3D Uniform Electron Gas at $r_s = 2$, $\theta = 1$

## Result

Let $f = \lim_{N,V\to\infty} F_N / N$ be the Helmholtz free energy per electron (in Hartree atomic units) of the spin-unpolarized 3D uniform electron gas (jellium) with $N = 2M$ electrons ($M$ of each spin) in a periodic cubic box $\mathbb{T}_L^3 = (\mathbb{R}/L\mathbb{Z})^3$ of volume $V = L^3$ with a rigid uniform neutralizing background of density $n = N/V = 3/(4\pi r_s^3)$, at $r_s = 2$ and $\theta = k_B T / E_F = 1$.

We prove rigorously in the thermodynamic limit that
$$
-0.931598 \;\le\; f \;\le\; -0.620460.
$$
Compared with the recorded elementary enclosure $[-0.9807, -0.5306]$ (width $0.4501$ Ha), this improves **both** endpoints strictly:
- **Lower bound:** $+0.049102$ Ha tighter than $-0.9807$ (via a self-contained Lieb–Narnhofer + Golden–Thompson + Peierls–Jensen/Schur–Horn + Bonferroni bound).
- **Upper bound:** $-0.089860$ Ha tighter than $-0.5306$ and $-0.003460$ Ha tighter than the uncertified first-order exchange value $\approx -0.617$ (via the Gibbs–Bogoliubov–Peierls inequality with rescaled inverse temperature $\alpha = 11/10$).
- **Width:** $0.311138$ Ha ($50.1\%$ relative to $|b|$), reducing the enclosure width by $30.9\%$.

All numerical computations in `run.py` use pure Python standard-library **outward-rounded fixed-precision binary interval arithmetic** ($160$-bit fractional precision, $200$-bit guard precision for transcendental functions). No floating-point values are trusted anywhere in the proof.

---

## 1. Conventions and Exact Parameters

In Hartree atomic units ($\hbar = m_e = e = 4\pi\varepsilon_0 = 1$) at $r_s = 2$, $\theta = 1$:
$$
n = \frac{3}{4\pi r_s^3} = \frac{3}{32\pi}, \qquad n_\uparrow = n_\downarrow = \frac{n}{2},
$$
$$
k_F = (3\pi^2 n)^{1/3} = \frac{1}{2}\left(\frac{9\pi}{4}\right)^{1/3}, \qquad E_F = \frac{k_F^2}{2}, \qquad k_B T = \theta E_F = E_F, \qquad \beta = \frac{1}{E_F}.
$$
The Hamiltonian on the fixed-spin antisymmetric Hilbert space $\mathcal{H}_{M,M} = \Lambda^M L^2(\mathbb{T}_L^3) \otimes \Lambda^M L^2(\mathbb{T}_L^3)$ is
$$
H = T_\uparrow + T_\downarrow + U_L(\mathbf{X}, \mathbf{Y}), \qquad T_\uparrow = -\frac{1}{2}\sum_{i=1}^M \Delta_{\mathbf{x}_i}, \qquad T_\downarrow = -\frac{1}{2}\sum_{j=1}^M \Delta_{\mathbf{y}_j},
$$
where $\mathbf{X} = (\mathbf{x}_1,\dots,\mathbf{x}_M)$, $\mathbf{Y} = (\mathbf{y}_1,\dots,\mathbf{y}_M) \in \mathbb{T}_L^{3M}$, and the standard neutral Ewald Coulomb potential is
$$
U_L(\mathbf{r}_1,\dots,\mathbf{r}_N) = \frac{1}{2}\sum_{1 \le i \ne j \le N} G_L(\mathbf{r}_i - \mathbf{r}_j) + \frac{N}{2}\xi_L,
$$
where $G_L$ is the unique zero-mean periodic Green's function on $\mathbb{T}_L^3$ satisfying $-\Delta G_L = 4\pi(\delta_0 - V^{-1})$ in distributions, and $\xi_L = \lim_{\mathbf{r}\to 0}(G_L(\mathbf{r}) - |\mathbf{r}|^{-1})$ is the cubic-box Madelung constant ($\xi_L \approx -2.837297/L$).

---

## 2. Canonical-to-Grand-Canonical Equivalence Lemma

Let $\varepsilon(k) = \alpha k^2 / 2$ ($\alpha > 0$) be a one-body dispersion on $\mathbb{T}_L^3$ with dual lattice $\Lambda_L^* = \frac{2\pi}{L}\mathbb{Z}^3$. For each $M \ge 1$ with $L = (2M/n)^{1/3}$, let $\mu_L \in \mathbb{R}$ be the unique solution to
$$
\sum_{\mathbf{k}\in\Lambda_L^*} p_L(\mathbf{k}) = M, \qquad p_L(\mathbf{k}) = \frac{1}{e^{\beta(\varepsilon(k) - \mu_L)} + 1}.
$$
Let $X_{\mathbf{k}} \sim \operatorname{Bernoulli}(p_L(\mathbf{k}))$ be independent random variables and $S_L = \sum_{\mathbf{k}\in\Lambda_L^*} X_{\mathbf{k}}$. Then:
1. By Riemann-sum convergence of the strictly increasing density map $\mu \mapsto \frac{1}{V}\sum_{\mathbf{k}} (e^{\beta(\varepsilon(k)-\mu)}+1)^{-1}$, we have $\mu_L \to \mu^*$, where $\mu^*$ solves
   $$
   \frac{1}{2\pi^2}\int_0^\infty \frac{k^2\,dk}{e^{\beta(\varepsilon(k) - \mu^*)} + 1} = \frac{n}{2}.
   $$
2. The variance $\sigma_L^2 = \sum_{\mathbf{k}} p_L(\mathbf{k})(1 - p_L(\mathbf{k}))$ satisfies $\sigma_L^2 / V \to \frac{1}{2\pi^2}\int_0^\infty k^2 p(k)(1-p(k))\,dk > 0$, so $\sigma_L^2 = \Theta(M) \to \infty$.
3. By Fourier inversion on $\mathbb{Z}$, for any $r \in \{0,1,2\}$ and any subset $E \subset \Lambda_L^*$ of size $|E| \le 2$, letting $S_{L,E} = \sum_{\mathbf{k}\notin E} X_{\mathbf{k}}$:
   $$
   \mathbb{P}(S_{L,E} = M - r) = \frac{1}{2\pi}\int_{-\pi}^{\pi} e^{-it(M-r)}\prod_{\mathbf{k}\notin E}\bigl(1 - p_L(\mathbf{k}) + p_L(\mathbf{k}) e^{it}\bigr)\,dt.
   $$
   Since $|1 - p + pe^{it}|^2 = 1 - 4p(1-p)\sin^2(t/2) \le e^{-\frac{4}{\pi^2}p(1-p)t^2}$ on $[-\pi,\pi]$ and $\sigma_{L,E}^2 \ge \sigma_L^2 - 1/2 \ge \frac{1}{2}\sigma_L^2$ for large $M$, substituting $u = \sigma_L t$ yields the uniform integrable dominating function $e^{-\frac{2}{\pi^2}u^2}$. For $|t| \le \delta_L$ with $\delta_L \to 0$ and $\sigma_L \delta_L \to \infty$, dominated convergence gives
   $$
   \sqrt{2\pi}\,\sigma_L\,\mathbb{P}(S_{L,E} = M - r) \;\longrightarrow\; 1 \qquad \text{uniformly in } r \in \{0,1,2\} \text{ and } |E| \le 2.
   $$
4. Consequently, for the single-spin canonical partition function $Z_M^{(0)}(\alpha\beta) = \operatorname{Tr}_{\Lambda^M}(e^{-\alpha\beta T})$, since $\Xi_L^{\mathrm{GC}}(\mu_L) = \sum_{m=0}^\infty e^{\beta\mu_L m} Z_m^{(0)}(\alpha\beta)$, we have $Z_M^{(0)}(\alpha\beta) = e^{-\beta\mu_L M}\Xi_L^{\mathrm{GC}}(\mu_L)\mathbb{P}(S_L = M)$, and hence
   $$
   -\frac{1}{\beta M}\ln Z_M^{(0)}(\alpha\beta) = \mu_L - \frac{1}{\beta M}\ln \Xi_L^{\mathrm{GC}}(\mu_L) - \frac{\ln \mathbb{P}(S_L = M)}{\beta M} \;\longrightarrow\; f_0(n, T/\alpha) := \mu^* - \frac{1}{\beta n_\uparrow}\int_{\mathbb{R}^3}\frac{d^3k}{(2\pi)^3}\ln\!\left(1 + e^{\beta(\mu^* - \varepsilon(k))}\right),
   $$
   since $-\frac{1}{\beta M}\ln \mathbb{P}(S_L = M) = \frac{\ln M}{2\beta M} + O(M^{-1}) \to 0$.
5. In the dimensionless variable $u = \sqrt{\alpha}\,k/k_F$ and $\eta = \alpha\beta\mu^*$, using $n_\uparrow = k_F^3/(6\pi^2)$ and integration by parts,
   $$
   I_{1/2}(\eta) := 2\int_0^\infty \frac{u^2\,du}{e^{u^2-\eta}+1} = \frac{2}{3}\alpha^{3/2}, \qquad J(\eta) := 2\int_0^\infty u^2\ln(1 + e^{\eta - u^2})\,du = \frac{2}{3}I_{3/2}(\eta),
   $$
   $$
   f_0(n, T/\alpha) = \frac{E_F}{\alpha}\left(\eta - \frac{3}{2}\alpha^{-3/2} J(\eta)\right), \qquad t_0(n, T/\alpha) = \frac{E_F}{\alpha}\frac{I_{3/2}(\eta)}{I_{1/2}(\eta)} = \frac{9}{4}E_F\alpha^{-5/2} J(\eta).
   $$
6. Moreover, for canonical occupation numbers $N_{\mathbf{k},\sigma} \in \{0,1\}$,
   $$
   \mathbb{E}^{\mathrm{can}}[N_{\mathbf{k},\uparrow}] = p_L(\mathbf{k})\frac{\mathbb{P}(S_{L,\{\mathbf{k}\}} = M-1)}{\mathbb{P}(S_L = M)}, \qquad
   \mathbb{E}^{\mathrm{can}}[N_{\mathbf{k},\uparrow} N_{\mathbf{k}',\uparrow}] = p_L(\mathbf{k}) p_L(\mathbf{k}')\frac{\mathbb{P}(S_{L,\{\mathbf{k},\mathbf{k}'\}} = M-2)}{\mathbb{P}(S_L = M)} \quad (\mathbf{k} \ne \mathbf{k}'),
   $$
   and both probability ratios converge to $1$ **uniformly** over all $\mathbf{k} \ne \mathbf{k}'$ in $\Lambda_L^*$.

---

## 3. Proof of the Lower Bound ($f \ge -0.931598$)

Fix $R = 12/5 = 2.4$, $r_0 = 288/125 = 0.96 R = 2.304$, and $K = 40$. Consider any $M \ge 1$ large enough that $L = (2M/n)^{1/3} > 4R$.

### Step 3.1: Exact periodic Lieb–Narnhofer decomposition
Let $\sigma_R(\mathbf{x}) = \frac{3}{4\pi R^3}\mathbf{1}_{|\mathbf{x}|\le R}$ (periodized on $\mathbb{T}_L^3$). Since $L > 4R$, neither $\sigma_R$ nor $\sigma_R * \sigma_R$ wraps around the torus. Define $G_{L,R} := \sigma_R * \sigma_R * G_L$, whose Fourier coefficients are $\widehat{G_{L,R}}(0) = 0$ and $\widehat{G_{L,R}}(\mathbf{k}) = \frac{4\pi}{k^2}|\widehat{\sigma_R}(\mathbf{k})|^2$ ($\mathbf{k}\ne 0$). Hence
$$
\frac{1}{2}\sum_{i,j=1}^N G_{L,R}(\mathbf{r}_i - \mathbf{r}_j) = \frac{1}{2V}\sum_{\mathbf{k}\in\Lambda_L^*\setminus\{0\}} \frac{4\pi}{k^2}|\widehat{\sigma_R}(\mathbf{k})|^2\left|\sum_{j=1}^N e^{-i\mathbf{k}\cdot\mathbf{r}_j}\right|^2 \;\ge\; 0,
$$
where the sum converges absolutely since $|\widehat{\sigma_R}(\mathbf{k})| = O(k^{-2})$.

On $\mathbb{R}^3$, let $V_{\sigma_R*\sigma_R}(r)$ be the electrostatic potential of $\sigma_R * \sigma_R$ and define the ball-ball Coulomb deficit
$$
W_R(r) := \frac{1}{r} - V_{\sigma_R*\sigma_R}(r) = \frac{1}{r} - \frac{1}{R}\left(\frac{6}{5} - 2x^2 + \frac{3}{2}x^3 - \frac{1}{5}x^5\right) = \frac{(1 - x)^4(2x^2 + 8x + 5)}{10 R x}, \qquad x = \frac{r}{2R} \in (0, 1],
$$
with $W_R(r) \equiv 0$ for $r \ge 2R$. It is manifestly non-negative, strictly decreasing on $(0, 2R)$, $C^3$-smooth at $r = 2R$, and satisfies $-\Delta W_R = 4\pi(\delta_0 - \sigma_R * \sigma_R)$ on $\mathbb{R}^3$, with exact integral
$$
\int_{\mathbb{R}^3} W_R(|\mathbf{r}|)\,d^3r = \frac{16\pi R^2}{5}\int_0^1 x(1-x)^4(2x^2+8x+5)\,dx = \frac{4\pi R^2}{5}
$$
and $\lim_{r\to 0}(W_R(r) - 1/r) = -\frac{6}{5R}$.

Since $2R < L/2$, the torus periodization $\tilde{W}_R(\mathbf{r}) := W_R(d_L(\mathbf{r}, 0))$ (where $d_L$ is the minimum-image distance on $\mathbb{T}_L^3$) satisfies the exact same PDE $-\Delta \tilde{W}_R = 4\pi(\delta_0 - \sigma_R * \sigma_R)$ on $\mathbb{T}_L^3$ as $h := G_L - G_{L,R}$. By elliptic regularity on $\mathbb{T}_L^3$, $h - \tilde{W}_R$ is constant; integrating over $\mathbb{T}_L^3$ (using $\int G_L = \int G_{L,R} = 0$) gives $h(\mathbf{r}) = \tilde{W}_R(\mathbf{r}) - \frac{4\pi R^2}{5V}$. Substituting both $i \ne j$ and $i = j$ into $U_L$ yields the **exact** finite-volume identity
$$
U_L(\mathbf{X}, \mathbf{Y}) = \frac{1}{2}\sum_{i,j=1}^N G_{L,R}(\mathbf{r}_i - \mathbf{r}_j) + \sum_{1\le i < j \le N} \tilde{W}_R(\mathbf{r}_i - \mathbf{r}_j) - C(R) N,
$$
where the self-term $-\frac{N}{2}\cdot\frac{6}{5R}$ and the combined $i\ne j$ and $i=j$ background terms $-\frac{N(N-1)+N}{2V}\cdot\frac{4\pi R^2}{5} = -\frac{2\pi}{5}n R^2 N = -\frac{3R^2}{10 r_s^3}N$ give
$$
C(R) = \frac{3}{5R} + \frac{3 R^2}{10 r_s^3} = \frac{3}{12} + \frac{3 \cdot (12/5)^2}{80} = 0.466.
$$
Dropping $\frac{1}{2}\sum_{i,j} G_{L,R} \ge 0$, truncating $W_{R,K}(r) := \min(W_R(r), K) \le W_R(r)$ (so $\tilde{W}_{R,K}$ is bounded and continuous on $\mathbb{T}_L^3$), and dropping the spin-up pair sum $W_{R,K}^{\uparrow\uparrow}(\mathbf{X}) \ge 0$, we obtain the quadratic-form inequality
$$
H \;\ge\; T_\uparrow + T_\downarrow + W_{R,K}^{\downarrow\downarrow}(\mathbf{Y}) + W_{R,K}^{\uparrow\downarrow}(\mathbf{X}, \mathbf{Y}) - C(R) N.
$$

### Step 3.2: Trace-class Golden–Thompson inequality
By the min-max principle and the trace-class Golden–Thompson inequality $\operatorname{Tr}(e^{A+B}) \le \operatorname{Tr}(e^A e^B)$ (valid for self-adjoint $A = -\beta(T_\uparrow + T_\downarrow) \le 0$ with $e^A \in \mathcal{S}_1$ and bounded self-adjoint $B = -\beta(W_{R,K}^{\downarrow\downarrow} + W_{R,K}^{\uparrow\downarrow})$; see e.g. Simon, *Trace Ideals*, Theorem 9.2),
$$
\operatorname{Tr}_{\mathcal{H}_{M,M}}(e^{-\beta H}) \;\le\; e^{\beta C(R) N} \int_{\mathbb{T}_L^{3M}} p_\beta(\mathbf{Y}, \mathbf{Y})\,e^{-\beta W_{R,K}^{\downarrow\downarrow}(\mathbf{Y})}\,Z_M^\uparrow(\mathbf{Y})\,d\mathbf{Y},
$$
where $p_\beta(\mathbf{Y}, \mathbf{Y}) = \langle \mathbf{Y}|e^{-\beta T_\downarrow}|\mathbf{Y}\rangle_{\Lambda^M} \ge 0$ is the non-negative continuous diagonal heat kernel (since $e^{-\beta T_\downarrow} = (e^{-\beta T_\downarrow/2})^2 \ge 0$) satisfying $\int p_\beta(\mathbf{Y}, \mathbf{Y})\,d\mathbf{Y} = Z_M^{(0)}(\beta)$, and
$$
Z_M^\uparrow(\mathbf{Y}) = \operatorname{Tr}_{\Lambda^M L^2(\mathbb{T}_L^3)}\bigl(G^{\otimes M} w_{\mathbf{Y}}^{\otimes M}\bigr), \qquad G = e^{\frac{\beta}{2}\Delta}, \qquad w_{\mathbf{Y}}(\mathbf{x}) = \exp\!\left(-\beta\sum_{j=1}^M \tilde{W}_{R,K}(\mathbf{x} - \mathbf{y}_j)\right) \in [e^{-\beta M K}, 1].
$$

### Step 3.3: Fredholm determinant and Peierls–Jensen (Schur–Horn) bound
By cyclicity of the trace, $Z_M^\uparrow(\mathbf{Y}) = \operatorname{Tr}(\Lambda^M(A_{\mathbf{Y}}))$ where $A_{\mathbf{Y}} := G^{1/2} w_{\mathbf{Y}} G^{1/2}$ is positive, self-adjoint, and trace-class (since $G^{1/2}$ is Hilbert–Schmidt on $\mathbb{T}_L^3$ and $0 < w_{\mathbf{Y}} \le 1$ is bounded). For every $z > 0$, non-negativity of all exterior-power traces gives
$$
Z_M^\uparrow(\mathbf{Y}) \;\le\; z^{-M} \sum_{m=0}^\infty z^m \operatorname{Tr}\bigl(\Lambda^m(A_{\mathbf{Y}})\bigr) = z^{-M}\det(I + z A_{\mathbf{Y}}) = z^{-M}\exp\bigl(\operatorname{Tr}\ln(I + z A_{\mathbf{Y}})\bigr).
$$
Let $\{|\psi_r\rangle\}_{r\ge 1}$ be an orthonormal eigenbasis of $A_{\mathbf{Y}}$ with eigenvalues $\lambda_r \ge 0$, and let $\{|\mathbf{k}\rangle\}_{\mathbf{k}\in\Lambda_L^*}$ be the orthonormal plane-wave basis $V^{-1/2}e^{i\mathbf{k}\cdot\mathbf{x}}$. Since $u \mapsto \ln(1 + zu)$ is concave on $[0, \infty)$ with $\ln(1) = 0$, Jensen's inequality and Tonelli's theorem yield
$$
\operatorname{Tr}\ln(I + z A_{\mathbf{Y}}) = \sum_r \left(\sum_{\mathbf{k}} |\langle\mathbf{k}|\psi_r\rangle|^2\right)\ln(1 + z\lambda_r) \;\le\; \sum_{\mathbf{k}} \ln\!\left(1 + z\sum_r |\langle\mathbf{k}|\psi_r\rangle|^2\lambda_r\right) = \sum_{\mathbf{k}\in\Lambda_L^*} \ln\bigl(1 + z\langle\mathbf{k}|A_{\mathbf{Y}}|\mathbf{k}\rangle\bigr).
$$
Because $|e^{i\mathbf{k}\cdot\mathbf{x}}/\sqrt{V}|^2 = 1/V$, the diagonal entry factors identically:
$$
\langle\mathbf{k}|A_{\mathbf{Y}}|\mathbf{k}\rangle = e^{-\beta k^2/2}\,\overline{w}_{\mathbf{Y}}, \qquad \overline{w}_{\mathbf{Y}} := \frac{1}{V}\int_{\mathbb{T}_L^3} w_{\mathbf{Y}}(\mathbf{x})\,d\mathbf{x} \in [e^{-\beta M K}, 1].
$$
Choosing $z = z^*/\overline{w}_{\mathbf{Y}} > 0$ pointwise in $\mathbf{Y}$ (where $z^* = e^{\eta_F}$ is the fixed ideal-gas fugacity at $r_s = 2, \theta = 1$) gives
$$
Z_M^\uparrow(\mathbf{Y}) \;\le\; (\overline{w}_{\mathbf{Y}})^M (z^*)^{-M} \prod_{\mathbf{k}\in\Lambda_L^*} \bigl(1 + z^* e^{-\beta k^2/2}\bigr).
$$

### Step 3.4: Exact Bonferroni inequality and certified domination
Define $\phi(r) := \bigl(1 - e^{-\beta W_{R,K}(r)}\bigr)\mathbf{1}_{0 \le r \le r_0} \in [0, 1]$. By the elementary Bonferroni inequality $\prod_{j=1}^M (1 - a_j) \le 1 - \sum_j a_j + \sum_{i<j} a_i a_j$ (valid for all $a_j \in [0, 1]$ by immediate induction on $M$), for every $\mathbf{x} \in \mathbb{T}_L^3$:
$$
w_{\mathbf{Y}}(\mathbf{x}) \;\le\; \prod_{j=1}^M \bigl(1 - \phi(d_L(\mathbf{x}, \mathbf{y}_j))\bigr) \;\le\; 1 - \sum_{j=1}^M \phi(d_L(\mathbf{x}, \mathbf{y}_j)) + \sum_{1 \le i < j \le M} \phi(d_L(\mathbf{x}, \mathbf{y}_i))\phi(d_L(\mathbf{x}, \mathbf{y}_j)).
$$
Integrating over $\mathbf{x} \in \mathbb{T}_L^3$ and dividing by $V$ (using $L > 4R > 2r_0$, so neither $\phi$ nor $\phi*\phi$ wraps around) yields
$$
\overline{w}_{\mathbf{Y}} \;\le\; 1 - \mu_1 + S_2(\mathbf{Y}), \qquad \mu_1 := \frac{n}{2}\int_0^{r_0} 4\pi r^2\phi(r)\,dr, \qquad S_2(\mathbf{Y}) := \frac{1}{V}\sum_{1\le i < j \le M} (\phi * \phi)\bigl(d_L(\mathbf{y}_i, \mathbf{y}_j)\bigr).
$$
With certified $\mu_1 \in [0.24663778, 0.25040800] \subset (0, 1)$, applying $\ln(1 + u) \le u$ to $u = S_2(\mathbf{Y})/(1 - \mu_1) \ge 0$ gives
$$
M\ln\overline{w}_{\mathbf{Y}} - \beta W_{R,K}^{\downarrow\downarrow}(\mathbf{Y}) \;\le\; M\ln(1 - \mu_1) + \sum_{1\le i < j \le M}\left[\frac{n}{2(1-\mu_1)}(\phi*\phi)\bigl(d_L(\mathbf{y}_i, \mathbf{y}_j)\bigr) - \beta W_{R,K}\bigl(d_L(\mathbf{y}_i, \mathbf{y}_j)\bigr)\right].
$$
Since $\phi$ is non-increasing and supported on $[0, r_0]$, replacing $\phi$ by its upper step function $\bar{\phi}(r) = \phi(s_j)$ on $M_{\text{sh}} = 180$ uniform shells $[s_j, s_{j+1})$ gives a pointwise upper bound $\phi * \phi \le \bar{\phi} * \bar{\phi}$. By the layer-cake representation, $\bar{\phi} * \bar{\phi}$ is a non-negative combination of ball-overlap volumes and is therefore non-increasing in $r$, while $W_{R,K}(r)$ is non-increasing in $r$. Thus on every cell $[a, b] \subset [0, 2r_0]$,
$$
\sup_{r\in[a,b]} \frac{n}{2\beta(1-\mu_1)}\frac{(\phi*\phi)(r)}{W_{R,K}(r)} \;\le\; \frac{n}{2\beta(1-\mu_1)}\frac{(\bar{\phi}*\bar{\phi})(a)}{W_{R,K}(b)}.
$$
`run.py` certifies rigorously in outward-rounded interval arithmetic that this upper bound is at most $0.999319 < 1$ on every cell of a $192$-cell partition covering $[0, 2r_0]$ completely. Hence every term in the sum over $i < j$ is $\le 0$, so $(\overline{w}_{\mathbf{Y}})^M e^{-\beta W_{R,K}^{\downarrow\downarrow}(\mathbf{Y})} \le (1 - \mu_1)^M$ for all $\mathbf{Y} \in \mathbb{T}_L^{3M}$.

### Step 3.5: Thermodynamic limit
Integrating over $\mathbf{Y}$, taking $-\frac{1}{\beta N}\ln(\cdot)$ ($N = 2M$), and letting $M, L \to \infty$ using the equivalence lemma of Section 2 gives
$$
f \;\ge\; f_0(n, T) - C(R) - \frac{1}{2\beta}\ln(1 - \mu_1).
$$
With certified $f_0 \ge -0.53079136$, $C(R) \le 0.46600001$, and $-\frac{1}{2\beta}\ln(1 - \mu_1) \ge 0.06519418$, we obtain
$$
f \;\ge\; -0.931598.
$$

---

## 4. Proof of the Upper Bound ($f \le -0.620460$)

Fix $\alpha = 11/10$ (effective temperature $\theta_{\mathrm{eff}} = 10/11$) and choose the one-body trial Hamiltonian $H_0 = \alpha T = \alpha(T_\uparrow + T_\downarrow)$ on $\mathcal{H}_{M,M}$.

### Step 4.1: Gibbs–Bogoliubov–Peierls inequality and exact Slater expectation
For every $M \ge 1$ and $L = (2M/n)^{1/3}$, let $\rho_0 = e^{-\beta H_0} / \operatorname{Tr}_{\mathcal{H}_{M,M}}(e^{-\beta H_0})$ be the canonical Gibbs state of $H_0$. By the Gibbs–Bogoliubov–Peierls inequality,
$$
F_N \;\le\; F_0^{\mathrm{can}}(N, V; \alpha\beta) + \langle H - H_0 \rangle_0^{\mathrm{can}} = F_0^{\mathrm{can}}(N, V; \alpha\beta) + (1 - \alpha)\langle T \rangle_0^{\mathrm{can}} + \langle U_L \rangle_0^{\mathrm{can}}.
$$
Since $\rho_0$ is diagonal in the plane-wave Slater basis $|\Phi\rangle = \prod_{\mathbf{k},\sigma}(c_{\mathbf{k},\sigma}^\dagger)^{N_{\mathbf{k},\sigma}}|0\rangle$, we evaluate $\langle \Phi | U_L | \Phi \rangle$ exactly for every Slater determinant $|\Phi\rangle$. Writing $\rho_{\mathbf{q}} = \sum_{\mathbf{k},\sigma} c_{\mathbf{k}+\mathbf{q},\sigma}^\dagger c_{\mathbf{k},\sigma}$ for $\mathbf{q}\in\Lambda_L^*\setminus\{0\}$, the exact Ewald identity is
$$
U_L = \frac{1}{2V}\sum_{\mathbf{q}\in\Lambda_L^*\setminus\{0\}} \frac{4\pi}{q^2}\bigl(\rho_{\mathbf{q}}\rho_{-\mathbf{q}} - N\bigr) + \frac{N}{2}\xi_L,
$$
where the $\mathbf{q} = 0$ Hartree term is cancelled identically by the neutralizing uniform background, and the $-N$ term removes self-interaction (leaving only the Madelung constant $\frac{N}{2}\xi_L = O(N^{2/3})$). For any Slater determinant $|\Phi\rangle$ and any $\mathbf{q} \ne 0$:
$$
\langle\Phi|\rho_{\mathbf{q}}\rho_{-\mathbf{q}}|\Phi\rangle = \sum_{\mathbf{k},\sigma} N_{\mathbf{k}+\mathbf{q},\sigma}(1 - N_{\mathbf{k},\sigma}) = N - \sum_{\mathbf{k},\sigma} N_{\mathbf{k}+\mathbf{q},\sigma} N_{\mathbf{k},\sigma}.
$$
Hence, with zero Wick-theorem approximation at finite $N$,
$$
\frac{\langle U_L \rangle_0^{\mathrm{can}}}{N} = \frac{\xi_L}{2} - \frac{1}{NV}\sum_{\mathbf{k}\ne\mathbf{k}'\in\Lambda_L^*} \frac{4\pi}{|\mathbf{k}-\mathbf{k}'|^2}\,\mathbb{E}^{\mathrm{can}}[N_{\mathbf{k},\uparrow} N_{\mathbf{k}',\uparrow}].
$$

### Step 4.2: Thermodynamic limit
By Section 2, as $M, L \to \infty$ at fixed $n = 2M/V$:
- $\frac{1}{N} F_0^{\mathrm{can}}(N, V; \alpha\beta) \to \alpha f_0(n, T/\alpha)$,
- $\frac{1}{N}\langle T \rangle_0^{\mathrm{can}} \to t_0(n, T/\alpha)$ (since $p_L(\mathbf{k}) \to p_\alpha(\mathbf{k}) = (e^{\alpha\beta k^2/2 - \eta^*}+1)^{-1}$ uniformly with exponential tail decay $e^{-\alpha\beta k^2/2}$),
- $\xi_L / 2 = O(L^{-1}) \to 0$,
- For any fixed cutoffs $0 < \delta < K < \infty$, dropping all non-negative terms outside $\mathcal{A}_{\delta,K} = \{(\mathbf{k},\mathbf{k}'): |\mathbf{k}|, |\mathbf{k}'| \le K,\; |\mathbf{k}-\mathbf{k}'| \ge \delta\}$ gives a valid upper bound; on $\mathcal{A}_{\delta,K}$, the kernel $4\pi/|\mathbf{k}-\mathbf{k}'|^2$ is bounded and continuous and $\mathbb{E}^{\mathrm{can}}[N_{\mathbf{k},\uparrow} N_{\mathbf{k}',\uparrow}] / (p_L(\mathbf{k}) p_L(\mathbf{k}')) \to 1$ uniformly by Section 2(6). Letting $\delta \to 0^+$ and $K \to \infty$ by monotone convergence yields
$$
\limsup_{N,V\to\infty} \frac{\langle U_L \rangle_0^{\mathrm{can}}}{N} \;\le\; -\frac{1}{n}\iint_{\mathbb{R}^3\times\mathbb{R}^3} \frac{d^3k\,d^3k'}{(2\pi)^6}\,\frac{4\pi}{|\mathbf{k}-\mathbf{k}'|^2}\,p_\alpha(k) p_\alpha(k').
$$
Performing the angular integral $\frac{1}{2}\int_{-1}^1 (k^2 + k'^2 - 2kk'\mu)^{-1}\,d\mu = \frac{1}{2kk'}\ln\left|\frac{k+k'}{k-k'}\right|$ and setting $q = k/k_F$ gives
$$
f \;\le\; E_F\left[\eta^* + \frac{9}{4}\alpha^{-3/2}\left(\frac{1}{\alpha} - \frac{5}{3}\right) J(\eta^*)\right] - \frac{3 k_F}{2\pi} I_x,
$$
where
$$
I_x := \int_0^\infty\int_0^\infty q q'\,n_\alpha(q) n_\alpha(q')\ln\left|\frac{q+q'}{q-q'}\right|\,dq\,dq', \qquad n_\alpha(q) = \frac{1}{e^{\alpha q^2 - \eta^*} + 1}.
$$

### Step 4.3: Singularity-free integration by parts and certified lower bound on $I_x$
Define the elementary closed-form antiderivatives
$$
H_s(p) := \int_0^p t\ln\left|\frac{s+t}{s-t}\right|\,dt = \frac{1}{2}\left((p^2 - s^2)\ln\left|\frac{s+p}{s-p}\right| + 2sp\right),
$$
$$
\Phi(q, p) := \int_0^q\int_0^p st\ln\left|\frac{s+t}{s-t}\right|\,ds\,dt = \frac{1}{4}qp(q^2 + p^2) - \frac{1}{8}(q^2 - p^2)^2\ln\left|\frac{q+p}{q-p}\right|,
$$
with $H_s(s) = s^2$, $\Phi(q, q) = q^4/2$, $\partial_q \Phi(q, p) = q H_q(p) \ge 0$, and $\partial_q\partial_p \Phi(q, p) = qp\ln\left|\frac{q+p}{q-p}\right| \ge 0$. Integrating by parts in both variables and truncating to $[0, Q]^2$ ($Q = 5$, dropping strictly positive tail terms) gives
$$
I_x = \int_0^\infty\int_0^\infty (-n_\alpha'(q))(-n_\alpha'(p))\,\Phi(q, p)\,dq\,dp \;\ge\; \int_0^Q\int_0^Q (-n_\alpha'(q))(-n_\alpha'(p))\,\Phi(q, p)\,dq\,dp.
$$
On each cell $[q_i, q_{i+1}] \times [q_j, q_{j+1}]$ of a $250 \times 250$ grid over $[0, 5]^2$, using $\partial_q\partial_p\Phi \ge 0$ gives
$$
\Phi(q, p) - \Phi(q_i, q_j) \;\ge\; \int_{q_i}^q \Phi_q(s, q_j)\,ds + \int_{q_j}^p \Phi_p(q_i, t)\,dt.
$$
For fixed $p > 0$, $\partial_s H_s(p) = 2p - s\ln\left|\frac{s+p}{s-p}\right| = p\bigl(2 - u\ln\left|\frac{1+u}{1-u}\right|\bigr)$ ($u = s/p$) changes sign strictly once from $+$ to $-$ on $(0, \infty)$ (since $u\ln\frac{1+u}{1-u}$ increases strictly from $0$ to $+\infty$ on $(0,1)$ and exceeds $2$ on $(1,\infty)$). Hence $s \mapsto H_s(p)$ is unimodal and attains its minimum on $[q_i, q_{i+1}]$ at an endpoint: $\min_{s\in[q_i,q_{i+1}]} \Phi_q(s, q_j) \ge q_i \min(H_{q_i}(q_j), H_{q_{i+1}}(q_j))$. Similarly, for fixed $a < b$, $\eta \mapsto (e^{a-\eta}+1)^{-1} - (e^{b-\eta}+1)^{-1}$ is strictly unimodal with unique maximum at $\eta = (a+b)/2$, so its minimum over $\eta^* \in [\eta_-, \eta_+]$ is attained at an endpoint $\eta_\pm$.

Combining these exact bounds in outward-rounded interval arithmetic yields:
- $\eta^* \in [0.16136111, 0.16155377]$,
- One-body contribution $\alpha f_0(n, T/\alpha) + (1 - \alpha) t_0(n, T/\alpha) \le -0.52770580$,
- Exchange integral $I_x \ge 0.20244916$, hence $f_x \le -0.09275518$,
- Total upper bound $f \le -0.620460$.

---

## 5. Verification

Run the submission directly in isolated mode (pure Python stdlib, ~34 s, peak RSS < 30 MB):
```sh
python3 -I run.py
```
Last line of stdout:
```json
{"interval": ["-0.931598", "-0.620460"]}
```
Every step was also cross-checked independently in `work/verify_independent.py` using 60-digit `decimal.Decimal` outward-rounded arithmetic, direct exact ball-overlap volume sums $V_{\mathrm{ov}}(r; s, t)$, direct 2D cell log-kernel quadrature $G(u) = \frac{u^2}{2}(\ln u - \frac{3}{2})$, and 5 negative controls (invalid $r_0 \to R$, invalid large $R$, omitted $-C(R)$, sign-flipped $\Phi$, and unoptimized $\alpha = 1$).
