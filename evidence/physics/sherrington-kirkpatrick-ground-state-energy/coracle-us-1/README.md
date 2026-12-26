# Certified Two-Sided Enclosure of the Sherrington–Kirkpatrick Ground-State Energy Density (Parisi Constant)

## Result

We prove and computer-certify the two-sided rational enclosure
$$P_* \in \left[\frac{76241721}{100000000},\;\frac{19079301}{25000000}\right] = [0.76241721,\; 0.76317204]$$
of width **$0.00075483 < 10^{-3}$** around the numerical value $P_* \approx 0.7631667265$.

The interval is produced by `submission/run.py` using only the Python standard library plus `mpmath==1.3.0` (with zero uncertified floating-point arithmetic and zero libm trust; `numpy` is not even imported by `run.py`). Every step of the proof below is checked rigorously inside `run.py` and independently cross-checked by `work/verify_independent.py`.

---

## 1. Setup and Convex-Duality Lower-Bound Theorem

Let $\mathcal{U}$ be the convex cone of nonnegative, nondecreasing, right-continuous functions $\gamma : [0, 1) \to [0, \infty)$ with $\int_0^1 \gamma(t)\,dt < \infty$. By Auffinger and Chen (*Ann. Probab.* **45**, 4617–4631, 2017; arXiv:1606.05335), the thermodynamic limit of the Sherrington–Kirkpatrick ground-state energy density (in the maximisation convention $H_N(\sigma) = N^{-1/2}\sum_{i<j} g_{ij}\sigma_i\sigma_j$) is
$$P_* = \inf_{\tilde\gamma \in \mathcal{U}} \mathcal{P}(\tilde\gamma), \qquad \mathcal{P}(\tilde\gamma) = \Phi_{\tilde\gamma}(0, 0) - \frac{1}{2}\int_0^1 t\,\tilde\gamma(t)\,dt,$$
where $\Phi_\gamma(t, x)$ solves the backward zero-temperature Parisi PDE
$$\partial_t \Phi_\gamma + \frac{1}{2}\partial_{xx}\Phi_\gamma + \frac{1}{2}\gamma(t)(\partial_x \Phi_\gamma)^2 = 0, \qquad \Phi_\gamma(1, x) = |x|.$$
For any $\gamma \in \mathcal{U}$, let $X_t$ denote the associated Parisi SDE
$$dX_t = \gamma(t)\,\partial_x \Phi_\gamma(t, X_t)\,dt + dB_t, \qquad X_0 = 0,$$
with density $p_\gamma(t, x)$ for $t \in (0, 1)$, and define
$$\phi_\gamma(t) := \frac{1}{2}\!\left(\mathbb{E}\big[(\partial_x\Phi_\gamma(t, X_t))^2\big] - t\right), \qquad g_\gamma(t) := \int_t^1 \phi_\gamma(s)\,ds.$$

### Theorem 1 (Certified Lower Bound via First-Order Convex Duality)
*Let $\gamma \in \mathcal{U}$. If $g_\gamma(t) \ge 0$ for all $t \in [0, 1]$, then*
$$P_* \ge \mathcal{P}(\gamma) - \int_0^1 \gamma(t)\,\phi_\gamma(t)\,dt = \Phi_\gamma(0, 0) - \frac{1}{2}\int_0^1 \gamma(t)\,\mathbb{E}\big[(\partial_x\Phi_\gamma(t, X_t))^2\big]\,dt.$$
*Moreover, for any $t_M \in (0, 1)$,*
$$P_* \ge 2\,\Phi_\gamma(0, 0) - \mathbb{E}\big[\Phi_\gamma(t_M, X_{t_M})\big] - \frac{1}{2}\int_{t_M}^1 \gamma(t)\,dt.$$

**Proof.**
1. By Auffinger and Chen (*Commun. Math. Phys.* **335**, 1143–1154, 2015; *Ann. Probab.* **45**, 4617–4631, 2017), $\mathcal{P}$ is convex on $\mathcal{U}$. For any $\tilde\gamma \in \mathcal{U}$ and $h = \tilde\gamma - \gamma \in L^1([0,1])$, differentiating the Parisi PDE along $\gamma_\lambda = (1-\lambda)\gamma + \lambda\tilde\gamma$ yields the linear PDE for $\Psi_\lambda = \partial_\lambda \Phi_{\gamma_\lambda}$:
   $$\partial_t \Psi_\lambda + \frac{1}{2}\partial_{xx}\Psi_\lambda + \gamma_\lambda \partial_x\Phi_{\gamma_\lambda}\,\partial_x\Psi_\lambda + \frac{1}{2}h(t)(\partial_x\Phi_{\gamma_\lambda})^2 = 0, \qquad \Psi_\lambda(1, x) = 0.$$
   By Feynman–Kac along the SDE $X^\lambda$ driven by $\gamma_\lambda$,
   $$\Psi_\lambda(0, 0) = \frac{1}{2}\int_0^1 h(t)\,\mathbb{E}\big[(\partial_x\Phi_{\gamma_\lambda}(t, X_t^\lambda))^2\big]\,dt.$$
   Since $|\partial_x\Phi_{\gamma_\lambda}| \le 1$ uniformly and $h \in L^1([0,1])$, dominated convergence as $\lambda \to 0^+$ (combined with convexity of $\mathcal{P}$) gives
   $$\mathcal{P}(\tilde\gamma) \ge \mathcal{P}(\gamma) + \int_0^1 (\tilde\gamma(t) - \gamma(t))\,\phi_\gamma(t)\,dt.$$
   (Equivalently, one may restrict the infimum to bounded step functions $\tilde\gamma \in \mathcal{U}$ since $\mathcal{P}$ is $\frac{1}{2}$-Lipschitz in $L^1([0,1])$ and truncations $\min(\tilde\gamma, K)$ converge in $L^1$.)

2. Since $|\partial_x\Phi_\gamma| \le 1$, we have $|\phi_\gamma(t)| \le \frac{1}{2}$, so $\tilde\gamma\phi_\gamma \in L^1([0,1])$. Writing $\tilde\gamma(t) = \tilde\gamma(0) + \int_{(0,t]} d\tilde\gamma(u)$ (a nonnegative Radon measure since $\tilde\gamma$ is nondecreasing and right-continuous) and applying Fubini's theorem yields
   $$\int_0^1 \tilde\gamma(t)\,\phi_\gamma(t)\,dt = \tilde\gamma(0)\,g_\gamma(0) + \int_{(0,1)} g_\gamma(u)\,d\tilde\gamma(u) \ge 0$$
   whenever $g_\gamma(u) \ge 0$ for all $u \in [0, 1]$. Thus
   $$\mathcal{P}(\tilde\gamma) \ge \mathcal{P}(\gamma) - \int_0^1 \gamma(t)\,\phi_\gamma(t)\,dt = \Phi_\gamma(0, 0) - \frac{1}{2}\int_0^1 \gamma(t)\,\mathbb{E}\big[(\partial_x\Phi_\gamma(t, X_t))^2\big]\,dt.$$

3. Applying Itô's formula to $\Phi_\gamma(t, X_t)$ on $[0, t_M]$ gives
   $$d\Phi_\gamma(t, X_t) = \left(\partial_t\Phi_\gamma + \frac{1}{2}\partial_{xx}\Phi_\gamma + \gamma(\partial_x\Phi_\gamma)^2\right)dt + \partial_x\Phi_\gamma\,dB_t = \frac{1}{2}\gamma(\partial_x\Phi_\gamma)^2\,dt + \partial_x\Phi_\gamma\,dB_t.$$
   Because $|\partial_x\Phi_\gamma| \le 1$, the stochastic integral is a square-integrable martingale with mean zero, so
   $$\frac{1}{2}\int_0^{t_M} \gamma(t)\,\mathbb{E}\big[(\partial_x\Phi_\gamma(t, X_t))^2\big]\,dt = \mathbb{E}\big[\Phi_\gamma(t_M, X_{t_M})\big] - \Phi_\gamma(0, 0). \tag{1}$$
   Using $(\partial_x\Phi_\gamma)^2 \le 1$ on $[t_M, 1)$ completes the proof. $\square$

---

## 2. Explicit Trial Function $\gamma \in \mathcal{U}$

We fix exact rationals $\epsilon = \frac{1}{200} = 0.005$, $t_M = 1 - \epsilon = 0.995$, $A = \frac{65}{100} = 0.65$, and $M = 32$. The trial function $\gamma$ is:
- piecewise constant on $0 = t_0 < t_1 < \dots < t_{32} = 0.995$ with exact 6-decimal rational values $0 < \gamma_0 \le \gamma_1 \le \dots \le \gamma_{31} = 8.224687 < A/\sqrt{\epsilon} \approx 9.192388$ (embedded verbatim in `run.py` as `T_GRID_STR`, `GAMMA_STR`), and
- given by the exact self-similar tail $\gamma(t) = A / \sqrt{1 - t}$ on $[t_M, 1)$.

Notice $\gamma$ is nonnegative, nondecreasing, right-continuous, and $\int_{t_M}^1 \gamma(t)\,dt = 2A\sqrt{\epsilon} < \infty$, so $\gamma \in \mathcal{U}$. Its exact penalty is
$$\frac{1}{2}\int_0^1 t\,\gamma(t)\,dt = \frac{1}{4}\sum_{k=0}^{M-1}\gamma_k(t_{k+1}^2 - t_k^2) + A\!\left(\sqrt{\epsilon} - \frac{1}{3}\epsilon^{3/2}\right).$$

---

## 3. Exact Self-Similar Tail ODEs on $[1 - \epsilon, 1)$

On $[1 - \epsilon, 1)$, write $s = 1 - t \in (0, \epsilon]$ and $y = x / \sqrt{s}$.

### 3.1 Exact Similarity Solution of the Backward Parisi PDE

Let $F_A : \mathbb{R} \to \mathbb{R}$ be the unique even solution of the ODE
$$F_A''(y) + y F_A'(y) - F_A(y) + A(F_A'(y))^2 = 0, \qquad F_A'(0) = 0, \quad \lim_{y\to\infty} F_A'(y) = 1.$$
Setting $v_A = F_A'$ and $w_A = v_A'$, we have $F_A(0) = w_A(0) =: c_*$ and
$$v_A' = w_A, \qquad w_A' = -(y + 2 A v_A)\,w_A, \qquad w_A(y) = c_*\exp\!\left(-\frac{y^2}{2} - 2A\int_0^y v_A(u)\,du\right).$$
Direct substitution shows that $\Phi(1-s, x) = \sqrt{s}\,F_A(x/\sqrt{s})$ solves the zero-temperature Parisi PDE exactly on $[1-\epsilon, 1) \times \mathbb{R}$. Since $F_A(y) = y v_A(y) + w_A(y) + A v_A(y)^2 \sim |y| + A$ as $|y| \to \infty$, we have $\lim_{s\to 0^+} \Phi(1-s, x) = |x|$ uniformly on $\mathbb{R}$.

**Uniqueness and strict monotonicity in $c = w(0)$.**
For the initial-value problem with $F_c(0) = c, F_c'(0) = 0$, the derivative $W = \partial_c F_c$ solves $W'' + (y + 2Av_c)W' - W = 0$ with $W(0) = 1, W'(0) = 0$. Hence $W''(0) = 1 > 0$, so $W' > 0$ and $W > 1$ for all $y > 0$ (at a hypothetical first positive zero $y_1$ of $W'$, $W''(y_1) = W(y_1) > 1 > 0$, contradiction). Thus $v_c(y)$ is strictly increasing in $c$ for every $y > 0$, and $F_A$ is unique.

**Analytic tail bounds for $y \ge Y$ ($Y = 7$).**
Because $v_A'' = -(y + 2Av_A)v_A' < 0$, $w_A$ is strictly decreasing and positive. For any $c > 0$ with $v_c(Y) \in (0, 1]$ and $w_c(Y) > 0$, while $v_c \le 1$ we have
$$w_c(u) \le w_c(Y)\exp\!\left(-\frac{u^2 - Y^2}{2} - 2A v_c(Y)(u - Y)\right) \implies v_c(\infty) - v_c(Y) \le \frac{w_c(Y)}{Y + 2A v_c(Y)}.$$
Thus certifying $v_{c_{\mathrm{lo}}}(Y) + \frac{w_{c_{\mathrm{lo}}}(Y)}{Y + 2A v_{c_{\mathrm{lo}}}(Y)} < 1$ and $v_{c_{\mathrm{hi}}}(Y) > 1$ rigorously brackets $c_* \in [c_{\mathrm{lo}}, c_{\mathrm{hi}}]$. Moreover, for all $y \ge Y$:
$$|F_A(y) - (y + A)| = \big|w_A(y) - y(1 - v_A(y)) - A(1 - v_A(y)^2)\big| \le 2 w_A(Y) + 2A\delta_Y,$$
where $\delta_Y = \max\big(1 - v_A^{\mathrm{lo}}(Y),\; \frac{w_A^{\mathrm{hi}}(Y)}{Y + 2A v_A^{\mathrm{lo}}(Y)}\big)$.

In `run.py`, `certify_tail_odes` integrates on $[0, 7]$ in `mpmath.iv` (`dps = 50`) using 140 degree-18 Taylor steps with verified Picard–Lindelöf remainder enclosures and the exact multiplicative identity $w(y) = c\exp(-y^2/2 - 2A(F(y)-c))$, yielding
$$c_* \in [1.199940498446,\; 1.199940498448], \qquad w_A(7) \le 6.27 \times 10^{-15}, \qquad |F_A(y) - (y + A)| \le 3.43 \times 10^{-12}\; (\forall y \ge 7).$$

### 3.2 Stationary Fokker–Planck Supersolution and Riccati Tail Barrier

Set $\tau = -\log s \ge \tau_0 = -\log\epsilon$ and $q(\tau, y) := s^{-1/2} p(1 - s, \sqrt{s}\,y)$. From the forward Fokker–Planck equation $\partial_t p = \frac{1}{2}\partial_{xx} p - \partial_x(\gamma\Phi_x p)$, $q$ satisfies
$$\partial_\tau q = \frac{1}{2}q_{yy} - \left(A v_A(y) + \frac{y}{2}\right)q_y + \left(\frac{1}{2} - A v_A'(y)\right)q. \tag{2}$$
Let $q_A$ be the even stationary solution of (2) with $q_A(0) = 1, q_A'(0) = 0$:
$$q_A'' - (2A v_A + y)q_A' + (1 - 2A v_A')q_A = 0.$$
Notice that for $A > A_c \approx 0.6409395$, $q_A$ is strictly positive on $\mathbb{R}$ and grows super-exponentially as $|y| \to \infty$.

**Riccati Barrier Lemma.**
Let $r(y) = q_A'(y)/q_A(y)$, which solves $r' = -r^2 + (2Av_A + y)r - (1 - 2Av_A')$. Suppose $q_A > 0$ on $[0, Y]$, $2A w_A(Y) < \frac{1}{2}$, and $\frac{Y}{2} \le r(Y) \le Y + 2A$ (with $Y \ge 7$). Then for all $y \ge Y$:
1. Lower barrier $b(y) = \frac{y}{2}$: RHS $= -\frac{y^2}{4} + \frac{y^2}{2} + Av_A y - (1 - 2Av_A') \ge \frac{y^2}{4} - 1 \ge 11.25 > \frac{1}{2} = b'(y)$, so $r(y) \ge \frac{y}{2}$ and $q_A(y) \ge q_A(Y)\exp\!\big(\frac{y^2 - Y^2}{4}\big)$.
2. Upper barrier $B(y) = y + 2A$: RHS $= -2A(1 - v_A)(y + 2A) - (1 - 2Av_A') \le -\frac{1}{2} < 1 = B'(y)$, so $r(y) \le y + 2A$ and $q_A(y) \le q_A(Y)\exp\!\big(\frac{y^2 - Y^2}{2} + 2A(y - Y)\big)$.
3. Tail integral bound: since $v_A(Y) > \frac{1}{2}$,
   $$2\int_Y^\infty w_A(y)^2 q_A(y)\,dy \le 2 w_A(Y)^2 q_A(Y)\int_Y^\infty e^{-Y(y - Y)}\,dy = \frac{2 w_A(Y)^2 q_A(Y)}{Y}.$$

`certify_tail_odes` rigorously verifies all hypotheses at $Y = 7$ ($q_A \ge 1.0$, $r(7) \approx 8.0473 \in [3.5, 8.30]$) and encloses
$$I_A := \int_{-\infty}^\infty (v_A'(y))^2 q_A(y)\,dy \in [1.7470317660,\; 1.7470317660].$$

### 3.3 Parabolic Maximum Principle on $[1 - \epsilon, 1)$

**Theorem 2.** *If $C > 0$ satisfies $p(1 - \epsilon, x) \le C\sqrt{\epsilon}\,q_A(x/\sqrt{\epsilon})$ for all $x \in \mathbb{R}$ and $C I_A < 1$, then $\phi_\gamma(t) \ge 0$ for all $t \in [1 - \epsilon, 1)$.*

**Proof.**
Let $w(\tau, y) = C q_A(y) - q(\tau, y)$ and $\tilde w(\tau, y) = e^{-\tau} w(\tau, y)$. Then $\tilde w$ solves
$$\partial_\tau \tilde w = \frac{1}{2}\tilde w_{yy} - \left(Av_A + \frac{y}{2}\right)\tilde w_y + \left(-\frac{1}{2} - Av_A'\right)\tilde w,$$
whose zeroth-order coefficient satisfies $-\frac{1}{2} - Av_A' \le -\frac{1}{2} < 0$ everywhere. On any finite time interval $[\tau_0, T]$, $\gamma$ is bounded above by $A e^{T/2}$, so the universal transition-density bound (Section 5) implies $q(\tau, y)$ is uniformly bounded, while $C q_A(y) \ge C q_A(Y)\exp((y^2 - Y^2)/4) \to +\infty$ as $|y| \to \infty$. Since $\tilde w(\tau_0, y) \ge 0$ for all $y \in \mathbb{R}$, the maximum principle yields $\tilde w(\tau, y) \ge 0$ on $[\tau_0, T] \times \mathbb{R}$ for every $T > \tau_0$. Hence $q(\tau, y) \le C q_A(y)$ for all $\tau \ge \tau_0, y \in \mathbb{R}$.

Therefore, for every $s = 1 - t \in (0, \epsilon]$,
$$\mathbb{E}\big[\Phi_{xx}(1 - s, X_{1-s})^2\big] = \int_{-\infty}^\infty (v_A'(y))^2 q(-\log s, y)\,dy \le C I_A < 1.$$
By Itô's formula, $d\Phi_x(t, X_t) = \Phi_{xx}(t, X_t)\,dB_t$, so for any $0 < \delta < s$:
$$\mathbb{E}\big[\Phi_x(1 - \delta, X_{1-\delta})^2\big] - \mathbb{E}\big[\Phi_x(1 - s, X_{1-s})^2\big] = \int_{1-s}^{1-\delta} \mathbb{E}\big[\Phi_{xx}(u, X_u)^2\big]\,du \le s - \delta.$$
For any fixed $R > Y$, $\mathbb{E}[1 - v_A(X_{1-\delta}/\sqrt{\delta})^2] \le C\delta\int_{-R}^R (1 - v_A(y)^2)q_A(y)\,dy + (1 - v_A(R)^2)$; letting $\delta \to 0^+$ and then $R \to \infty$ gives $\lim_{\delta\to 0^+}\mathbb{E}[\Phi_x(1-\delta, X_{1-\delta})^2] = 1$. Hence $\mathbb{E}[\Phi_x(t, X_t)^2] \ge t$ and $\phi_\gamma(t) \ge 0$ for all $t \in [1 - \epsilon, 1)$. $\square$

---

## 4. Exact Cole–Hopf & Doob $h$-Transform Engine (Zero Discretization Error)

On each constant-$\gamma$ interval $[t_a, t_b] \subseteq [t_k, t_{k+1}]$ with $\sigma = \sqrt{t_b - t_a}$ and $\gamma \equiv \gamma_k$:
1. **Backward Cole–Hopf:** $\Phi(t_a, x) = \gamma_k^{-1}\log I(x)$, where $I(x) = \int_{\mathbb{R}} \mathcal{G}_\sigma(y - x)\,e^{\gamma_k \Phi(t_b, y)}\,dy$.
2. **Forward Doob $h$-transform (Girsanov):**
   $$p(t_b, y) = e^{\gamma_k \Phi(t_b, y)}\,J(y), \qquad J(y) = \int_{\mathbb{R}} \mathcal{G}_\sigma(x - y)\,p(t_a, x)\,e^{-\gamma_k \Phi(t_a, x)}\,dx.$$
   At $t_a = 0$, $p(0, x) = \delta_0(x)$ gives the closed form $p(t_b, y) = e^{\gamma_0(\Phi(t_b, y) - \Phi(0,0))}\,\mathcal{G}_{\sqrt{t_b}}(y)$.

### Lemma 1 (Cauchy Entire-Function Bound)
*For any nonnegative measurable function $w$ such that $F(x) = \int_{\mathbb{R}} \mathcal{G}_\sigma(y - x)\,w(y)\,dy < \infty$ for all $x \in \mathbb{R}$, $F$ extends to an entire function on $\mathbb{C}$ satisfying $|F(x + ir)| \le e^{r^2/(2\sigma^2)} F(x)$. By Cauchy's integral formula on $|z - x| = \sigma\sqrt{n}$,*
$$\frac{|F^{(n)}(x)|}{n!\,F(x)} \le \left(\frac{e}{n}\right)^{n/2}\sigma^{-n} \qquad (\forall x \in \mathbb{R},\; n \ge 1).$$
*Thus on any panel $[x_c - h, x_c + h]$ with $\rho := \frac{h\sqrt{e}}{\sigma\sqrt{D+1}} < 1$, the degree-$D$ Taylor remainder satisfies $|R_D(x)| \le F(x_c)\frac{\rho^{D+1}}{1-\rho}$ and $|\frac{d}{du}R_D(x_c+hu)| \le F(x_c)\!\left(\frac{(D+1)\rho^{D+1}}{1-\rho} + \frac{\rho^{D+2}}{(1-\rho)^2}\right)$.*

This single 3-line bound applies identically to both $I$ and $J$, requires **zero** a priori bounds on $\Phi_{xx}, \Phi_{xxx}, \Phi_{xxxx}$, and guarantees interval precision $\sim 10^{-10}$ per step.

### Cancellation-Free $u$-Direct Integration
On each source panel $[c - h, c + h]$, substituting $u = (y - c)/h \in [-1, 1]$ and $z(u) = z_0 + b u$ ($z_0 = (c - x)/\sigma$, $b = h/\sigma$) expresses every derivative coefficient as
$$\frac{1}{n!}\frac{d^n}{dx^n}\int_{c-h}^{c+h} \mathcal{G}_\sigma(y - x)\,e^{\mathrm{sh}+a_1 u}P(u)\,dy = \frac{h}{n!\,\sigma^{n+1}}\,\varphi(z_0)\,e^{\mathrm{sh}}\int_{-1}^1 e^{(a_1 - z_0 b)u - \frac{1}{2}b^2 u^2}\,P(u)\,\mathrm{He}_n(z_0 + bu)\,du.$$
Expanding the exponential in $u \in [-1, 1]$ (with adaptive subdivision so $|a_1 - z_0 b| \le 1.2$) and integrating termwise via $\int_{-1}^1 u^k\,du = \frac{2}{k+1}$ (even $k$) or $0$ (odd $k$) avoids all `erfc` calls and all coordinate-shift cancellation.

### Certified Spatial Tails
- **Parisi potential tail:** Let $\Delta(t, x) = \Phi_\gamma(t, x) - (x + c(t))$ where $c(t) = \frac{1}{2}\int_t^1 \gamma(s)\,ds$. Since $\Phi_\gamma(t, x) \ge |x| + c(t)$ (from $|y| \ge \pm y$) and $\Delta_x \in [-2, 0]$, the PDE gives $\partial_t\Delta + \frac{1}{2}\Delta_{xx} = -\gamma\Delta_x(1 + \frac{1}{2}\Delta_x) \ge 0$ with $\Delta(1, x) = 2(-x)_+$. Thus
  $$0 \le \Delta(t, x) \le 2\sqrt{1 - t}\,\big(\varphi(u) - u\Phi_N(-u)\big), \qquad u = \frac{x}{\sqrt{1 - t}} \quad (x \ge 0).$$
  The contribution of $|y| \ge X_{\mathrm{src}}$ to $I(x)$ and all its derivatives is evaluated analytically via $\Phi_N$, $\varphi$, and Cauchy–Schwarz orthogonality of Hermite polynomials.
- **SDE probability tail:** Since $|\Phi_x| \le 1$, $|X_t| \le \Gamma(t) + |B_t|$ where $\Gamma(t) = \int_0^t \gamma(s)\,ds$. Hence for $z_* = (X - \Gamma(t))/\sqrt{t}$,
  $$\mathbb{P}(|X_t| \ge X) \le 2\Phi_N(-z_*), \qquad \mathbb{E}\big[(|X_t| + c)\mathbf{1}_{|X_t|\ge X}\big] \le 2\big((\Gamma(t)+c)\Phi_N(-z_*) + \sqrt{t}\,\varphi(z_*)\big).$$
- **Global density bound on $|y| \ge 7\sqrt{\epsilon}$:** Since $\partial_t\Phi \le 0$ and $|\Phi_x| \le 1$, we have $\Phi(t_M, y) - \Phi(t_{M-1}, x) \le |y - x|$ for all $x, y \in \mathbb{R}$. Integrating against $p(t_{M-1}, x)\,dx$ gives
  $$p(t_M, y) \le \sup_{d\ge 0}\frac{1}{\sqrt{2\pi}\sigma_{M-1}}e^{-d^2/(2\sigma_{M-1}^2) + \gamma_{M-1}d} = \frac{1}{\sqrt{2\pi}\sigma_{M-1}}e^{\frac{1}{2}\gamma_{M-1}^2\sigma_{M-1}^2} \qquad (\forall y \in \mathbb{R}).$$
  On $[7\sqrt{\epsilon}, \infty)$, $q_A(y/\sqrt{\epsilon}) \ge q_A(7)$, which exceeds this bound by $> 10^7\times$, closing the global tail supersolution in a single line.

### Derivative $\Phi_x$ Enclosure
`poly_deriv_log_I` computes $\Phi_x(x_c + h u) = I'(x_c + h u) / (\gamma_k h I(x_c + h u))$ directly from the exact Cauchy-bounded Taylor polynomials of $I$ and $I'$ via geometric series for $1/(1+d(u))$ (with zero Markov-inequality assumption).

---

## 5. Continuous-Time Verification of $g_\gamma(t) \ge 0$ on $[0, t_M]$

From Itô's formula (1), on every subinterval $[t_a, t_b] \subseteq [t_k, t_{k+1}]$:
$$g_\gamma(t_a) - g_\gamma(t_b) = \int_{t_a}^{t_b} \phi_\gamma(s)\,ds = \frac{\mathbb{E}[\Phi_\gamma(t_b, X_{t_b})] - \mathbb{E}[\Phi_\gamma(t_a, X_{t_a})]}{\gamma_k} - \frac{t_b^2 - t_a^2}{4}.$$
Moreover, Itô's formula on $\Phi_x(t, X_t)^2$ gives $\frac{d}{dt}\mathbb{E}[\Phi_x(t, X_t)^2] = \mathbb{E}[\Phi_{xx}(t, X_t)^2] \ge 0$, so $h(t) := \mathbb{E}[\Phi_x(t, X_t)^2]$ is monotone nondecreasing. Consequently, on any subinterval $[t_a, t_b]$:
- If $h_{\mathrm{lo}}(t_a) \ge t_b$, then $\phi_\gamma(s) \ge 0$ for all $s \in [t_a, t_b]$, so $g_\gamma(t) \ge g_\gamma(t_b) \ge 0$.
- Otherwise, letting $t_{\min} = \max(t_a, h_{\mathrm{lo}}(t_a))$,
  $$\min_{t \in [t_a, t_b]} g_\gamma(t) \ge g_{\mathrm{lo}}(t_b) - \frac{1}{4}(t_b - t_{\min})\big((t_b - h_{\mathrm{lo}}(t_a)) + (t_{\min} - h_{\mathrm{lo}}(t_a))\big).$$
`verify_interval_rec` checks these two sufficient conditions on every step $[t_k, t_{k+1}]$, recursively bisecting at $(t_a + t_b)/2$ whenever needed until every subinterval passes strictly.

---

## 6. Arithmetic Rigor and Implementation

- **Zero libm trust:** `ScalarIV` wraps every IEEE-754 float64 operation (`+`, `-`, `*`, `/`, `sqrt`) with `math.nextafter(..., ±inf)`. `exp` uses range reduction $x = k\ln 2 + r$ with degree-14 Taylor remainder; `log` uses `math.frexp` and degree-12 $\operatorname{atanh}$ remainder; `erfc` on $[0, 4]$ uses a 32-panel degree-12 Taylor table built in `mpmath.iv` (`dps = 80`) with Cauchy remainders; `erfc` on $(4, \infty)$ uses the alternating Stieltjes continued fraction ($C_{12} < \sqrt{\pi}e^{x^2}\mathrm{erfc}(x) < C_{13}$).
- **Exact rational endpoints:** Final bounds `lb_q`, `ub_q` are computed via exact `math.floor(Fraction(lb) * 10**8) / 10**8` and `math.ceil(Fraction(ub) * 10**8) / 10**8`.
- **Fail-safe fallback:** On any unexpected error, `run.py` prints `{"interval": ["0", "4/5"]}` (valid since $\sqrt{2/\pi} \approx 0.79788 < 0.8$).
- **Key certified diagnostics:**
  - $C_{\mathrm{hi}} \approx 0.53353$, $I_A^{\mathrm{hi}} \approx 1.74703$, $C_{\mathrm{hi}} I_A^{\mathrm{hi}} \approx 0.93209 < 1$ (6.79% margin),
  - $\Phi(0, 0) \in [1.151913061979,\; 1.151913076622]$,
  - $\mathbb{E}[\Phi(t_M, X_{t_M})] \in [1.495441767890,\; 1.495446969832]$,
  - $g_\gamma(t) \ge 0$ verified across all 61 adaptive continuous subintervals,
  - $\mathrm{LB} \approx 0.7624172133$, $\mathrm{UB} \approx 0.7631720324$, width $\approx 0.00075482 < 10^{-3}$.

## 7. Independent Verification

`work/verify_independent.py` performs a zero-code-reuse check:
1. Re-verifies `ScalarIV` (`exp`, `log`, `erfc`, `PhiN`) against `mpmath.iv` at `dps = 60` across 200 test points including boundaries `x = 0, 4, 10, 26.5, 30`.
2. Independently solves the tail ODEs $(F_A, v_A, q_A, I_A)$ using RK4/Gauss-Legendre and verifies `c_*`, `q_A(7)`, `r(7)`, and `I_A`.
3. Independently computes $\mathcal{P}(\gamma)$, $g_\gamma(t)$, $\max_x p(1-\epsilon, x)/(\sqrt{\epsilon}\,q_A(x/\sqrt{\epsilon}))$, and `LB` using a completely separate 81-node Gauss–Hermite + cubic-Hermite solver.
4. Directly checks the exact convexity inequality $\mathcal{P}(\tilde\gamma) \ge \mathcal{P}(\gamma) + \int_0^1 (\tilde\gamma - \gamma)\phi_\gamma$ on random monotone trial functions $\tilde\gamma$ (including steep $(1-t)^{-0.8}$ blow-up tails).
5. Verifies the exact Itô identity (1) and the parabolic PDE residual of $\Phi(1-s, x) = \sqrt{s}\,F_A(x/\sqrt{s})$.
6. Runs 6 negative controls (non-monotone `gamma`, `A < A_c` breaking $q_A > 0$, `gamma` scaled down breaking $g \ge 0$, `CI >= 1` rejection, wrong tail penalty sign, and `UB - LB >= 1e-3` rejection), confirming all 6 strictly fail.
