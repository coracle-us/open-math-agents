# Certified Lower Bound for the BB84 One-Way Error Threshold

We prove and certify the rigorous enclosure

$$p^* \in \left[\frac{1311}{10000},\; 0.1464466094\right] = [0.1311,\; 0.1464466094],$$

strictly improving the baseline lower bound $p^* \ge 0.13011$ (the largest checker-certified value in `baselines.json`) by $+0.00099$. The upper endpoint $0.1464466094$ is the refereed symmetric-extension bound $(2 - \sqrt{2})/4 = 0.14644660940673\ldots$ rounded down (Moroder, Curty, and Lütkenhaus, PRA 74, 052301, 2006).

## 1. Explicit Protocol and Parameterization

Fix $p = \frac{1311}{10000} = 0.1311$, bias $\varepsilon = \frac{1}{20} = 0.05$, flip probability $s = \frac{1 - \varepsilon}{2} = \frac{19}{40} = 0.475$, and block length $m = 300{,}000{,}000$.

Any admissible symmetric BB84 Bell-diagonal state $\rho_q$ with $q_X + q_Y = p$ and $q_Z + q_Y = p$ is parameterized by $z = q_Y \in [0, p]$ as

$$q_I = 1 - 2p + z, \qquad q_X = p - z, \qquad q_Y = z, \qquad q_Z = p - z.$$

All four weights are nonnegative for $z \in [0, p]$ since $p < 1/2$.

On each block of $m$ i.i.d. BB84 rounds:
1. Alice flips each raw $Z$-basis bit $X_j$ independently with probability $s$ to obtain $V_j = X_j \oplus F_j$ ($F_j \sim \mathrm{Bern}(s)$ i.i.d.).
2. Alice publicly announces the $[m, 1]$ repetition-code syndrome $U = (V_1 \oplus V_2, \dots, V_1 \oplus V_m) \in \{0, 1\}^{m-1}$ and outputs key bit $V = V_1$.

By applying this protocol independently to $k$ disjoint blocks of length $m$ and using additivity of von Neumann entropy on product states,

$$r(q) \ge r_m(q, s) := \frac{1}{m}\bigl[H(V_1 \mid U E^m) - H(V_1 \mid U Y^m)\bigr].$$

Hence proving $\inf_{z \in [0, p]} [H(V_1 \mid U E^m) - H(V_1 \mid U Y^m)] > 0$ certifies $r(p) > 0$ and therefore $p^* \ge p = 0.1311$.

## 2. Upper Bound on $H(V_1 \mid U Y^m)$ (Bob)

Set $u_1 := 0$, so $V_j = V_1 \oplus u_j$. The combined error bits $E_j := Y_j \oplus V_j = (X_j \oplus Y_j) \oplus F_j$ are i.i.d. $\mathrm{Bern}(\tilde{p})$, independent of $(V_1, U)$, where

$$\tilde{p} = p(1 - s) + s(1 - p) = \frac{1 - \varepsilon(1 - 2p)}{2}.$$

From $U$ and $Y^m$, Bob computes $W = \operatorname{wt}(Y^m \oplus (0, u)) = \operatorname{wt}(E^m \oplus V_1 \mathbf{1}^m)$. Defining $a_w = \tilde{p}^w (1 - \tilde{p})^{m-w}$ and $b_w = (1 - \tilde{p})^w \tilde{p}^{m-w}$, we have $\Pr[Y^m \oplus (0, u) = y \mid U = u] = \frac{1}{2}(a_w + b_w)$ and $\Pr[V_1 = 0 \mid U = u, Y^m \oplus (0, u) = y] = \frac{a_w}{a_w + b_w}$. Therefore

$$H(V_1 \mid U Y^m) = \sum_{w=0}^m \binom{m}{w} \frac{a_w + b_w}{2} h\!\left(\frac{a_w}{a_w + b_w}\right).$$

Using the elementary inequality $h(x) \le 2\sqrt{x(1-x)}$ for all $x \in [0, 1]$ (proof: setting $x = (1 + \tanh u)/2$, $g(u) = \operatorname{sech} u - h((1+\tanh u)/2)$ vanishes at $0$ and $\infty$, and $g'(t) = u/\ln 2 - \sinh u$ changes sign exactly once on $(0, \infty)$), each term is bounded by $\sqrt{a_w b_w} = (\tilde{p}(1-\tilde{p}))^{m/2}$, yielding

$$H(V_1 \mid U Y^m) \le \bigl(2\sqrt{\tilde{p}(1-\tilde{p})}\bigr)^m = \bigl(1 - \varepsilon^2(1 - 2p)^2\bigr)^{m/2}.$$

## 3. Lower Bound on $H(V_1 \mid U E^m)$ (Eve)

Take the purification $|\Psi\rangle_{ABE} = \sum_{k\in\{I,X,Y,Z\}} \sqrt{q_k}\,|\Phi_k\rangle_{AB}|k\rangle_E$ (with $|\Phi_I\rangle = (|00\rangle+|11\rangle)/\sqrt{2}$, $|\Phi_Z\rangle = (|00\rangle-|11\rangle)/\sqrt{2}$, $|\Phi_X\rangle = (|01\rangle+|10\rangle)/\sqrt{2}$, $|\Phi_Y\rangle = i(|01\rangle-|10\rangle)/\sqrt{2}$). After measuring $A$ in $Z$, tracing out $B$, applying the local unitary $|Y\rangle \mapsto -i|Y\rangle$ on $E$, and applying the flip $s = (1 - \varepsilon)/2$, Eve's conditional single-copy states $\rho_0$ (for $V = 0$) and $\rho_1$ (for $V = 1$) are block-diagonal in $\{I, Z\} \oplus \{X, Y\}$ with $2\times 2$ blocks

$$r_0(a, b) = \begin{pmatrix} a & \varepsilon\sqrt{ab} \\ \varepsilon\sqrt{ab} & b \end{pmatrix}, \qquad r_1(a, b) = \begin{pmatrix} a & -\varepsilon\sqrt{ab} \\ -\varepsilon\sqrt{ab} & b \end{pmatrix}$$

for $(a, b) = (q_I, q_Z)$ and $(a, b) = (q_X, q_Y)$. Conditioned on $U = u$ and $V_1 = v$, Eve holds $\rho_{v,u} = \bigotimes_{j=1}^m \rho_{v \oplus u_j}$.

### Step 3a: Min-entropy and Helstrom–Nussbaum–Szkola bound

By monotonicity of Rényi entropy and König–Renner–Schaffner (2009, Theorem 1),

$$H(V_1 \mid E^m, U = u) \ge H_{\min}(V_1 \mid E^m, U = u) = -\log_2\bigl(1 - P_{\mathrm{err}}(\rho_{0,u}, \rho_{1,u})\bigr) \ge \frac{P_{\mathrm{err}}(\rho_{0,u}, \rho_{1,u})}{\ln 2}.$$

Let $P = P^\dagger = P^2$ be the Helstrom orthogonal projector attaining $2P_{\mathrm{err}}(\rho_{0,u}, \rho_{1,u}) = \operatorname{Tr}(\rho_{0,u} P) + \operatorname{Tr}(\rho_{1,u}(I - P))$, and let $\rho_{0,u} = \sum_a \lambda_a |a\rangle\langle a|$ and $\rho_{1,u} = \sum_b \mu_b |b\rangle\langle b|$ be orthonormal eigendecompositions. Using $|z + w|^2 \le 2(|z|^2 + |w|^2)$ and Parseval's identity,

$$\sum_{a,b} \min(\lambda_a, \mu_b)|\langle a|b\rangle|^2 \le 2\sum_{a,b}\Bigl(\lambda_a|\langle a|P|b\rangle|^2 + \mu_b|\langle a|(I-P)|b\rangle|^2\Bigr) = 2\bigl(\operatorname{Tr}(\rho_{0,u}P) + \operatorname{Tr}(\rho_{1,u}(I-P))\bigr) = 4P_{\mathrm{err}}(\rho_{0,u}, \rho_{1,u}).$$

Relabeling $(a_j, b_j) \mapsto (b_j, a_j)$ on every coordinate with $u_j = 1$ shows that this sum is independent of $u$. Thus for every $u$,

$$H(V_1 \mid E^m, U = u) \ge \frac{1}{4\ln 2} \sum_{\mathbf{a}, \mathbf{b}} \min(\lambda_{\mathbf{a}}, \mu_{\mathbf{b}})\,|\langle \mathbf{a}|\mathbf{b}\rangle|^2.$$

### Step 3b: Exact $2\times 2$ block eigenpairs and balanced multinomial lower bound

For a single $2\times 2$ block $(a, b)$ with $D^2 = (a - b)^2 + 4\varepsilon^2 ab > 0$, the eigenvalues of $r_0$ and $r_1$ are $\lambda_\pm = \frac{1}{2}(a + b \pm D)$, with $\lambda_+\lambda_- = ab(1 - \varepsilon^2)$. Writing $\cos 2\alpha = (a-b)/D$ and $\sin 2\alpha = 2\varepsilon\sqrt{ab}/D$, the eigenbases are rotated by $\pm\alpha$, so

$$|\langle +|+^\prime\rangle|^2 = |\langle -|-^\prime\rangle|^2 = \cos^2 2\alpha = \frac{(a-b)^2}{D^2}, \qquad |\langle +|-^\prime\rangle|^2 = |\langle -|+^\prime\rangle|^2 = \sin^2 2\alpha = \frac{4\varepsilon^2 ab}{D^2}.$$

Define:
- $w_{\mathrm{eq}}(a, b) := (\lambda_+ + \lambda_-)\cos^2 2\alpha = (a + b)\frac{(a-b)^2}{D^2}$,
- $w_{\mathrm{gm}}(a, b) := \sqrt{\lambda_+\lambda_-}\sin^2 2\alpha = \sqrt{ab(1-\varepsilon^2)}\frac{4\varepsilon^2 ab}{D^2}$,
- $W_{\mathrm{eq}} := w_{\mathrm{eq}}(q_I, q_Z) + w_{\mathrm{eq}}(q_X, q_Y)$.

Restricting the sum over all $m$-tuples of pairs $(\mathbf{a}, \mathbf{b})$ to any fixed balanced type with $\alpha_0$ copies each of $(0, +-)$ and $(0, -+)$, $\alpha_1$ copies each of $(1, +-)$ and $(1, -+)$, and $r = m - 2\alpha_0 - 2\alpha_1$ copies from the four equal-likelihood pairs $\{(0, ++), (0, --), (1, ++), (1, --)\}$ yields $\lambda_{\mathbf{a}} = \mu_{\mathbf{b}}$ identically, giving the exact non-asymptotic lower bound

$$H(V_1 \mid U E^m) \ge \frac{1}{4\ln 2} \frac{m!}{(\alpha_0!)^2 (\alpha_1!)^2 r!}\, w_{\mathrm{gm}}(q_I, q_Z)^{2\alpha_0}\, w_{\mathrm{gm}}(q_X, q_Y)^{2\alpha_1}\, W_{\mathrm{eq}}^r.$$

Note that the multinomial factor $\ln(k!)$ is rigorously enclosed using Robbins' (1955) bounds

$$k\ln k - k + \tfrac{1}{2}\ln(2\pi k) + \frac{1}{12k+1} < \ln(k!) < k\ln k - k + \tfrac{1}{2}\ln(2\pi k) + \frac{1}{12k} \qquad (k \ge 1),$$

with $\ln(0!) = 0$.

## 4. Rigorous Interval-Arithmetic Verification

`run.py` constructs a gap-free adaptive stack partition of $[0, p]$ with exact `fractions.Fraction` endpoints (starting with $[0, p/2]$ and $[p/2, p]$). On each subinterval $[z_{\mathrm{lo}}, z_{\mathrm{hi}}]$:
1. Integer counts $(\alpha_0, \alpha_1, r)$ are selected (setting $\alpha_1 = 0$ if $z_{\mathrm{lo}} = 0$, and $\alpha_0 = \alpha_1 = 0$ if $z_{\mathrm{hi}} = p$, eliminating any boundary singularity while remaining strictly valid).
2. Using `mpmath.iv` at `dps = 60`, $g(z) = 2\alpha_0 \ln w_{\mathrm{gm},0}(z) + 2\alpha_1 \ln w_{\mathrm{gm},1}(z) + r \ln W_{\mathrm{eq}}(z)$ is evaluated at the midpoint $z_m$ and its exact derivative $g'(z)$ is enclosed on the full interval $[z_{\mathrm{lo}}, z_{\mathrm{hi}}]$ via forward-mode dual interval arithmetic.
3. By the mean value theorem, $g(z) \ge g(z_m).\mathrm{a} - \max(|g'(Z).\mathrm{a}|, |g'(Z).\mathrm{b}|)\cdot \frac{z_{\mathrm{hi}} - z_{\mathrm{lo}}}{2}$ holds for every $z \in [z_{\mathrm{lo}}, z_{\mathrm{hi}}]$.
4. The interval is accepted only when the resulting rigorous lower bound on $\ln(\mathrm{Eve}_{\mathrm{lb}}(z)) - \ln(\mathrm{Bob}_{\mathrm{ub}})$ is strictly positive.

## 5. Reproduction

```bash
python3 -I run.py
```

Dependencies: Python standard library (`fractions`, `json`, `sys`, `time`) and `mpmath==1.3.0`. Runtime is ~2 s. If any check fails, `run.py` outputs the safe fallback interval `["0", "1/2"]`.
