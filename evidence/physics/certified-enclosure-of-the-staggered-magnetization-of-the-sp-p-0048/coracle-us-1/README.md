# Certified Upper Bound on the Staggered Magnetization of the 2D Spin-1/2 Square-Lattice Heisenberg Antiferromagnet

**Problem:** `certified-enclosure-of-the-staggered-magnetization-of-the-sp-p-0048`  
**Model:** Even $L \ge 4$, $\Lambda_L = (\mathbb{Z}/L\mathbb{Z})^2$, $H_L = \sum_{x \in \Lambda_L} \sum_{i=1}^2 \mathbf{S}_x \cdot \mathbf{S}_{x+e_i}$, $\mathbf{S}_x = \frac{1}{2}\boldsymbol{\sigma}_x$, unique $SU(2)$-singlet ground state $\Omega_L$ (Lieb--Mattis).  
**Quantity:** $M_L = \sum_{x \in \Lambda_L} (-1)^{x_1+x_2} S_x^1$, $\mu_L = \langle \Omega_L, M_L^2 \Omega_L \rangle / L^4$, $\underline{\mu} = \liminf_{L\to\infty} \mu_L$, $\overline{\mu} = \limsup_{L\to\infty} \mu_L$ (even $L$).  
**Claim:** `["0", "0.0832041"]` (strictly below the elementary upper bound $1/12 = 0.083333\ldots$ by $1.292 \times 10^{-4}$).  
**Zero external unverified constants:** Every numerical bound — including the infinite-lattice ground-state energy upper bound $e_0 \le E_{\mathrm{UB}}$ and the finite-cluster spectral lower bound $e_{\min}$ — is derived and certified from scratch inside `submission/run.py`.

---

## 1. Summary of the Proof

The upper bound $\overline{\mu} \le b < 1/12$ combines three self-contained theorems:

1. **Exact bond-reflection-positivity + Bochner + Schwarz + Cesàro inequality (Section 2).** For any finite real weights $w_{u,v}$ ($u \ge 0$, $v \in \mathbb{Z}$) with $\sum_{u,v} w_{u,v} = 1$,
   $$\overline{\mu} \le \frac{f(1) + f(2)}{2} = c_{10}\,C^1(1,0) + \mathcal{O}_{\mathrm{rest}},$$
   where $C^1(r) = (-1)^{r_1+r_2} \lim_n \langle \Omega_{L_n}, S_0^1 S_r^1 \Omega_{L_n}\rangle$ along a subsequence achieving $\overline{\mu}$. With $u = (\frac{1}{5}, \frac{4}{5})$, $v = (\frac{1}{3}, \frac{1}{3}, \frac{1}{3})$, $x \in \{1,2\}$, we get $c_{10} = \frac{1}{150}$ and $\mathcal{O}_{\mathrm{rest}}$ supported on distances $(1,1), (2,0), (2,1), (2,2), (3,0), (3,1), (3,2), (4,0), (4,1), (4,2)$.

2. **Certified infinite-lattice variational energy upper bound $e_0 \le E_{\mathrm{UB}}$ (Section 3).** Using a deterministic 6-leg open-strip $U(1)$-symmetric `iMPS` $(A, B)$ with exact $S_{\mathrm{tot}}^z = 0$ charge conservation, we certify the leading eigenpair $(\lambda, l, r)$ of the transfer matrix $E = E_A E_B$ via Banach/Krawczyk contraction in rigorous IEEE-754 Rump (1999) midpoint-radius interval arithmetic, certify algebraic simplicity and strict spectral dominance across every charge-difference sector $\Delta q \ge 0$ via $\|E_\perp^k\|_F < \lambda_{\mathrm{lo}}^k$ and $\|E_{\Delta q}^k\|_F < \lambda_{\mathrm{lo}}^k$, and apply a 1-layer vertical seam gate between adjacent strips using exact Pythagorean rational parameters $t = -9/100$, $c = (1-t^2)/(1+t^2) = 9919/10081$, $s = 2t/(1+t^2) = -1800/10081$ ($c^2 + s^2 = 1$). Stacking $M$ copies of the periodic $2N$-column strip (plus a single width-$r$ product Néel strip when $L \not\equiv 0 \pmod 6$, whose $O(L)$ energy defect vanishes as $O(1/L)$) yields $e_0 = \lim_{L\to\infty,\,L\text{ even}} E_L / L^2 \le E_{\mathrm{UB}}$.

3. **Zero-extra-assumption cluster dual certificate on `dogbone16` (Section 4).** On the 16-site $D_2$-symmetric cluster `dogbone16` (bounding box $6 \times 4$, hence injective on every even torus $L \ge 6$, with $|E| = 20$ nearest-neighbor edges), we construct $K = 631$ exact bulk-orbit-difference zero-sum operators $Z_m$ (`z2 = 22`, `z4 = 479`, `z6 = 112`, `z8 = 18`) and certify
   $$H_C + Z - \lambda O_{\mathrm{rest}} \succeq e_{\min} I \qquad (\lambda = 3)$$
   on the full $2^{16}$-dimensional Hilbert space (by exact $SU(2)$ invariance it suffices to check $S_z = 0$, $\dim = 12870$, which decomposes orthogonally into $8$ irreducible $D_2 \times \mathbb{Z}_2$ blocks with exact unnormalized basis entries in $\{-1, 0, +1\}$). Shift-before-Cholesky with $K_{\mathrm{chol}} = 2^{16}$ and overflow-free 3-limb base-$2^{13}$ carry-propagated residual + exact Python-`int` Gershgorin certifies strict positive semidefiniteness of all $8$ blocks. Using $C^1(1,0) = -e_0 / 6$,
   $$\overline{\mu} \le \left(\frac{1}{\lambda} - \frac{c_{10}}{6}\right) E_{\mathrm{UB}} - \frac{e_{\min}}{\lambda},$$
   evaluated strictly upward in exact `fractions.Fraction`.

---

## 2. Exact Bond-Reflection-Positivity Upper Bound

**Lemma 2.1 (Bipartite transformation and limit measure).** For each even $L \ge 4$, the unitary $U = \prod_{x_1+x_2 \text{ odd}} e^{i\pi S_x^2}$ maps $H_L$ to
$$\tilde{H}_L = U H_L U^{-1} = \sum_{\langle x,y\rangle} \big(-S_x^1 S_y^1 + S_x^2 S_y^2 - S_x^3 S_y^3\big)$$
and maps $M_L$ to $\sum_{x \in \Lambda_L} S_x^1$. By translation invariance, the discrete nonnegative measure $\sigma_L = L^{-2}\sum_{k} \hat{C}_L^1(k)\,\delta_k$ on $\mathbb{T}^2$ has total mass $C_L^1(0,0) = \frac{1}{4}$, point mass $\sigma_L(\{(0,0)\}) = \mu_L$, and Fourier coefficients $C_L^1(r) = (-1)^{r_1+r_2}\langle \Omega_L, S_0^1 S_r^1 \Omega_L \rangle = \langle \tilde{\Omega}_L, S_0^1 S_r^1 \tilde{\Omega}_L \rangle$. Choose a subsequence $L_n \to \infty$ (even) such that $\mu_{L_n} \to \overline{\mu}$, $C_{L_n}^1(r) \to C^1(r)$ pointwise on $\mathbb{Z}^2$, and $\sigma_{L_n} \Rightarrow \sigma$ weakly. Since $\{(0,0)\}$ is closed, Portmanteau yields $\overline{\mu} \le \sigma(\{(0,0)\})$.

**Lemma 2.2 (Bond reflection positivity).** Split $\Lambda_L$ across the vertical bonds $x_1 = 1/2$ and $x_1 = L/2 + 1/2$ into two mirror-symmetric halves $\Lambda_-$ and $\Lambda_+$. Define the anti-linear reflection $\theta(X) = R \overline{X} R^{-1}$, where $R$ reflects $x_1 \mapsto 1 - x_1 \pmod L$ and fixes $x_2$. Since the cross-bonds take the form $-\sum_{j} (S_{a_j}^1 S_{b_j}^1 - S_{a_j}^2 S_{b_j}^2 + S_{a_j}^3 S_{b_j}^3)$ (with $S^1, S^3$ real and $S^2$ purely imaginary, so $\overline{S^1} = S^1, \overline{S^2} = -S^2, \overline{S^3} = S^3$), every cross-bond is of the form $-C_j \theta(C_j)$. Writing $\tilde{H}_L = H_- + \theta(H_-) - \sum_j C_j \theta(C_j)$, the Lie--Trotter formula implies that for every $\beta > 0$ and every operator $B$ supported in $\Lambda_-$,
$$\mathrm{Tr}\!\big(e^{-\beta \tilde{H}_L} B\,\theta(B)\big) \ge 0.$$
Since $\Omega_L$ is unique (Lieb--Mattis), dividing by $\mathrm{Tr}(e^{-\beta \tilde{H}_L})$ and letting $\beta \to \infty$ yields $\langle \tilde{\Omega}_L, B\,\theta(B)\,\tilde{\Omega}_L \rangle \ge 0$.

**Theorem 2.3 (Hankel--Bochner--Cesàro inequality).** Fix any finite support $K \subset \mathbb{Z}_{\ge 0} \times \mathbb{Z}$ and real weights $w_{u,v}$ with $\sum_{(u,v)\in K} w_{u,v} = 1$. For $j \ge 0$, define $A_{-j} = \sum_{(u,v)\in K} w_{u,v} S_{(-j-u, v)}^1$ (supported in $\Lambda_-$ for $L$ sufficiently large), and set
$$f(x) = \sum_{(u,v),(u',v') \in K} w_{u,v} w_{u',v'} C^1(x + u + u', v' - v) \qquad (x \ge 1).$$
For any finitely supported real sequence $(c_i)$, applying Lemma 2.2 to $B = \sum_i c_i A_{-i}$ and passing to the limit $L_n \to \infty$ gives the Hankel positivity
$$\sum_{i,j \ge 0} c_i c_j f(i + j + 1) \ge 0.$$
In the resulting GNS Hilbert space $\mathcal{H}$ with inner product $\langle e_i, e_j \rangle = f(i + j + 1)$ and symmetric shift $T e_i = e_{i+1}$, Cauchy--Schwarz yields for any $v = \sum c_i e_i$:
$$\|T v\|^2 = \langle v, T^2 v \rangle \le \|v\| \|T^2 v\| \le \cdots \le \|v\|^{2 - 2^{1-m}} \|T^{2^m} v\|^{2^{1-m}}.$$
Since $|f(x)| \le \frac{1}{4}$ uniformly, $\|T^{2^m} v\| \le C(v)$ independently of $m$; letting $m \to \infty$ proves $\|T\| \le 1$. By the spectral theorem for bounded self-adjoint operators, there exists a finite nonnegative Borel measure $\nu$ on $[-1, 1]$ such that
$$f(x) = \int_{-1}^1 t^{x-1}\,d\nu(t) \qquad (x \ge 1).$$
On the other hand, expressing $C^1$ via the limiting measure $\sigma$ gives $f(x) = \int_{\mathbb{T}^2} e^{i k_1 x} W_+(k) W_-(k)\,d\sigma(k)$ where $W_\pm(k) = \sum_{(u,v)\in K} w_{u,v} e^{\pm i k_1 u + i k_2 v}$. At $k_1 = 0$, $W_+ W_- = |\sum w_{u,v} e^{i k_2 v}|^2 \ge 0$ (and equals $1$ at $k = (0,0)$); at $k_1 = \pi$, $W_+ W_- = |\sum (-1)^u w_{u,v} e^{i k_2 v}|^2 \ge 0$. Comparing odd and even Cesàro averages via dominated convergence yields:
$$\frac{1}{N}\sum_{j=0}^{N-1} f(2j+1) \longrightarrow \nu(\{1\}) + \nu(\{-1\}) = \sigma_W(\{0\}) - \sigma_W(\{\pi\}),$$
$$\frac{1}{N}\sum_{j=0}^{N-1} f(2j+2) \longrightarrow \nu(\{1\}) - \nu(\{-1\}) = \sigma_W(\{0\}) + \sigma_W(\{\pi\}),$$
with $\sigma_W(\{0\}) \ge \sigma(\{(0,0)\}) \ge \overline{\mu}$ and $\sigma_W(\{\pi\}) \ge 0$. Subtracting gives $\nu(\{-1\}) + \sigma_W(\{\pi\}) = 0$, hence $\nu(\{-1\}) = 0$ and $\nu(\{1\}) = \sigma_W(\{0\}) \ge \overline{\mu}$. Therefore,
$$\overline{\mu} \le \nu(\{1\}) \le \int_{-1}^1 \frac{1 + t}{2}\,d\nu(t) = \frac{f(1) + f(2)}{2}.$$

---

## 3. Certified Infinite-Lattice Variational Upper Bound

Consider a 2-column unit cell of real tensors $(A, B)$ of shape $(2^{L_y}, D_L, D_R)$ and $(2^{L_y}, D_R, D_L)$ with $L_y = 6$, satisfying exact $U(1)$ charge conservation $q_R[b] = q_L[a] + p(s)$ and $q_L[c] = q_R[b] + p(s)$ ($p(s) = L_y/2 - \mathrm{popcount}(s)$) on every nonzero entry.

- **Exact $S_{\mathrm{tot}}^z = 0$ property:** Telescoping the charge conservation law around any finite periodic ring of $N$ two-column unit cells gives $\sum_{j=1}^N (p(s_{2j-1}) + p(s_{2j})) = 0$, so $|\Psi_N\rangle$ is an exact real $S_{\mathrm{tot}}^z = 0$ state. Hence every local reduced density matrix is real and commutes with local $S^z$ ($\langle S^x \rangle = \langle S^y \rangle = \langle S^+ S^+ \rangle = \langle S^z S^+ \rangle = 0$ identically).
- **Transfer matrix decomposition:** $E = E_A E_B$ preserves $\Delta q = q_L[a] - q_L[c]$, and $\Delta q < 0$ is conjugate to $-\Delta q$ via the bra/ket swap permutation $(a,c) \mapsto (c,a)$.
- **Rump (1999) interval certification:** Using Higham's round-to-nearest matrix product error bound (no `fesetround` or `ctypes`), we certify via Banach/Krawczyk fixed-point contraction on $F(x,\lambda) = (E_0 x - \lambda x, x_{i_{\mathrm{ref}}} - 1)$ that:
  1. There is a unique right eigenpair $(r, \lambda)$ and left eigenpair $(l, \lambda')$ in tight enclosing boxes with $\lambda_{\mathrm{lo}} > 0$ and $l^T r > 0$ (hence $\lambda = \lambda'$ identically, intersected as $[\lambda] = [\lambda_r] \cap [\lambda_l]$).
  2. For $E_{\perp, 0} = E_0 - \lambda \frac{r l^T}{l^T r}$ (whose spectrum together with $\{\lambda\}$ equals the spectrum of $E_0$ with algebraic multiplicities) and for every sector $\Delta q \ge 1$, there exists $k \in \{4, 8, 16\}$ with $\|E^k\|_F < \lambda_{\mathrm{lo}}^k$. This proves $\lambda$ is algebraically simple and strictly dominant across the entire $D^2 \times D^2$ transfer matrix, so $\||\Psi_N\rangle\|^2 = \mathrm{Tr}(E^N) = \lambda^N(1 + o(1)) > 0$ for all sufficiently large $N$, and every 1- and 2-column observable converges exponentially to $l^T E_O r / (\lambda l^T r)$ (or $l_A^T E_O r_B / (\lambda^2 l^T r)$ for $BA$ bonds).
- **Exact non-symmetric 1-layer seam gate:** Between row $5$ of strip $i$ and row $0$ of strip $i+1$, apply $U(+t)$ on column $A$ and $U(-t)$ on column $B$, where $U(\pm t) = \bigl(\begin{smallmatrix}1&0&0&0\\0&c&\pm s&0\\0&\mp s&c&0\\0&0&0&1\end{smallmatrix}\bigr)$ with exact rational $t = -9/100$, $c = 9919/10081$, $s = -1800/10081$ ($c^2 + s^2 = 1$). Without assuming any bipartite symmetry between $A, B$ or between rows $0, 5$:
  - $e_{\mathrm{seam}, A} = m_{5,A} m_{0,A} - cs(m_{5,A} - m_{0,A})$, $e_{\mathrm{seam}, B} = m_{5,B} m_{0,B} + cs(m_{5,B} - m_{0,B})$;
  - $e_{\mathrm{rung,ext}}(y_{\mathrm{in}}, y_{\mathrm{ex}}, m_{\mathrm{oth}}) = c^2 z_r + s^2 m_{\mathrm{in}} m_{\mathrm{oth}} + c x_r$;
  - $e_{\mathrm{leg,ext}}(\mathrm{top}, \mathrm{bot}) = c^4 z_t + s^4 z_b + c^2 s^2 (m_{tA} m_{bB} + m_{bA} m_{tB} - 2 x_t x_b) + c^2 x_t - 4 s^2 z_t x_b$,
  where $m, z, x$ denote exact certified $\langle S^z\rangle$, $\langle S^z S^z\rangle$, and $\langle S^x S^x + S^y S^y\rangle$ expectations (computing $\frac{1}{2}(S_1^+ S_2^- + S_1^- S_2^+)$ explicitly on $\Delta q = \pm 1$ without assuming $R = R^T$ or $L = L^T$).

---

## 4. `dogbone16` Exact Integer Cluster Dual Certificate

The 16-site cluster `dogbone16` consists of
$$\{(0,1),(0,2),(1,0),(1,1),(1,2),(1,3),(2,1),(2,2),(3,1),(3,2),(4,0),(4,1),(4,2),(4,3),(5,1),(5,2)\}.$$
Its bounding box is $6 \times 4$, so all $16$ sites are distinct modulo every even $L \ge 6$ (injective embedding). It has $|E| = 20$ nearest-neighbor edges and $D_2$ reflection symmetry, avoiding the small tori $4\times 4$ ($-0.7018$), $\sqrt{18}\times\sqrt{18}$ ($-0.6929$), $\sqrt{20}\times\sqrt{20}$ ($-0.6889$), and $\sqrt{26}\times\sqrt{26}$ ($-0.6829$).

- **Zero-sum operators ($K = 631$):** Each operator has the form $\mathrm{avg}(T) - \mathrm{avg}(B)$ where $T$ and $B$ are distinct $D_2$ orbits of disjoint spin-pair products $(\mathbf{S}_{i_1}\cdot\mathbf{S}_{j_1})\cdots(\mathbf{S}_{i_r}\cdot\mathbf{S}_{j_r})$ belonging to the **same** $D_4 + \mathbb{Z}^2$ bulk orbit (`z2 = 22`, `z4 = 479`, `z6 = 112` with $\le 1$ diagonal pair, `z8 = 18` with $4$ NN pairs). Averaging over all $8 L^2$ embeddings $D_4 \times \Lambda_L$ yields $\langle \Omega_L, Z_m \Omega_L \rangle = 0$ identically for all even $L \ge 6$.
- **Exact scaling & symmetry reduction:** Scaling $H_C = \frac{2}{|E|}\sum_{e\in E} \mathbf{S}_e$ averages to $H_L / L^2 = e_L$, and $\lambda O_{\mathrm{rest}}$ (with $S_i^1 S_j^1$ replaced by the $SU(2)$-invariant $\frac{1}{3}\mathbf{S}_i \cdot \mathbf{S}_j$) averages to $\lambda(\mathcal{F} - c_{10} C^1(1,0))$. Since every term is $SU(2)$-invariant and $16$ is even, every irrep has an $S_z = 0$ weight vector, so $\lambda_{\min}(H_C + Z - \lambda O_{\mathrm{rest}})$ on $(\mathbb{C}^2)^{16}$ equals its minimum on $S_z = 0$ ($\dim = 12870$), which splits into $8$ orthogonal $D_2 \times \mathbb{Z}_2$ (spin-flip) blocks (`1731, 1539, 1568, 1632, 1568, 1632, 1568, 1632`). Using unnormalized integer basis vectors $U_k$ with entries in $\{-1, 0, +1\}$ (squared norms $m_c \in \{1,2,4,8\}$), $M \succeq e_{\min} I \iff U_k^T (S_M M) U_k - (S_M e_{\min})\mathrm{diag}(m_c) \succeq 0$ for all $k$, eliminating all square roots.
- **Exact integer verification:** The quantized dual vector ($W_c = 10000$, `zlib+base64` encoded) is scaled by exact integer $S_M = \mathrm{lcm}(\ldots) = 829{,}440{,}000$ (so every term $4^{r} \prod \mathbf{S}\cdot\mathbf{S}$ has an exact integer coefficient). For each block $k$, we compute an untrusted shifted Cholesky factor $L_f$, round to integer $L_{\mathrm{int}}$ scaled by $K_{\mathrm{chol}} = 2^{16}$, split $L_{\mathrm{int}}$ into $3$ balanced signed $13$-bit limbs ($|l_r| \le 4096$, so every partial sum in $l_a l_b^T$ is $\le 1731 \cdot 4096^2 \approx 2.90 \times 10^{10} \ll 2^{53}$, exact in IEEE-754 `float64`), perform exact base-$2^{13}$ carry-propagation for $R = K_{\mathrm{chol}}^2 M_k - L_{\mathrm{int}} L_{\mathrm{int}}^T$ (asserting all high limbs are $0$), and verify exact integer Gershgorin slack $R_{ii} - \sum_{j \ne i} |R_{ij}| \ge 0$ across every row.

---

## 5. Verification

- **Certified run (`PYTHONDONTWRITEBYTECODE=1 uv run --offline --no-project --with numpy==2.2.6 --with mpmath==1.3.0 /usr/bin/time -l python3 -I submission/run.py`):**
  - Exit status: `0`, zero stderr warnings.
  - Output: `{"interval": ["0", "0.0832041"]}` (`claim.json` exact match).
  - Wall time: **`47.25 s`** (`< 600 s`, 12.7x margin).
  - Peak RSS: **`1,209,073,664` B** (`1.13 GiB`, `< 2 GB`).
  - `run.py` size: **`45,528` B** (`< 200_000` B), SHA-256 `6c99c5b6ba1fbe30c868d37af9d9f5fb1aa3c67f35b79456d1776b1c18140046`, zero `__pycache__`/`.pyc`, fail-safe fallback `["0", "1/12"]`.
  - Certified intermediates:
    - $\lambda \in [1.000147451349000,\, 1.000147451351240]$ ($D = 32$, $L_y = 6$, $U(1)$-symmetric `iMPS`, all $\Delta q \ge 0$ strictly dominated).
    - $E_{\mathrm{INF}} \in [-0.664482670405,\, -0.664482670255]$ (exact rational $t = -9/100$, $c = 9919/10081$, $s = -1800/10081$).
    - $e_{\min} \ge -151269929/165888000 = -0.9118798768$ (`dogbone16`, $K = 631$, $W_c = 10000$, $S_M = 829{,}440{,}000$, $K_{\mathrm{chol}} = 2^{16}$, all $8$ $D_2 \times \mathbb{Z}_2$ blocks certified PD).
    - $c_{10} = 1/150$, $\lambda = 3$, $b_{\mathrm{exact}} \approx 0.0832040496$, rounded strictly upward to `0.0832041` ($< 1/12$ by $0.0001292333\ldots$).
- **Contract checks:**
  - `tools/physics_evidence_check.py` (against live `upstream/main` spec): `ERRS: []`.
  - `tools/physics_claim.py`: `certified: the run's interval [0, 832041/10000000] lies inside the claimed [0, 832041/10000000] (exact rational comparison)`.
- **Independent verifier (`work/verify_independent.py`, `17,936` B, SHA-256 `95b3f2c585f57fc9c070c720231da9a06ef5d037fdaaabf08969e8db40959c94`, zero code reuse):**
  - `CHECK 1`: `dogbone16` injectivity mod `6, 8, 10, 12`, $H_C = H_L/L^2$, and exact $L=6$ torus cancellation (`0`) across all `631` operators (`288` embeddings each).
  - `CHECK 2`: Bond-RP spectral inequalities & weight normalization (20 random measures).
  - `CHECK 3`: Non-symmetric Pythagorean seam formulas vs brute-force 4- and 3-spin `U(1)` density matrices (20 states, `max_err = 1.11e-16`).
  - `CHECK 4`: `_rad_mul` vs `mpmath.iv(dps=50)` (10 trials, 1,320 entries, 0 violations) + finite-ring MPS contraction check (`Ly=2, D=2, N=12`, `diff = 6.73e-9`).
  - `CHECK 5`: `dogbone16` `K=631` certified $e_{\min} \ge -0.91187988$, direct `|0x00FF>` Rayleigh check (`0.228610 >= e_min`), independent 4-limb base-$2^{11}$ matmul check.
  - `CHECK 6`: `6/6` negative controls (`NC1–NC6`) strictly rejected.
  - Total verifier runtime: **`25 s`**, all checks passed.
