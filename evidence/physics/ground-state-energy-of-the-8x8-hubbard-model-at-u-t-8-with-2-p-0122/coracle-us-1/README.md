# Ground-state energy of the 8x8 Hubbard model at U/t = 8 with 28 + 28 electrons

## Claimed Certified Enclosure

`claim.json` claims the proved two-sided enclosure

$$\varepsilon_0 = \frac{E_0}{64} \in \left[-1.008,\; -0.6478\right]$$

for the ground-state energy per site of the single-band Hubbard model on the periodic $8\times 8$ square lattice ($N = 64$ sites, $128$ nearest-neighbour bonds, $t = 1$, $U = 8$) in the exact particle-number sector $N_\uparrow = N_\downarrow = 28$ (12.5% hole doping, Hilbert-space dimension $\binom{64}{28}^2 \approx 1.25 \times 10^{36}$).

| Quantity | Elementary baseline | Uncertified UHF | This submission (certified) |
| --- | ---: | ---: | ---: |
| Lower bound | `-1.58211` | — | **`-1.008`** (`run.py`: `-1.0075036151`) |
| Upper bound | `-0.05085` | `~ -0.597` | **`-0.6478`** (`run.py`: `-0.6479321655`) |
| Width $b - a$ | `1.53126` | — | **`0.3602`** (`run.py`: `0.3595714496`) |

This improves **both** ends simultaneously (`+0.57411` on the lower bound, `-0.59695` on the upper bound, `-0.0508` below the uncertified UHF energy), cutting the certified interval width by **76.5% (4.25x)**. The enclosure strictly brackets the uncertified literature estimate $\varepsilon_0 \approx -0.767$ (arXiv:1701.00054).

---

## Hamiltonian and Conventions

$$H = -\sum_{\langle ij\rangle,\sigma}\left(c^\dagger_{i\sigma} c_{j\sigma} + c^\dagger_{j\sigma} c_{i\sigma}\right) + 8\sum_{i=1}^{64} n_{i\uparrow} n_{i\downarrow},$$

where $\langle ij\rangle$ runs over the $128$ undirected nearest-neighbour bonds of the $8\times 8$ torus (each site has degree $4$). In momentum space, $c_{k\sigma} = N^{-1/2}\sum_r e^{-ik\cdot r} c_{r\sigma}$ with $k = \frac{2\pi}{8}(k_x, k_y)$, $k_x, k_y \in \{0,\dots,7\}$, the kinetic dispersion is

$$\varepsilon_k = -2\bigl(\cos(\pi k_x/4) + \cos(\pi k_y/4)\bigr) \in \mathbb{Z}[\sqrt{2}],$$

and the Hamiltonian per site is

$$\frac{H}{N} = \frac{1}{N}\sum_{k,\sigma} \varepsilon_k c^\dagger_{k\sigma} c_{k\sigma} + \frac{U}{N^2}\sum_{q,k,k'} c^\dagger_{k\uparrow} c^\dagger_{q-k,\downarrow} c_{q-k',\downarrow} c_{k'\uparrow}.$$

As a convention check, the sum of the $28$ lowest $\varepsilon_k$ times $2/64$ gives $-1.58210678$ (matching `-1.58211`), and adding $U (28/64)^2 = 49/32 = 1.53125$ gives $-0.05085678$ (matching `-0.05085`).

---

## Proof of the Lower Bound ($\varepsilon_0 \ge -1.0074875384 \ge -1.008$)

### 1. Translation-, inversion-, and spin-flip-averaged 2-RDM

Let $|\Psi\rangle$ be any normalized state in the exact sector $N_\uparrow = N_\downarrow = 28$. Let $\bar{\rho}$ be obtained by averaging $|\Psi\rangle\langle\Psi|$ over all $64$ torus translations, spatial inversion $r \mapsto -r$, complex conjugation, the point group $D_4$, and spin flip $\uparrow \leftrightarrow \downarrow$. Every operation preserves $H$ and the sector $(N_\uparrow, N_\downarrow) = (28, 28)$, so $\operatorname{Tr}(\bar{\rho} H) = \langle\Psi|H|\Psi\rangle$.

Define the real, $D_4$-invariant momentum-space 1-RDM and 2-RDM blocks (all indices mod $8$):

- $n_k = \operatorname{Tr}(\bar{\rho}\, c^\dagger_{k\uparrow} c_{k\uparrow}) = \operatorname{Tr}(\bar{\rho}\, c^\dagger_{k\downarrow} c_{k\downarrow})$, with $\sum_k n_k = N_\uparrow = 28$ and $0 \le n_k \le 1$ (Pauli exclusion).
- $P_{\uparrow\downarrow}(q)_{k,k'} = \operatorname{Tr}(\bar{\rho}\, c^\dagger_{k\uparrow} c^\dagger_{q-k,\downarrow} c_{q-k',\downarrow} c_{k'\uparrow}) \succeq 0$ (symmetric and spin-flip invariant: $P_{\uparrow\downarrow}(q)_{q-k,q-k'} = P_{\uparrow\downarrow}(q)_{k,k'}$).
- $P_{\uparrow\uparrow}(q)_{k,k'} = \operatorname{Tr}(\bar{\rho}\, c^\dagger_{k\uparrow} c^\dagger_{q-k,\uparrow} c_{q-k',\uparrow} c_{k'\uparrow}) \succeq 0$ (symmetric and antisymmetric under $k \leftrightarrow q-k$ and $k' \leftrightarrow q-k'$).

By canonical anticommutation relations, the following five families are exact linear images of $(n, P_{\uparrow\downarrow}, P_{\uparrow\uparrow})$ and are positive semidefinite for every physical state:

1. **Opposite-spin 2-hole ($Q_{\uparrow\downarrow}$):**
   $$Q_{\uparrow\downarrow}(q)_{k,k'} = P_{\uparrow\downarrow}(q)_{k,k'} + \delta_{k,k'}(1 - n_k - n_{q-k}) \succeq 0.$$
2. **Spin-flip particle-hole ($G_{\text{sf}}$):**
   $$G_{\text{sf}}(q)_{k,k'} = \delta_{k,k'} n_{k+q} - P_{\uparrow\downarrow}(k+k'+q)_{k+q,\,k'+q} \succeq 0.$$
3. **Same-spin 2-hole ($Q_{\uparrow\uparrow}$):**
   $$Q_{\uparrow\uparrow}(q)_{k,k'} = P_{\uparrow\uparrow}(q)_{k,k'} + (\delta_{k,k'} - \delta_{k,q-k'})(1 - n_k - n_{q-k}) \succeq 0.$$
4. **Charge and spin-$z$ particle-hole ($G_+, G_-$):** setting
   $$G_{\uparrow\uparrow}(q)_{k,k'} = \delta_{k,k'} n_{k+q} + P_{\uparrow\uparrow}(k+k'+q)_{k+q,\,k}, \qquad X(q)_{k,k'} = P_{\uparrow\downarrow}(k+k'+q)_{k+q,\,k},$$
   we have $G_\pm(q) = G_{\uparrow\uparrow}(q) \pm X(q) \succeq 0$, since
   $$G_\pm(q)_{k,k'} = \frac{1}{2}\operatorname{Tr}\!\left(\bar{\rho}\,(c^\dagger_{k+q,\uparrow} c_{k\uparrow} \pm c^\dagger_{k+q,\downarrow} c_{k\downarrow})(c^\dagger_{k',\uparrow} c_{k'+q,\uparrow} \pm c^\dagger_{k',\downarrow} c_{k'+q,\downarrow})\right).$$

Furthermore, in the exact sector $N_\uparrow = N_\downarrow = 28$, we have the exact trace identities:

- $\sum_q \operatorname{Tr}(P_{\uparrow\downarrow}(q)) = N_\uparrow^2 = 784$,
- $\sum_q \operatorname{Tr}(Q_{\uparrow\downarrow}(q)) = (N - N_\uparrow)^2 = 1296$,
- $\sum_q \operatorname{Tr}(G_{\text{sf}}(q)) = N_\uparrow(N - N_\uparrow) = 1008$,
- $\sum_q \operatorname{Tr}(P_{\uparrow\uparrow}(q)) = N_\uparrow(N_\uparrow - 1) = 756$,
- $\sum_q \operatorname{Tr}(Q_{\uparrow\uparrow}(q)) = (N - N_\uparrow)(N - N_\uparrow - 1) = 1260$,
- $\sum_q \operatorname{Tr}(G_+(q) + G_-(q)) = 2\sum_q \operatorname{Tr}(G_{\uparrow\uparrow}(q)) = 2 N_\uparrow(N - N_\uparrow + 1) = 2072$,
- and $\mathbf{1}^T G_-(0) \mathbf{1} = \frac{1}{2}\operatorname{Tr}(\bar{\rho}\,(N_\uparrow - N_\downarrow)^2) = 0$. Since $G_-(0) \succeq 0$, this forces $G_-(0)\mathbf{1} = 0$, so every eigenvector of $G_-(0)$ with positive eigenvalue lies in $\mathbf{1}^\perp$.

(Every identity, symmetry, and trace formula above is independently verified against exact Fock-space diagonalization in `work/verify_independent.py`.)

### 2. Exact weak-duality certificate

Write the seven linear images as $L_0 = P_{\uparrow\downarrow}$, $L_1 = Q_{\uparrow\downarrow}$, $L_2 = G_{\text{sf}}$, $L_3 = P_{\uparrow\uparrow}$, $L_4 = Q_{\uparrow\uparrow}$, $L_5 = G_+$, $L_6 = G_-$. Given any $D_4$-invariant real symmetric dual matrices $Y_1, Y_2, Y_4, Y_5, Y_6$ (with $Y_1$ spin-flip invariant and $Y_4$ antisymmetric) and scalars $\lambda_{P_{\uparrow\downarrow}}, \lambda_{P_{\uparrow\uparrow}} \in \mathbb{R}$, define the exact adjoint maps:

$$(\mathcal{M}_1^T Y)(q', a, b) = Y(a+b-q',\, q'-b,\, q'-a), \qquad (\mathcal{M}_2^T Y)(q', a, b) = Y(a-b,\, b,\, q'-a),$$

and reconstruct $Y_0$ and $Y_3$ **exactly** in integer arithmetic (at scale $S_{\text{EX}} = 2^{47}$):

$$Y_0 = \frac{U}{N^2}\mathbf{1}\mathbf{1}^T + \lambda_{P_{\uparrow\downarrow}} I - \operatorname{sym}_{P_{\uparrow\downarrow}}\!\bigl(Y_1 - \mathcal{M}_1^T Y_2 + \mathcal{M}_2^T(Y_5 - Y_6)\bigr),$$
$$Y_3 = \lambda_{P_{\uparrow\uparrow}} I_{S_{uu}} - \operatorname{antisym}_{P_{\uparrow\uparrow}}\!\bigl(Y_4 + \mathcal{M}_2^T(Y_5 + Y_6)\bigr),$$

where $I_{S_{uu}} = \operatorname{antisym}(I)$ satisfies $\langle I_{S_{uu}}, P_{\uparrow\uparrow}\rangle = 2\sum_{q,k} P_{\uparrow\uparrow}(q)_{k,k} = 2 N_\uparrow(N_\uparrow - 1)$.

Then the $P_{\uparrow\downarrow}$ and $P_{\uparrow\uparrow}$ terms match identically:

$$\frac{1}{N}\langle H\rangle - \sum_{i=0}^6 \langle Y_i, L_i\rangle = -C_0 - \lambda_{P_{\uparrow\downarrow}} N_\uparrow^2 - 2\lambda_{P_{\uparrow\uparrow}} N_\uparrow(N_\uparrow - 1) + \sum_{k=0}^{63} \left(\frac{2}{N}\varepsilon_k - b_k\right) n_k,$$

where $C_0$ and $b_k$ are the exact constant and $n_k$-linear terms from $D_{Q_{ud}}, D_{Q_{uu}}, D_G$. If $\delta_0, \dots, \delta_6 \ge 0$ satisfy:

- $Y_i(q) + \delta_i I \succ 0$ for all $q$ and $i \in \{0, 1, 2, 5\}$, and for $q \ne 0$ when $i = 6$;
- $Y_i(q)|_{\mathcal{A}_{uu}} + \delta_i I \succ 0$ for all $q$ and $i \in \{3, 4\}$ (checked via the exact integer reduced matrix $M_{\text{red}}[p,r] = 2 M[k_p, k_r]$ on pairs $k < q-k$);
- $B_0^T (Y_6(0) + \delta_6 I) B_0 \succ 0$ on $\mathbf{1}^\perp$, using the exact integer basis $B_0 = [e_0 - e_k]_{k=1}^{63}$ with Gram matrix $G_0 = B_0^T B_0 = I_{63} + \mathbf{1}\mathbf{1}^T$;

then setting $\delta_{56} = \max(\delta_5, \delta_6)$ gives the exact proved lower bound

$$\varepsilon_0 \ge -C_0 - \lambda_{P_{\uparrow\downarrow}} N_\uparrow^2 - 2\lambda_{P_{\uparrow\uparrow}} N_\uparrow(N_\uparrow - 1) + \sum_{j=1}^{28} \left(\frac{2}{N}\varepsilon - b\right)_{(j)} - \text{pen}(\delta),$$

where $(\cdot)_{(j)}$ denotes the $j$-th smallest component over $k \in \{0,\dots,63\}$ and

$$\text{pen}(\delta) = \delta_0 N_\uparrow^2 + \delta_1 (N - N_\uparrow)^2 + \delta_2 N_\uparrow(N - N_\uparrow) + \delta_3 N_\uparrow(N_\uparrow - 1) + \delta_4 (N - N_\uparrow)(N - N_\uparrow - 1) + 2\delta_{56} N_\uparrow(N - N_\uparrow + 1).$$

### 3. Zero-trust pure-Python certification

The ADMM solver (`max_iter = 2200`, `rho = 0.01`, `alpha_relax = 1.7`) is completely untrusted: it only generates candidate dual blocks. `certify_pqg_lower_bound` quantizes the $15$ $D_4$-orbit representative blocks to exact dyadic integers ($S_{\text{IN}} = 2^{38}$), symmetrizes them in exact integer arithmetic ($S_{\text{MAT}} = 2^{44}$), reconstructs $Y_0, Y_3$ with zero rounding ($S_{\text{EX}} = 2^{47}$), and certifies every single block strictly positive definite via **pure-Python fixed-point integer interval Cholesky** (`math.isqrt`, floor/ceil division at scale $S_C = 2^{120}$, zero floating-point arithmetic, zero BLAS trust). By $D_4$ permutation congruence, certifying the $15$ orbit representatives proves positive definiteness for all $64$ momenta $q$. The dispersion $\frac{2}{N}\varepsilon_k \in \frac{1}{32}\mathbb{Z}[\sqrt{2}]$ is lower-enclosed via `math.isqrt(2 * S_EX^2)`.

---

## Proof of the Upper Bound ($\varepsilon_0 \le -0.6479321655 \le -0.6478$)

### 1. Exact correlated Slater determinant ansatz

Let $C_\uparrow, C_\downarrow \in \mathbb{R}^{64 \times 28}$ be two matrices with **exact orthonormal columns** $C_\sigma^T C_\sigma = I_{28}$, defining the normalized Slater determinant $|\Phi_0\rangle = |\Phi_\uparrow\rangle \otimes |\Phi_\downarrow\rangle$ in the exact sector $N_\uparrow = N_\downarrow = 28$, with 1-RDMs $P_\sigma = C_\sigma C_\sigma^T$, $Q_\sigma = I_{64} - P_\sigma$, and local densities $\nu_i = (P_\uparrow)_{ii}$, $\delta_i = (P_\downarrow)_{ii}$.

For any real vector $\alpha \in \mathbb{R}^{64}$, define the diagonal fluctuation operator

$$\hat{A} = \sum_{i=1}^{64} \alpha_i (n_{i\uparrow} - \nu_i)(n_{i\downarrow} - \delta_i).$$

Since $\hat{A}$ commutes with both $N_\uparrow$ and $N_\downarrow$, the trial state $|\Psi\rangle = |\Phi_0\rangle + \hat{A}|\Phi_0\rangle$ lies strictly in the exact sector $N_\uparrow = N_\downarrow = 28$ (and $\langle\Phi_0|\hat{A}|\Phi_0\rangle = 0$ identically).

Decompose $H = H_{\text{HF}} + \hat{W}$ with $F_\uparrow = T + U\operatorname{diag}(\delta)$, $F_\downarrow = T + U\operatorname{diag}(\nu)$, $H_{\text{HF}} = \sum_{ij}(F_\uparrow)_{ij}c^\dagger_{i\uparrow}c_{j\uparrow} + \sum_{ij}(F_\downarrow)_{ij}c^\dagger_{i\downarrow}c_{j\downarrow} - U\sum_i \nu_i \delta_i$, and $\hat{W} = U\sum_i (n_{i\uparrow}-\nu_i)(n_{i\downarrow}-\delta_i)$. By Wick's theorem for Slater determinants (holding for **any** orthonormal $C_\uparrow, C_\downarrow$, whether or not they satisfy the UHF equations):

- $E_0^{\text{HF}} = \langle\Phi_0|H|\Phi_0\rangle = \operatorname{Tr}(T(P_\uparrow + P_\downarrow)) + U\sum_i \nu_i \delta_i$,
- $K_\sigma[i,j] = \langle\Phi_0|\delta n_{i\sigma}\delta n_{j\sigma}|\Phi_0\rangle = (P_\sigma)_{ij}(Q_\sigma)_{ij}$,
- $\langle\Phi_0|\hat{A}^2|\Phi_0\rangle = \alpha^T (K_\uparrow \circ K_\downarrow)\alpha$,
- $\langle\Phi_0|\hat{A} H|\Phi_0\rangle = U\,\alpha^T (K_\uparrow \circ K_\downarrow)\mathbf{1}$ (since $\langle\delta n_{i\uparrow} F_\uparrow\rangle \langle\delta n_{j\downarrow}\rangle = 0$),
- $\langle\Phi_0|\hat{A}(H_{\text{HF}} - E_0^{\text{HF}})\hat{A}|\Phi_0\rangle = \alpha^T M_F \alpha$, with
  $$M_F = K_\downarrow \circ \bigl((Q_\uparrow F_\uparrow Q_\uparrow)\circ P_\uparrow - (P_\uparrow F_\uparrow P_\uparrow)\circ Q_\uparrow\bigr) + K_\uparrow \circ \bigl((Q_\downarrow F_\downarrow Q_\downarrow)\circ P_\downarrow - (P_\downarrow F_\downarrow P_\downarrow)\circ Q_\downarrow\bigr),$$
- $C_\sigma^{(3)}[i,j,k] = \langle\Phi_0|\delta n_{i\sigma}\delta n_{j\sigma}\delta n_{k\sigma}|\Phi_0\rangle = (P_\sigma)_{ij}(Q_\sigma)_{jk}(Q_\sigma)_{ki} - (Q_\sigma)_{ij}(P_\sigma)_{jk}(P_\sigma)_{ki}$,
- $\langle\Phi_0|\hat{A}\hat{W}\hat{A}|\Phi_0\rangle = U \sum_{i,j,k} \alpha_i \alpha_j C_\uparrow^{(3)}[i,j,k] C_\downarrow^{(3)}[i,j,k]$.

By the Rayleigh–Ritz principle,

$$\varepsilon_0 \le \frac{1}{64}\,\frac{E_0^{\text{HF}}(1 + \langle\hat{A}^2\rangle) + 2\langle\hat{A}H\rangle + \langle\hat{A}(H_{\text{HF}}-E_0^{\text{HF}})\hat{A}\rangle + \langle\hat{A}\hat{W}\hat{A}\rangle}{1 + \langle\hat{A}^2\rangle}.$$

### 2. Zero-trust polar-Neumann exact integer interval evaluation

The untrusted UHF solver (at $U_{\text{eff}} = 6.8$, Néel seed) produces candidate matrices $\tilde{C}_\uparrow, \tilde{C}_\downarrow \in \mathbb{R}^{64\times 28}$ and optimal weights $\alpha \in \mathbb{R}^{64}$. Quantizing $\tilde{C}_\sigma$ to exact integers scaled by $2^{40}$, we define the **mathematically exact** orthonormal matrix $C_\sigma = \tilde{C}_\sigma (\tilde{C}_\sigma^T \tilde{C}_\sigma)^{-1/2}$, whose exact 1-RDM is $P_\sigma = \tilde{C}_\sigma (I - E)^{-1} \tilde{C}_\sigma^T$ where $E = I_{28} - \tilde{C}_\sigma^T \tilde{C}_\sigma$ satisfies $\|E\|_2 \le \|E\|_\infty = \eta \approx 1.12 \times 10^{-11} < 1/2$. Using the exact Neumann remainder bound $\|(I - E)^{-1} - (I + E)\|_2 \le \eta^2 / (1 - \eta) \approx 1.26 \times 10^{-22}$,

$$\bigl|(P_\sigma)_{ij} - (\tilde{C}_\sigma(I + E)\tilde{C}_\sigma^T)_{ij}\bigr| \le \|\tilde{C}_{\sigma,i}\|_2 \|\tilde{C}_{\sigma,j}\|_2\,\frac{\eta^2}{1 - \eta}.$$

All subsequent operations ($P_\sigma, Q_\sigma, K_\sigma, E_0^{\text{HF}}, \langle\hat{A}^2\rangle, \langle\hat{A}H\rangle, M_F, C_\sigma^{(3)}, M_W$, and the final Rayleigh quotient) are executed in **pure-Python fixed-point integer interval arithmetic** (scale $S = 2^{100}$), rounding the final fraction strictly upward toward $+\infty$.

---

## Reproducibility and Verification

```bash
python3 -I run.py
```

- Uses only Python standard library + `numpy==2.2.6` (exact certification itself is pure Python `int`).
- Deterministic (zero randomness); runtime ~`95 s` (`< 600 s`), peak RSS ~`348 MB` (`< 2 GB`).
- Fail-safe fallback on any unexpected error: `{"interval": ["-1.58211", "-0.05085"]}`.
- Output format: progress diagnostics to `stderr`, final line `{"interval": [lo, hi]}` to `stdout`.
- `claim.json` adds a small outward cross-platform BLAS safety margin (`-1.008` below `-1.0074875384`, `-0.6478` above `-0.6479321655`).
- Verified by `work/verify_independent.py` (zero code reuse, exact $2\times 2$ Fock-space ED checks of all 7 2-RDM identities and correlated-Slater Wick formulas, exact 262,144-triple $M_1/M_2$ adjoint check, 50-digit `mpmath.iv` dispersion and Cholesky checks, and 5 negative controls NC1–NC5).
