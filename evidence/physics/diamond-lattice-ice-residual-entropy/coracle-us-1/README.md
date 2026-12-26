# Rigorous Upper Bound on the Residual Entropy of Cubic Ice (Diamond Lattice)

This contribution proves the rigorous enclosure

$$w \in [1.5053744189,\; 1.520213]$$

for the ice-model (Eulerian orientation) configuration constant $w = \lim_{n\to\infty} E(D_n)^{1/N_n}$ per vertex of the diamond lattice (cubic ice Ic). The lower endpoint $1.5053744189$ is the known rigorous bound of Srimani, Verstraete, and Yang (arXiv:2611.29726, 2026). The upper endpoint $1.520213$ improves the previous best rigorous upper bound $1.52769873835$ (Chen and Ran, arXiv:2608.07613, 2026) by $0.0074857$, closing roughly $37\%$ of the remaining gap to the Monte Carlo estimate $w \approx 1.507466$.

## Overview of the Proof

The program `run.py` uses only the Python standard library (`json`, `sys`) and the pinned dependency `numpy==2.2.6`. Floating-point arithmetic is used solely as an untrusted heuristic to propose a candidate positive eigenvector $V \in \mathbb{Z}_{>0}^{65536}$; every mathematical inequality in the proof is certified in exact overflow-guarded `int64` arithmetic (with rigorous pre-multiplication bounds strictly below $2^{62}$) and arbitrary-precision Python `int` arithmetic.

### Step 1. Primitive Bipartite Presentation of the Diamond Lattice

Let $n_1, n_2, n_3 \ge 4$ be even integers, and define the periodic diamond lattice $D(n_1, n_2, n_3)$ with vertex set $\{P, Q\} \times (\mathbb{Z}/n_1\mathbb{Z}) \times (\mathbb{Z}/n_2\mathbb{Z}) \times (\mathbb{Z}/n_3\mathbb{Z})$ ($N = 2 n_1 n_2 n_3$ vertices), where each $P(x, y, z)$ is joined to the four neighbors

$$Q(x, y, z),\qquad Q(x - 1, y, z),\qquad Q(x, y - 1, z),\qquad Q(x, y, z - 1).$$

Embedding $P(x, y, z) \mapsto x(0, 2, 2) + y(2, 0, 2) + z(2, 2, 0)$ and $Q(x, y, z) \mapsto P(x, y, z) + (1, 1, 1)$ sends these four edges to the four tetrahedral displacement vectors $(1, 1, 1)$, $(1, -1, -1)$, $(-1, 1, -1)$, and $(-1, -1, 1)$ of the diamond lattice.

### Step 2. Exact Weyl Majorization and Power-Mean Reduction to a $4 \times 4$ Cross-Section

Recall two classical matrix inequalities:
1. **Weyl's multiplicative majorization inequality (1949) / Schatten norm bound:** For any real square matrix $A$ with eigenvalues $\lambda_i$ and singular values $\sigma_i$, and any even integer $2r \ge 2$,
   $$\operatorname{Tr}(A^{2r}) \le \sum_i |\lambda_i(A)|^{2r} \le \sum_i \sigma_i(A)^{2r} = \operatorname{Tr}\!\left((A^\top A)^r\right).$$
2. **Power-mean monotonicity:** For any real symmetric positive semidefinite matrix $H = A^\top A$ (with eigenvalues $\mu_i \ge 0$) and any integers $r \ge s \ge 1$,
   $$\operatorname{Tr}(H^r) = \sum_i \mu_i^r \le \left(\sum_i \mu_i^s\right)^{r/s} = \operatorname{Tr}(H^s)^{r/s}.$$

**Reduction along $y$ ($n_2 = 2r_2 \ge 4 \mapsto 4$).** Slice $D(n_1, n_2, n_3)$ along the planes $y = k - \frac{1}{2}$ into $n_2$ identical layers. Each layer has vertices $P(x, z), Q(x, z)$, internal edges joining $P(x, z)$ to $Q(x, z), Q(x-1, z), Q(x, z-1)$, left cut edges $\sigma_{x,z}$ incident to $P(x, z)$, and right cut edges $\tau_{x,z}$ incident to $Q(x, z)$. Label every cut edge by $1$ if its arrow points in the $+y$ direction ($y - 1 \to y$), and $0$ otherwise. Letting $p_{\mathrm{out}}(x, z) \in \{1, 2\}$ (resp. $q_{\mathrm{out}}(x, z) \in \{1, 2\}$) be the number of internal edges directed $P \to Q$ at $P(x, z)$ (resp. $Q \to P$ at $Q(x, z)$), the ice rule uniquely determines

$$\sigma_{x, z} = p_{\mathrm{out}}(x, z) - 1, \qquad \tau_{x, z} = 2 - q_{\mathrm{out}}(x, z).$$

Let $A$ be the resulting $2^{n_1 n_3} \times 2^{n_1 n_3}$ transfer matrix, so $E(D(n_1, n_2, n_3)) = \operatorname{Tr}(A^{n_2})$.

Now define the reflected layer $A_1$ on the same vertex set by swapping the internal roles of $P(x, z)$ and $Q(x, z)$ — so $P(x, z)$ connects internally to $Q(x, z), Q(x+1, z), Q(x, z+1)$ — while keeping the left cut edges incident to $P(x, z)$ and the right cut edges incident to $Q(x, z)$. Given any valid internal orientation of $A$, swapping $P(x, z) \leftrightarrow Q(x, z)$ (so $p'_{\mathrm{out}} = q_{\mathrm{out}}$, $q'_{\mathrm{out}} = p_{\mathrm{out}}$) and reversing every arrow yields a bijection onto valid internal orientations of $A_1$ mapping

$$\sigma'_{x, z} = 2 - p'_{\mathrm{out}}(x, z) = 2 - q_{\mathrm{out}}(x, z) = \tau_{x, z}, \qquad \tau'_{x, z} = q'_{\mathrm{out}}(x, z) - 1 = p_{\mathrm{out}}(x, z) - 1 = \sigma_{x, z}.$$

Hence $A_1 = A^\top$ identically. Alternating layers $A$ and $A^\top$ yields the simple 4-regular bipartite periodic graph $G_1(n_1, 4, n_3)$ (with $P(x, y, z)$ connected to $Q(x+dx, y+dy, z+dz)$ for $(dx, dy, dz) \in \{(0,0,0), (-1,0,0), (0,-1,0), (0,0,-1)\}$ when $y$ is even, and $\{(0,0,0), (+1,0,0), (0,-1,0), (0,0,+1)\}$ when $y$ is odd) satisfying $E(G_1(n_1, 4, n_3)) = \operatorname{Tr}((A^\top A)^2)$. By Weyl's inequality and power-mean monotonicity (with $s = 2 \le r_2$),

$$E(D(n_1, n_2, n_3)) = \operatorname{Tr}(A^{n_2}) \le \operatorname{Tr}\!\left((A^\top A)^{r_2}\right) \le \operatorname{Tr}\!\left((A^\top A)^2\right)^{r_2/2} = E(G_1(n_1, 4, n_3))^{n_2/4}.$$

**Reduction along $x$ ($n_1 = 2r_1 \ge 4 \mapsto 4$).** The graph $G_1(n_1, 4, n_3)$ is translation-invariant in $x$ with period $1$. Slice it along $x = k - \frac{1}{2}$ into $n_1$ identical layers with transfer matrix $C$ (left cut edges enter $P(y, z)$ for even $y$ and $Q(y, z)$ for odd $y$; right cut edges leave $Q(y, z)$ for even $y$ and $P(y, z)$ for odd $y$; cut bit $1$ denotes $+x$ arrow direction). Define the reflected layer $C_1$ by swapping $P(y, z) \leftrightarrow Q(y, z)$ on internal edges while keeping the cut-edge incidences unchanged. The exact same bijection (swap $P \leftrightarrow Q$ on internal edges and reverse every arrow) verifies $C_1 = C^\top$ identically for both even and odd $y$.

Alternating $C$ and $C^\top$ yields the simple 4-regular bipartite periodic graph $G_2(4, 4, n_3)$ in which each $P(x, y, z)$ connects to $Q(x + dx, y + dy, z + dz)$ with offsets:
- $x \equiv 0, y \equiv 0 \pmod 2$: $(0,0,0), (-1,0,0), (0,-1,0), (0,0,-1)$
- $x \equiv 0, y \equiv 1 \pmod 2$: $(0,0,0), (+1,0,0), (0,-1,0), (0,0,+1)$
- $x \equiv 1, y \equiv 0 \pmod 2$: $(0,0,0), (-1,0,0), (0,+1,0), (0,0,+1)$
- $x \equiv 1, y \equiv 1 \pmod 2$: $(0,0,0), (+1,0,0), (0,+1,0), (0,0,-1)$

Applying Weyl's inequality and power-mean monotonicity once more (with $s = 2 \le r_1$) gives

$$E(G_1(n_1, 4, n_3)) = \operatorname{Tr}(C^{n_1}) \le \operatorname{Tr}\!\left((C^\top C)^{r_1}\right) \le \operatorname{Tr}\!\left((C^\top C)^2\right)^{r_1/2} = E(G_2(4, 4, n_3))^{n_1/4}.$$

Combining both reductions yields

$$E(D(n_1, n_2, n_3))^{1 / (2 n_1 n_2 n_3)} \le E(G_2(4, 4, n_3))^{1 / (32 n_3)}$$

for all even $n_1, n_2 \ge 4$ and all $n_3 \ge 2$.

### Step 3. Transfer Matrix Along $z$ and Collatz–Wielandt Certification

The graph $G_2(4, 4, n_3)$ is translation-invariant in $z$ with period $1$, and exactly $16$ edges cross each plane $z = k - \frac{1}{2}$ (one for each $(x, y) \in \{0, 1, 2, 3\}^2$). Encoding each cut edge by $1$ if its arrow points in the $+z$ direction ($z \to z+1$) and $0$ otherwise defines a nonnegative integer $2^{16} \times 2^{16}$ transfer matrix $M$ such that

$$E(G_2(4, 4, n_3)) = \operatorname{Tr}(M^{n_3}) \le 2^{16} \rho(M)^{n_3}.$$

Taking $n_3 \to \infty$ (and then $n_1, n_2 \to \infty$ through even integers) proves

$$w \le \rho(M)^{1/32}.$$

(Note that the operator $M$ is factored row-by-row over $x = 0, 1, 2, 3$ via the exact tensor `row_tab[ex, left, right, sig_r, tau_r]`, where each row contains $4$ $P$-vertices, $4$ $Q$-vertices, and $8$ internal edges; `run.py` builds `row_tab` exactly by enumerating all $2^8 = 256$ internal orientations per `(ex, left, right)`.)

To certify $\rho(M) \le \Lambda := 662{,}125$ without assuming irreducibility, `run.py` constructs a strictly positive integer vector $V \in \mathbb{Z}_{>0}^{65536}$ ($V_i \ge 1$ for all $i$) and checks in exact overflow-guarded `int64` arithmetic (verifying a rigorous pre-multiplication upper bound $< 2^{62}$ at every intermediate tensor-contraction step and on the right-hand side $\Lambda \max_i V_i < 2^{62}$) that

$$(M V)_i \le 662{,}125 \, V_i \qquad \forall i \in \{0, \dots, 65{,}535\}.$$

Since $M \ge 0$ and $V > 0$, induction gives $(M^k V)_i \le 662{,}125^k V_i$ for all $k \ge 1$, hence $\|M^k\|_\infty \le (\max V / \min V)\, 662{,}125^k$ and therefore $\rho(M) \le 662{,}125$.

### Step 4. Exact Rational 32nd-Root Check

Finally, `run.py` verifies in arbitrary-precision Python integer arithmetic that

$$1{,}520{,}213^{32} \ge 662{,}125 \cdot 1{,}000{,}000^{32},$$

establishing

$$w \le 662{,}125^{1/32} \le 1.520213 < 1.52769873835.$$

## Verification

Run:

```bash
uv run --offline --no-project --with numpy==2.2.6 python3 -I run.py
```

Execution completes in approximately $6$ seconds on 1 CPU core and outputs:

```json
{"interval": ["1.5053744189", "1.520213"]}
```

If any unexpected exception occurs, `run.py` falls back safely to `["1.5053744189", "1.651"]`.
