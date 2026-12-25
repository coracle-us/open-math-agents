# Certified Lower Bound on the Bond Percolation Threshold of the Simple Cubic Lattice

This submission proves the rigorous rational enclosure

$$p_c^{\mathrm{bond}}(\mathbb{Z}^3) \in [0.2232,\; 0.3473] = \left[\frac{2232}{10000},\; \frac{3473}{10000}\right]$$

for the bond percolation threshold $p_c^{\mathrm{bond}}(\mathbb{Z}^3) = \sup\{p : \theta(p) = 0\}$ of the simple cubic lattice $\mathbb{Z}^3$.

- **Lower bound ($0.2232$):** Proved completely from scratch in exact integer arithmetic by `run.py` (no precomputed certificates). This strictly improves:
  - the refereed bound $1 / \mu_3 \ge 1 / 4.7387 > 0.21103$ (Pönitz & Tittmann, EJC 7, 2000) by more than **$+0.0121$**,
  - the preprint bound $1 / 4.73195 \approx 0.21133$ (Qiu, [arXiv:2611.31872](https://arxiv.org/abs/2611.31872)) by **$+0.01187$**, and
  - even the unreviewed transfer-matrix claim `0.22251` mentioned in the problem statement by **$+0.00069$**.
- **Upper bound ($0.3473$):** Refereed bound $p_c^{\mathrm{bond}}(\mathbb{Z}^3) \le 2\sin(\pi/18) \approx 0.3472964$ (Yu & Wierman, *J. Appl. Probab.* 58, 2021; Gomes, Pereira & Sanchis, [arXiv:2106.10388](https://arxiv.org/abs/2106.10388)), explicitly permitted by the problem specification.

## Proof

Let $p = 2232 / 10000 \in (0, 1/2)$. Define the axis map $\mathrm{ax}(\pm e_1) = 0$, $\mathrm{ax}(\pm e_2) = 1$, $\mathrm{ax}(\pm e_3) = 2$ on the six unit steps of $\mathbb{Z}^3$.

### 1. Canonical Shortest Open Path

For any bond configuration $\omega \in \{0, 1\}^{E(\mathbb{Z}^3)}$ and any vertex $x \in \mathbb{Z}^3$ reachable from $0$ by an open path, select the unique **canonical shortest open path** $\gamma = (v_0, v_1, \dots, v_L)$ from $v_0 = 0$ to $v_L = x$ by:
1. minimizing the graph length $L$ among all open paths from $0$ to $x$,
2. minimizing the axis tuple $(\mathrm{ax}(d_0), \mathrm{ax}(d_1), \dots, \mathrm{ax}(d_{L-1}))$ lexicographically (where $d_i = v_{i+1} - v_i$), and
3. breaking any remaining tie (which can only involve opposite signs of the same axis, never orthogonal directions) by a fixed global direction order.

Let $\Gamma_L$ be the set of all simple paths of length $L$ starting at $v_0 = 0$. By the union bound,

$$\mathbb{P}_p(0 \leftrightarrow \partial B_L(0)) \le \sum_{\gamma \in \Gamma_L} \mathbb{P}_p(\gamma \text{ is canonical}).$$

### 2. Disjoint Edge Decomposition

Fix $\gamma = (v_0, \dots, v_L) \in \Gamma_L$. Partition the edges of $\mathbb{Z}^3$ incident to $\gamma$ into three pairwise disjoint families:
1. **Path edges** $P(\gamma) = \{\{v_i, v_{i+1}\} : 0 \le i < L\}$ — all $L$ must be **open** (probability $p^L$).
2. **Direct chords** $C_1(\gamma) = \{\{v_a, v_b\} \in E(\mathbb{Z}^3) : b - a \ge 3\}$ — all must be **closed** (probability $(1-p)^{|C_1(\gamma)|}$), since any open chord strictly shortens $\gamma$. (By bipartiteness of $\mathbb{Z}^3$, no pair with $b - a = 2$ is adjacent.)
3. **Exterior vertex stars** $E_w(\gamma) = \{\{w, v_a\} : a \in N_\gamma(w)\}$ for each $w \in \mathbb{Z}^3 \setminus \gamma$, where $N_\gamma(w) = \{a \in \{0, \dots, L\} : w \sim v_a\}$.

Every edge in $P(\gamma) \cup C_1(\gamma)$ has both endpoints in $\gamma$, whereas every edge in $E_w(\gamma)$ has one endpoint equal to $w \notin \gamma$ and one in $\gamma$. Thus $P(\gamma)$, $C_1(\gamma)$, and $\{E_w(\gamma)\}_{w \notin \gamma}$ are **strictly pairwise disjoint**, and by edge independence:

$$\mathbb{P}_p(\gamma \text{ is canonical}) \le p^L \cdot (1 - p)^{|C_1(\gamma)|} \cdot \prod_{w \in \mathbb{Z}^3 \setminus \gamma} \mathbb{P}_p\big(E_w^{\mathrm{ok}}(\gamma)\big).$$

Here $E_w^{\mathrm{ok}}(\gamma)$ is the event that no **bad pair** $(a, b)$ ($a < b$, $a, b \in N_\gamma(w)$) has both $\{w, v_a\}$ and $\{w, v_b\}$ open, where $(a, b)$ is called *bad* if either:
- **(i) 2-step shortcut:** $b - a \ge 4$ (replacing $v_a \cdots v_b$ by $v_a - w - v_b$ strictly shortens $\gamma$), or
- **(ii) Lex corner:** $b = a + 2$, $w = v_a + d_{a+1}$, and $\mathrm{ax}(d_{a+1}) < \mathrm{ax}(d_a)$ (replacing $(v_a, v_{a+1}, v_{a+2})$ by $(v_a, w, v_{a+2})$ preserves length $L$ and strictly improves the axis tuple; if the resulting path self-intersects, deleting the loop produces a strictly shorter open path, again a contradiction).

### 3. Telescoping Lemma for $E_w^{\mathrm{ok}}(\gamma)$

Sort $N_\gamma(w) = \{a_1 < \dots < a_r\}$ and set $S_j = \{a_1, \dots, a_j\}$. Factoring

$$\mathbb{P}_p(E_w^{\mathrm{ok}}(\gamma)) = \prod_{j=1}^r \frac{\mathbb{P}_p(E_w(S_j))}{\mathbb{P}_p(E_w(S_{j-1}))},$$

fix any step $b = a_j$ with $S' = S_{j-1}$, and let $A = \{a \in S' : (a, b) \text{ is bad}\}$, $B = S' \setminus A$. Assume $A \ne \emptyset$. By bipartiteness of $\mathbb{Z}^3$, all elements of $N_\gamma(w)$ have the same parity, so every $a \in S'$ with $a \le b - 4$ belongs to $A$; hence $B \subseteq \{b - 2\}$.

Since edge $\{w, v_b\}$ is independent of $S'$,

$$\frac{\mathbb{P}_p(E_w(S' \cup \{b\}))}{\mathbb{P}_p(E_w(S'))} = 1 - p\big(1 - \mathbb{P}_p(\text{all of } A \text{ closed} \mid E_w(S'))\big).$$

Choose any $a_0 \in A$, set $A' = A \setminus \{a_0\}$, and condition on the event $F = \{\text{all of } A' \text{ closed}\}$. On $F^c$, $\mathbb{P}_p(\text{all of } A \text{ closed} \mid F^c, E_w(S')) = 0$. On $F$, only $a_0$ and (possibly) $b - 2$ remain active:
- **Case 1 ($B = \emptyset$):** $E_w(S')$ imposes no constraint on $a_0$ on $F$, so $\mathbb{P}_p(a_0 \text{ closed} \mid F, E_w(S')) = 1 - p$. Hence the ratio is at most
  $$\rho_1(p) = 1 - p^2.$$
- **Case 2 ($B = \{b - 2\}$):** On $F$, $E_w(S')$ either imposes no constraint on $\{a_0, b-2\}$ (giving $\mathbb{P}_p(a_0 \text{ closed}) = 1 - p < 1/(1+p)$) or forbids both from being open (giving $\mathbb{P}_p(a_0 \text{ closed}) = \frac{(1-p)^2 + p(1-p)}{(1-p)^2 + 2p(1-p)} = \frac{1}{1+p}$). Hence the ratio is at most
  $$\rho_2(p) = 1 - \frac{p^2}{1 + p}.$$

In particular, $\mathbb{P}_p(E_w^{\mathrm{ok}}(\gamma)) \le \prod_{b} \rho(b, w)$ where $\rho(b, w) = \rho_1(p)$ if $b - 2 \notin B$ and $\rho_2(p)$ if $b - 2 \in B$, and any factor may be replaced by $1$ when omitted.

### 4. Finite-Memory Transfer Matrix and Exact Collision Accounting

Keep the last $m = 9$ steps $(d_{i-m}, \dots, d_{i-1})$ in memory (with cutoff $m_c = 9$ for direct chords and $m_w = 6$ for $W_2$ bad pairs). Since all 8 sign flips $\mathbb{Z}_2^3 = \{\pm 1\}^3$ preserve adjacency, Manhattan distances, and the axis function $\mathrm{ax}(\cdot)$, canonicalizing states under $\mathbb{Z}_2^3$ produces a finite directed graph with **$S = 302{,}674$** states.

At each transition stepping from $v_{i-1}$ to $v_i$ (rejecting any step revisiting a vertex in memory):
1. **Delayed $W_2$ emission at $b = i - 1$:** For each neighbor $w \sim v_b$ not in $\{v_{\max(0, i-1-m)}, \dots, v_{i-1}, v_i\}$, if $w$ has a known bad pair $(a, b)$ with $a \in [\max(0, b - m_w), b - 4]$ or the lex-corner pair $(b - 2, b)$, emit factor $\rho_1(p)$ (if $w$ is not non-badly adjacent to $v_{b-2}$) or $\rho_2(p)$ (otherwise). Because $w \ne v_{i-1}, v_i$ is explicitly checked and $\mathbb{Z}^3$ is bipartite, $\mathrm{emit}(b, w)$ can never touch a path edge.
2. **Direct chords $C_1$ at step $i$:** For each $k \in [\max(0, i - m_c), i - 3]$ with $v_k \sim v_i$:
   - If step $k$ is guaranteed *not* to have emitted $\mathrm{emit}(k, v_i)$ (i.e., $k - m_w \ge \max(0, i - 1 - m)$ and no vertex $v_a$ in memory triggers a gap-$\ge 4$ or lex-corner bad pair with $(k, v_i)$), emit $(1 - p)$.
   - Otherwise, emit $1 / (1 + p)$.

**Zero-double-counting check for every edge $e$:**
- *Path edge $e \in P(\gamma)$:* never charged by either rule.
- *Exterior edge $e = \{w, v_b\}$ with $w \notin \gamma$:* charged at most once, by $\mathrm{emit}(b, w)$, bounded by the telescoping lemma.
- *Chord $e = \{v_k, v_i\} \in C_1(\gamma)$ ($i - k \ge 3$):*
  - If $3 \le i - k \le m$: $\mathrm{emit}(i, v_k)$ never fires (since $v_k$ is in memory at step $i+1$). If $\mathrm{emit}(k, v_i)$ fired, then $\mathrm{chord}(k, i) = 1/(1+p)$, and the product is $\ge (1 - p^2) / (1 + p) = 1 - p$. If $\mathrm{emit}(k, v_i)$ did not fire, $\mathrm{chord}(k, i) \in \{1 - p, 1/(1+p)\}$, both $\ge 1 - p$.
  - If $i - k \ge m + 1$: $\mathrm{chord}(k, i)$ never fires, and at most $\mathrm{emit}(k, v_i)$ and $\mathrm{emit}(i, v_k)$ both fire. Their product is $\ge (1 - p^2)^2 > 1 - p$ for all $p \in (0, 1/2]$, since $(1 - p^2)^2 - (1 - p) = p(1 - 2p + p^3) > 0$.

(The very last vertex $b = L$ emits no $W_2$ charge because $v_{L+1}$ does not exist; omitting it only increases the upper bound.)

### 5. Exact Integer Certificate Implies $\theta(p) = 0$

In `run.py`, each exact transition weight $w_{s,d}(p) = p(1-p)^{e_1}(1+p)^{-e_{\mathrm{inv}}}(1-p^2)^{e_{2a}}(1 - p^2/(1+p))^{e_{2b}}$ (57 distinct exponent tuples) is rounded **upward** in exact `fractions.Fraction` arithmetic to an integer $W_{s,d} = \lceil 10^9 \cdot w_{s,d}(p) \rceil$. A positive integer vector $Y \in \mathbb{Z}^S$ is computed and audited in overflow-guarded `int64` arithmetic (verifying $6 \cdot \max W \cdot \max Y < 2^{62}$ and $10^9 \cdot \max Y < 2^{62}$) to satisfy

$$Y_s \ge 10^6 \qquad \text{and} \qquad \sum_{d=0}^5 W_{s,d}\, Y_{\mathrm{to}(s,d)} \le 10^9 (Y_s - 1) \qquad \forall s.$$

Dividing by $10^9 Y_{\max}$ gives $\sum_d w_{s,d}(p) Y_{\mathrm{to}(s,d)} \le \lambda Y_s$ with $\lambda = 1 - 1 / \max_s Y_s < 1$. By induction on $L$,

$$\mathbb{P}_p(0 \leftrightarrow \partial B_L(0)) \le \frac{Y_{s_0}}{\min_s Y_s} \cdot \lambda^L \xrightarrow{L \to \infty} 0,$$

proving $\theta(p) = 0$ and hence $p_c^{\mathrm{bond}}(\mathbb{Z}^3) \ge 2232 / 10000 = 0.2232$.

## Reproduction

```bash
uv run --offline --no-project --with numpy==2.2.6 python3 -I run.py
```

Outputs on stdout in ~3 seconds (well within the 600 s limit):

```json
{"interval": ["0.2232", "0.3473"]}
```

## References

1. A. Pönitz and P. Tittmann, *Improved upper bounds for self-avoiding walks in $\mathbb{Z}^d$*, Electron. J. Combin. 7 (2000) R21.
2. G. Yu and J. C. Wierman, *An upper bound for the bond percolation threshold of the cubic lattice by a growth process approach*, J. Appl. Probab. 58 (2021) 831–847.
3. P. A. Gomes, A. Pereira, and R. Sanchis, *Upper bounds for critical probabilities in Bernoulli percolation models*, [arXiv:2106.10388](https://arxiv.org/abs/2106.10388) (2021).
4. Z. Wang, Z. Zhou, G. Zhang, T. M. Garoni, and Y. Deng, *Geometric properties of percolation clusters in three dimensions*, [arXiv:1302.0421](https://arxiv.org/abs/1302.0421) ($p_c \approx 0.24881182$).
