# Certified Upper Bound on the Growth Constant of Fixed Polyiamonds

This submission proves the rigorous rational enclosure

$$\lambda_T \in [2.8578,\; 3.57294] = \left[\frac{28578}{10000},\; \frac{357294}{100000}\right]$$

for the growth constant $\lambda_T = \lim_{n\to\infty} T(n)^{1/n}$ of fixed polyiamonds (equivalently, site animals of the honeycomb lattice, OEIS [A001420](https://oeis.org/A001420)).

- **Lower bound ($2.8578$):** Refereed bound of V. Bui, *The number of polyiamonds is supermultiplicative*, Electron. J. Combin. 30(4) (2023) P4.38, [arXiv:2304.10077](https://arxiv.org/abs/2304.10077), from supermultiplicativity and $T(75)^{1/75} \ge 2.8578$.
- **Upper bound ($3.57294$):** Proved completely from scratch in pure exact integer arithmetic by `run.py` (no floats, no external libraries, no precomputed certificates). This improves the baseline upper bound of V. Bui, *A short proof of an upper bound on the growth constant of polyiamonds*, [arXiv:2510.06806](https://arxiv.org/abs/2510.06806) ($\lambda_T \le 1 + 2z + 3z^2 = 3.6107186\ldots$ where $2z^3 + z^2 - 1 = 0$, itself just below Barequet, Rote, and Shalah 2019's $3.6108$) by more than **$0.03777$** (from $3.6107186\ldots$ down to $3.57294$).

## Proof

### 1. Dual Honeycomb Brickwork Model and Exact Root Partition

Represent the triangular tiling as cells $(i, j, t) \in \mathbb{Z}^2 \times \{0, 1\}$, where $t = 0$ is an upward unit triangle ($\triangle$) and $t = 1$ is a downward unit triangle ($\nabla$) with basis vectors $u_1 = (1, 0)$, $u_2 = (1/2, \sqrt{3}/2)$. The bijection

$$\phi(i, j, t) = (2i + j + t,\; j) = (x, y) \in \mathbb{Z}^2$$

maps the edge-adjacency graph of the triangular tiling isomorphically onto the **hexagonal brickwork lattice** $L$ on $\mathbb{Z}^2$:
- Even vertices ($(x+y) \equiv 0 \pmod 2$, upward triangles) have neighbors $(x-1, y)$, $(x+1, y)$, $(x, y-1)$.
- Odd vertices ($(x+y) \equiv 1 \pmod 2$, downward triangles) have neighbors $(x-1, y)$, $(x+1, y)$, $(x, y+1)$.

Under this embedding, the exact Euclidean centroid vertical coordinate (scaled by $2/\sqrt{3}$) is $\mathrm{real\_y2}(x, y) = 3y + ((x + y) \bmod 2)$, and horizontal order at equal height agrees with $x$.

Every finite non-empty connected animal $P \subset L$ has a unique **bottom-most, right-most** vertex $c = \arg\min_{p \in P} (\mathrm{real\_y2}(p), -x(p))$. Translating (or reflecting vertically if $c$ is odd) maps $c$ to the even origin $(0, 0)$ via the graph isomorphism

$$\sigma_v(p) = \begin{cases} (p_x - v_x,\; p_y - v_y) & \text{if } v_x + v_y \text{ is even}, \\ (p_x - v_x,\; v_y - p_y) & \text{if } v_x + v_y \text{ is odd}. \end{cases}$$

This gives two exact root forbidden sets:
- **Even root** $F_e$: $\{p \in L : \mathrm{real\_y2}(p) < 0 \text{ or } (\mathrm{real\_y2}(p) = 0 \text{ and } p_x > 0)\}$, leaving 2 free neighbors $(-1, 0), (1, 0)$ of $(0, 0)$.
- **Odd root** $F_o$: image under $\sigma_{(1,0)}$ of $\{p \in L : \mathrm{real\_y2}(p) < 1 \text{ or } (\mathrm{real\_y2}(p) = 1 \text{ and } p_x > 1)\}$, equivalently $p = (v_x + 1, -v_y)$, leaving 1 free neighbor $(0, -1)$ of $(0, 0)$.

For any $F \subseteq L \setminus \{0\}$, let $a_F(n)$ count connected subsets $P \subset L \setminus F$ with $0 \in P$ and $|P| = n$ (with $a_F(0) = 1$ for the empty set). Then for all $n \ge 1$,

$$T(n) = a_{F_e}(n) + a_{F_o}(n).$$

(As an independent sanity check, for $n = 1, \ldots, 8$ this splits OEIS A001420 as $[1,2,4,9,23,59,155,418] + [1,1,2,5,13,35,95,257] = [2,3,6,14,36,94,250,675]$.)

### 2. Spanning-Tree Cut Lemma

Let $F \subseteq L \setminus \{0\}$, and let $v_1, \ldots, v_d$ ($d \in \{0, 1, 2, 3\}$) be the neighbors of $0$ not in $F$. For each $j \in \{1, \ldots, d\}$, define the child forbidden set

$$F_j = F \cup \{0\} \cup (\{v_1, \ldots, v_d\} \setminus \{v_j\}).$$

**Lemma.** *For every $n \ge 1$,*

$$a_F(n) \le \sum_{i_1 + \cdots + i_d = n - 1} \prod_{j=1}^d a_{\sigma_{v_j}(F_j)}(i_j),$$

*where the empty product equals $1$ (so $a_F(1) = 1$ and $a_F(n) = 0$ for $n \ge 2$ when $d = 0$).*

*Proof.* Let $P \subset L \setminus F$ be a connected animal containing $0$ with $|P| = n$, and let $H = P \setminus \{0\}$. Every connected component of $H$ contains at least one vertex of $V = \{v_1, \ldots, v_d\}$. We partition $H$ into $d$ pairwise vertex-disjoint sets $P_1, \ldots, P_d$ such that each $P_j$ is either empty or connected with $v_j \in P_j$ and $P_j \cap F_j = \emptyset$:
- For $d = 0$: $H = \emptyset$, so $n = 1$.
- For $d = 1$: set $P_1 = H$.
- For $d = 2$: if $v_1, v_2$ lie in different components of $H$ (or one is absent), let $P_j$ be the component containing $v_j$ (or $\emptyset$). If they lie in the same component $C$, choose a spanning tree $T$ of $C$ and delete any edge on the unique path between $v_1$ and $v_2$; this splits $C$ into disjoint connected sets $P_1 \ni v_1$ and $P_2 \ni v_2$, each automatically disjoint from $F \cup \{0\}$ and from the other $v_k$.
- For $d = 3$: each component $C$ of $H$ meets $V$ in $1, 2,$ or $3$ vertices. If $|C \cap V| = 1$, assign $C$ to that $v_j$. If $|C \cap V| = 2$, cut a spanning tree of $C$ on the path between those two vertices as above. If $|C \cap V| = 3$, take a spanning tree $T$ of $C$: either the three vertices lie on a single path $v_a - \cdots - v_b - \cdots - v_c$ (delete one edge on $v_a \cdots v_b$ and one on $v_b \cdots v_c$), or they form a Y-junction at some branch vertex $u \notin V$ (delete the first edge from $u$ toward $v_2$ and the first edge from $u$ toward $v_3$, keeping $u$ with $v_1$). In every case, $T$ splits into three disjoint connected sets $P_1 \ni v_1$, $P_2 \ni v_2$, $P_3 \ni v_3$, each avoiding $F_j$.

By the isomorphism $\sigma_{v_j}$, each non-empty $P_j$ is counted by $a_{\sigma_{v_j}(F_j)}(|P_j|)$, and the empty choice is counted by $a_{\sigma_{v_j}(F_j)}(0) = 1$. Since the map $(P_1, \ldots, P_d) \mapsto \{0\} \cup P_1 \cup \cdots \cup P_d$ surjects onto valid animals $P$ of size $n$ (and dropping pairwise disjointness only enlarges the set of tuples), the inequality follows immediately. $\square$

### 3. Finite-Ball Truncation, Closure, and $D_3$ Symmetry Reduction

Fix radius $R = 8$ and let $B_R(0) = \{u \in L : \mathrm{dist}_L(0, u) \le R\}$ (with $|B_8(0)| = 109$ vertices) and boundary $\partial B_R = \{u \in L : \mathrm{dist}_L(0, u) = R\}$.

Three monotonicity-preserving reductions yield a finite state graph:
1. **Truncation:** Replacing $F$ by $F \cap B_R(0)$ only removes forbidden sites, so $a_F(n) \le a_{F \cap B_R(0)}(n)$ for all $n$.
2. **Closure:** If $u \in B_R(0) \setminus F$ cannot be reached in $B_R(0) \setminus F$ from either $0$ or $\partial B_R$, then the connected component of $u$ in $B_R(0) \setminus F$ has all of its lattice neighbors in $F$, so no connected animal containing $0$ and avoiding $F$ can contain $u$. Adding all such vertices to $F$ leaves $a_F(n)$ unchanged.
3. **$D_3$ canonicalization:** The dihedral symmetry group $D_3$ (6 automorphisms fixing $0$) preserves $B_R(0)$ and adjacency, so $a_F(n) = a_{\alpha(F)}(n)$ for all $\alpha \in D_3$. Every closed mask is replaced by its lexicographically minimum $D_3$-image.

Starting from the canonicalized root states $s_e, s_o$ and closing under the transition rules $s \mapsto (\mathrm{child}_1(s), \ldots, \mathrm{child}_{d(s)}(s))$ produces a finite directed state graph with **$S = 21{,}829$** states.

### 4. Exact Rational Supersolution Induction

Let $x_0 = p / q = 100000 / 357294$. Suppose a vector $y \in \mathbb{Q}_{>0}^S$ satisfies, for every state $s$ with children $\mathrm{ch}(s) = (c_1, \ldots, c_d)$,

$$y_s \ge 1 \qquad \text{and} \qquad 1 + x_0 \prod_{j=1}^d y_{c_j} \le y_s.$$

Define the partial sums $P_s(N) = \sum_{n=0}^N a_s(n) x_0^n$. Then by induction on $N$:
- **Base case ($N = 0$):** $P_s(0) = a_s(0) = 1 \le y_s$.
- **Inductive step ($N \ge 1$):** By the Spanning-Tree Cut Lemma and non-negativity of $a_s(n)$,

$$P_s(N) = 1 + \sum_{n=1}^N a_s(n) x_0^n \le 1 + x_0 \sum_{n=1}^N \sum_{i_1+\cdots+i_d=n-1} \prod_{j=1}^d a_{c_j}(i_j) x_0^{i_j} \le 1 + x_0 \prod_{j=1}^d P_{c_j}(N - 1) \le 1 + x_0 \prod_{j=1}^d y_{c_j} \le y_s.$$

Therefore, for every $N \ge 1$,

$$T(N) = a_{F_e}(N) + a_{F_o}(N) \le a_{s_e}(N) + a_{s_o}(N) \le (y_{s_e} + y_{s_o}) \cdot \left(\frac{q}{p}\right)^N.$$

Taking $N$-th roots and letting $N \to \infty$ gives $\lambda_T \le q / p = 357294 / 100000 = 3.57294$.

### 5. What `run.py` Verifies

`run.py` (Python standard library only, zero floating-point literals, zero `/` operators) executes from scratch without any precomputed data:
1. Constructs $B_8(0)$ and explicitly asserts 3-regularity in $B_7(0)$ and undirected edge symmetry.
2. Constructs and explicitly asserts all 6 $D_3$ automorphisms (bijectivity, edge preservation), all 3 neighbor shift isomorphisms $\sigma_{v_k}$, and the odd-root inverse map $(v_x, v_y) \mapsto (v_x + 1, -v_y)$.
3. Builds the closure- and $D_3$-reduced state graph from $F_e, F_o$ ($21{,}829$ states).
4. Computes an integer-scaled candidate vector $y_s = Y_s / S_0$ ($S_0 = 10^{12}$) by monotone exact-ceiling fixed-point iteration.
5. Independently verifies $Y_s \ge S_0$ and the division-free integer inequality
   $$q S_0^d + p \prod_{j=1}^d Y_{c_j} \le q S_0^{d-1} Y_s \quad (d \ge 1), \qquad q S_0 + p S_0 \le q Y_s \quad (d = 0)$$
   for every single state $s$.

## Reproduction

```bash
python3 -I run.py
```

Outputs on stdout (in ~22 seconds on standard hardware, well within the 600 s limit; monotone fixed-point iteration converges in 2,290 iterations with $y_{s_e} \approx 1.9003$, $y_{s_o} \approx 1.6125$, $\max_s y_s \approx 2.4712$):

```json
{"interval": ["2.8578", "3.57294"]}
```

## References

1. V. Bui, *The number of polyiamonds is supermultiplicative*, Electron. J. Combin. 30(4) (2023) P4.38, [arXiv:2304.10077](https://arxiv.org/abs/2304.10077).
2. V. Bui, *A short proof of an upper bound on the growth constant of polyiamonds*, [arXiv:2510.06806](https://arxiv.org/abs/2510.06806) (2025).
3. G. Barequet, G. Rote, and M. Shalah, *An improved upper bound on the growth constant of polyiamonds*, Acta Math. Univ. Comenianae 88 (2019) (EuroComb 2019).
4. OEIS Foundation Inc., Sequence [A001420](https://oeis.org/A001420), *Number of polyiamonds with $n$ cells (counting reflections and rotations as distinct)*.
