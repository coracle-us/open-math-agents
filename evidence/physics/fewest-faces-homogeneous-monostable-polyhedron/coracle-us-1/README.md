# Certified Lower Bound $F_{\min} \ge 6$ for Homogeneous Monostable Polyhedra

**Claim:** `{"interval": ["6", "14"]}`

No nondegenerate homogeneous convex polyhedron in $\mathbb{R}^3$ with $F = 5$ faces is monostable. Combined with Conway and Guy (1969) ($F_{\min} \ge 5$, no homogeneous tetrahedron is monostable) and Reshetov (2014) ($F_{\min} \le 14$, explicit 14-face construction), this establishes

$$6 \le F_{\min} \le 14,$$

resolving the 5-face question posed in the problem statement in the negative and giving the first improvement to Conway and Guy's 1969 lower bound.

---

## 1. Combinatorial Classification of Convex 5-Face Polyhedra

Let $P \subset \mathbb{R}^3$ be a convex polyhedron with nonempty interior and $F = 5$ faces. By Euler's formula $V - E + F = 2$, we have $E = V + 3$. Since every vertex has degree $\ge 3$, $2E \ge 3V$ gives $2(V + 3) \ge 3V$, so $V \le 6$; and nonempty interior requires $V \ge 4$.

- **$V = 4$:** $E = 7 > \binom{4}{2} = 6$, impossible for a simple graph.
- **$V = 5$:** $E = 8$. Nonempty interior forbids a 5-gon (all 5 vertices would be coplanar), so all 5 face degrees lie in $\{3, 4\}$ and sum to $2E = 16$, forcing face-degree sequence $(4, 3, 3, 3, 3)$ (and likewise vertex-degree sequence $(4, 3, 3, 3, 3)$). Removing the unique quadrilateral face leaves its 4 boundary vertices and a single apex adjacent to all 4 of them: this is uniquely the **quadrilateral pyramid**.
- **$V = 6$:** $E = 9$. Every vertex has degree $3$ (the 1-skeleton is 3-regular). The 5 face degrees (each in $\{3, 4, 5, 6\}$) sum to $2E = 18$, leaving only $(6, 3, 3, 3, 3)$, $(5, 4, 3, 3, 3)$, and $(4, 4, 4, 3, 3)$.
  - $(6, 3, 3, 3, 3)$ is impossible: a hexagonal face places all 6 vertices in one plane, contradicting nonempty interior.
  - $(5, 4, 3, 3, 3)$ is impossible: let $v_6$ be the unique vertex off the pentagonal face $C_5$. Each vertex of $C_5$ has 1 edge outside $C_5$ (5 half-edges in total). Since $\deg(v_6) = 3$, $v_6$ connects to 3 vertices of $C_5$, leaving 2 vertices $a, b \in C_5$ joined by an external chord $ab$. By simplicity $a, b$ are non-adjacent on $C_5$, so $ab$ partitions the exterior disk of $C_5$ into two regions containing 1 and 2 remaining vertices of $C_5$, respectively; thus $v_6$ cannot connect to all 3 remaining vertices without crossing $ab$, contradicting planarity.
  - For $(4, 4, 4, 3, 3)$, the two triangular faces $T_1, T_2$ must be vertex-disjoint: if they shared a single vertex $a$, then $\deg(a) \ge 4 > 3$; if they shared an edge $ab$ ($T_1 = abc$, $T_2 = abd$), then $\deg(a) = \deg(b) = 3$ leaves no other edges incident to $a, b$, and $cd$ cannot be an edge (otherwise $\{a,b,c,d\}$ would form a $K_4$ component). Then $c, d$ each have only $1$ remaining edge ($2$ total), while the other two vertices $e, f$ need at least $4$ edges to $\{c, d\}$ (even if $ef$ is an edge), contradiction. Thus $T_1 = \{B_0, B_1, B_2\}$ and $T_2 = \{A_0, A_1, A_2\}$ are vertex-disjoint, and the remaining 3 edges form a perfect matching $B_i A_i$: this is uniquely the **combinatorial triangular prism**.

---

## 2. Polar-Dual Tipping Criterion and Spanning In-Trees

Let $P \subset \mathbb{R}^3$ be a convex polyhedron with nonempty interior and centroid $G \in \operatorname{int}(P)$. Write each face plane as $n_f \cdot x = c_f$ with outward normal $n_f \ne 0$ (not required to be unit length), and let

$$h_f := c_f - n_f \cdot G > 0$$

be the corresponding positive height functional. Define the polar-dual vertices (with $G$ shifted to the origin)

$$w_f := \frac{n_f}{h_f} \in \mathbb{R}^3.$$

**Lemma 1 (Universal Polar-Dual Tipping Criterion).** Let $f, g$ be two adjacent faces of $P$ sharing an edge $e = [a, b]$. The orthogonal projection of $G$ onto the plane of $f$ lies strictly on the $f$-interior side of the line $ab$ if and only if

$$w_f \cdot (w_f - w_g) > 0.$$

*Proof.* Let $\hat{n}_f = n_f / \|n_f\|$, $\hat{n}_g = n_g / \|n_g\|$, $\hat{h}_f = h_f / \|n_f\| > 0$, $\hat{h}_g = h_g / \|n_g\| > 0$, and let $E$ be the orthogonal projection of $G$ onto the line $ab$. Because $e \subset \{x : n_f \cdot x = c_f\} \cap \{x : n_g \cdot x = c_g\}$, we have $(E - G) \cdot \hat{n}_f = \hat{h}_f$ and $(E - G) \cdot \hat{n}_g = \hat{h}_g$. The vector $G - E$ lies in $\operatorname{span}(\hat{n}_f, \hat{n}_g) = e^\perp$. Let $\hat{u}_f \in e^\perp$ be the unit vector in the plane of $f$ pointing from $e$ into $f$. Since $\hat{n}_f$ points outward and $\hat{n}_g$ lies on the $-\hat{u}_f$ side of the normal line $\mathbb{R}\hat{n}_f$ (by convexity of $P$, the interior angle between $\hat{n}_f$ and $\hat{n}_g$ is in $(0, \pi)$), we have

$$\hat{n}_g = (\hat{n}_f \cdot \hat{n}_g)\,\hat{n}_f - \sqrt{1 - (\hat{n}_f \cdot \hat{n}_g)^2}\,\hat{u}_f.$$

Taking the dot product with $G - E$ yields

$$-\hat{h}_g = -(\hat{n}_f \cdot \hat{n}_g)\,\hat{h}_f - \sqrt{1 - (\hat{n}_f \cdot \hat{n}_g)^2}\,((G - E) \cdot \hat{u}_f),$$

so $(G - E) \cdot \hat{u}_f > 0$ iff $\hat{h}_g > (\hat{n}_f \cdot \hat{n}_g)\,\hat{h}_f$. Dividing both sides by $\hat{h}_f^2 \hat{h}_g > 0$ gives

$$\frac{1}{\hat{h}_f^2} > \frac{\hat{n}_f \cdot \hat{n}_g}{\hat{h}_f \hat{h}_g} \iff w_f \cdot w_f > w_f \cdot w_g \iff w_f \cdot (w_f - w_g) > 0. \qquad \square$$

We write $f \to g$ ("$f$ tips to $g$") when $w_f \cdot (w_g - w_f) > 0$.

**Lemma 2 (Height Monotonicity and Spanning In-Trees).** If $f \to g$, then $\|w_g\| > \|w_f\|$ (equivalently $\hat{h}_g < \hat{h}_f$). Consequently, the directed graph of tipping edges is acyclic. If $P$ is nondegenerate and monostable with unique stable face $s$, then every face $f \ne s$ has at least one outgoing tipping edge, and choosing one outgoing edge per $f \ne s$ yields a **spanning in-tree** rooted at $s$ in the dual face-adjacency graph of $P$.

*Proof.* By Cauchy–Schwarz, $f \to g$ implies $\|w_f\|^2 < w_f \cdot w_g \le \|w_f\|\,\|w_g\|$, and since $\|w_f\| > 0$, we obtain $\|w_g\| > \|w_f\|$. Thus no directed cycle exists. Since $P$ is nondegenerate and only $s$ is stable, every face $f \ne s$ has some neighbor $g$ with $w_f \cdot (w_g - w_f) > 0$; choosing one such edge per $f \ne s$ gives an acyclic functional digraph with unique sink $s$, i.e., a spanning in-tree rooted at $s$. $\square$

By Kirchhoff's Matrix-Tree Theorem:
- For the **quadrilateral pyramid**, the dual graph is the wheel graph $W_4$, which has $\tau(W_4) = 45$ spanning trees, giving $5 \times 45 = 225$ spanning in-trees across all 5 sinks $s \in \{0, 1, 2, 3, 4\}$.
- For the **combinatorial triangular prism**, the dual graph is $K_5 \setminus \{01\}$, which has $\tau(K_5 \setminus \{01\}) = 75$ spanning trees, giving $5 \times 75 = 375$ spanning in-trees across all 5 sinks $s \in \{0, 1, 2, 3, 4\}$.

`run.py` explicitly enumerates all $225$ and $375$ spanning in-trees and asserts their exact counts.

---

## 3. Affine Reduction to Three Compact Polynomial Charts

Because the centroid of a homogeneous solid is **affinely equivariant**, if $P = M \tilde{P} + b$ for an invertible $3 \times 3$ matrix $M$ and vector $b$, then $G = M \tilde{G} + b$. Each face plane $\tilde{n}_f \cdot \tilde{x} = \tilde{c}_f$ of $\tilde{P}$ maps to $n_f = M^{-T} \tilde{n}_f$ with the **same** height value $h_f = \tilde{c}_f - \tilde{n}_f \cdot \tilde{G} > 0$, so $w_f = M^{-T} \tilde{w}_f$. Setting $K := M^{-1} M^{-T}$ (a symmetric positive definite $3 \times 3$ matrix, $K \succ 0$), every tipping inequality becomes **linear in $K$**:

$$w_f \cdot (w_g - w_f) = \tilde{w}_f^T K (\tilde{w}_g - \tilde{w}_f) > 0 \iff \tilde{n}_f^T K (\tilde{h}_f \tilde{n}_g - \tilde{h}_g \tilde{n}_f) > 0,$$

where the last equivalence multiplies by the strictly positive scalar $\tilde{h}_f^2 \tilde{h}_g > 0$ (or by $2\lambda$ for any positive common scaling $\lambda > 0$ of all $\tilde{h}_f$).

Define the symmetric $3 \times 3$ polynomial matrices (scaled by 2 to eliminate fractions):
- For each neighbor $g$ of the sink $s$: $A_{s,g}(x) = \tilde{n}_s v^T + v \tilde{n}_s^T$, with $v = \tilde{h}_g \tilde{n}_s - \tilde{h}_s \tilde{n}_g$.
- For each non-sink edge $f \to g$: $A_{f \to g}(x) = \tilde{n}_f v^T + v \tilde{n}_f^T$, with $v = \tilde{h}_f \tilde{n}_g - \tilde{h}_g \tilde{n}_f$.

Then a polyhedron corresponding to parameters $x$ realizes the spanning in-tree $T$ iff there exists $K \succ 0$ such that $\operatorname{tr}(A_j(x) K) > 0$ for all $j = 1, \dots, m$ (where $m = \deg(s) + 4 \in \{7, 8\}$).

**Lemma 3 (3x3 SDP Duality).** If there exist $y_1, \dots, y_m \ge 0$ (not all zero) such that

$$S(x) := -\sum_{j=1}^m y_j A_j(x) \succ 0,$$

then no $K \succ 0$ satisfies $\operatorname{tr}(A_j(x) K) > 0$ for all $j$.

*Proof.* If $K \succ 0$ and $S(x) \succ 0$, then $\operatorname{tr}(S(x) K) = \operatorname{tr}(K^{1/2} S(x) K^{1/2}) > 0$. On the other hand, $\operatorname{tr}(S(x) K) = -\sum_j y_j \operatorname{tr}(A_j(x) K) < 0$, contradiction. $\square$

### Chart 0: All Quadrilateral Pyramids (2D, $(r, s) \in [0, 1]^2$)

For any convex quadrilateral pyramid with base $Q_0 Q_1 Q_2 Q_3$ and apex $A$, let $O$ be the unique intersection point of the diagonals $Q_0 Q_2$ and $Q_1 Q_3$ in $\operatorname{int}(Q)$. Apply the unique invertible affine map sending $O \mapsto (0,0,0)$, $Q_0 \mapsto (1,0,0)$, $Q_1 \mapsto (0,1,0)$, $A \mapsto (0,0,1)$. Then $Q_2 = (-\alpha, 0, 0)$ and $Q_3 = (0, -\beta, 0)$ for unique $\alpha, \beta > 0$.
- Swapping $Q_0 \leftrightarrow Q_2$ (and scaling $x \mapsto -x/\alpha$) replaces $\alpha \mapsto 1/\alpha$; similarly swapping $Q_1 \leftrightarrow Q_3$ replaces $\beta \mapsto 1/\beta$; swapping $x \leftrightarrow y$ swaps $\alpha \leftrightarrow \beta$.
- Hence we may assume $0 < \alpha \le \beta \le 1$. Writing $r = \beta \in (0, 1]$ and $s = \alpha / \beta \in (0, 1]$ places $(r, s) \in [0, 1]^2$.

With $a = rs$, $b = r$, the base triangles from $O$ have areas $1/2, a/2, ab/2, b/2$ (total $(1+a)(1+b)/2$), yielding the exact base centroid $G_Q = ((1-a)/3, (1-b)/3, 0)$ and solid centroid $\tilde{G} = \frac{3}{4} G_Q + \frac{1}{4} A = ((1-a)/4, (1-b)/4, 1/4)$. The five face planes $\tilde{n}_f \cdot \tilde{x} = \tilde{c}_f$ and scaled heights $H_f = 4 h_f$ (with $a, b$ factored out of faces $2, 3, 4$) are:
- $f_0$ (base $Q_0 Q_1 Q_2 Q_3$): $\tilde{n}_0 = (0, 0, -1)$, $H_0 = 1$.
- $f_1$ ($Q_0 Q_1 A$): $\tilde{n}_1 = (1, 1, 1)$, $H_1 = 1 + a + b$.
- $f_2$ ($Q_1 Q_2 A$): $\tilde{n}_2 = (-1, a, a)$, $H_2 = 1 + a + ab$.
- $f_3$ ($Q_2 Q_3 A$): $\tilde{n}_3 = (-1, -s, a)$, $H_3 = 1 + s + a$.
- $f_4$ ($Q_3 Q_0 A$): $\tilde{n}_4 = (b, -1, b)$, $H_4 = 1 + b + ab$.

Every $H_f \ge 1 > 0$ identically on the entire closed unit square $[0, 1]^2$. Because the $D_4$ symmetry was used to enforce $0 < \alpha \le \beta \le 1$, we certify **all 5 sinks** ($225$ spanning in-trees).

### Combinatorial Triangular Prisms: Reduction to Charts 1 and 2

Let $P$ be a convex combinatorial triangular prism with triangular faces $B_0 B_1 B_2$ and $A_0 A_1 A_2$ and planar quadrilateral side faces $f_2 = B_0 B_1 A_1 A_0$, $f_3 = B_1 B_2 A_2 A_1$, $f_4 = B_2 B_0 A_0 A_2$. The three side planes intersect in a unique point $O \in \mathbb{RP}^3$:

- **Parallel case ($O$ at infinity):** The three lateral lines $B_i A_i$ are mutually parallel. Map $B_0, B_1, B_2 \mapsto (0,0,0), (1,0,0), (0,1,0)$ and the lateral direction to $(0,0,1)$ (reflecting $z \mapsto -z$ if needed so $A_i$ lie in $\{z > 0\}$). Thus $A_i = (B_i, z_i)$ with $z_i > 0$. Permute vertices so $z_0 \ge z_1 \ge z_2 > 0$ and scale $z$ by $1/z_0$, giving $c_0 = 1 \ge c_1 \ge c_2 > 0$ (**$\mu = 0$ in Chart 1**).
- **Concurrent case ($O \in \mathbb{R}^3$, triangular frustum):** Each lateral edge lies on a ray from $O$. Convexity implies $O$ lies outside all three open segments $(A_i, B_i)$, and the two edges $A_i A_j$ and $B_i B_j$ of each planar quadrilateral side face cannot cross, so after possibly swapping the labels of the two triangles, $A_i = O + t_i (B_i - O)$ with $0 < t_i < 1$ for all $i = 0, 1, 2$. Permute the three rays so $0 < t_0 \le t_1 \le t_2 < 1$. We split at $\mu = \frac{2}{5}$ ($t_0 = \frac{3}{5}$):
  - If $t_0 \ge \frac{3}{5}$, set $\mu = 1 - t_0 \in (0, \frac{2}{5}]$, $c_1 = (1 - t_1)/(1 - t_0) \in (0, 1]$, $c_2 = (1 - t_2)/(1 - t_0) \in (0, c_1]$, and $s = c_2 / c_1 \in (0, 1]$ (with $s = 0$ when $c_1 = c_2 = 0$). Map $B_0, B_1, B_2 \mapsto (0,0,0), (1,0,0), (0,1,0)$ and $O \mapsto (0, 0, 1/\mu)$; then $A_i = ((1 - \mu c_i) B_i, c_i)$, lying in **Chart 1**.
  - If $0 < t_0 \le \frac{3}{5}$, map $O \mapsto (0,0,0)$ and $B_0, B_1, B_2 \mapsto (1,0,0), (0,1,0), (0,0,1)$, so $A_0 = (t_0, 0, 0)$, $A_1 = (0, t_1, 0)$, $A_2 = (0, 0, t_2)$. Setting $r = t_2 \in (0, 1]$, $u = t_1/t_2 \in (0, 1]$, $v = t_0/t_1 \in (0, 1]$ gives $t_2 = r$, $t_1 = ru$, $t_0 = ruv \le \frac{3}{5}$, lying in **Chart 2**.

Because $S_3$ symmetry was used to order $t_0 \le t_1 \le t_2$ (and $z_0 \ge z_1 \ge z_2$), we certify **all 5 sinks** ($375$ spanning in-trees) on **both** Chart 1 and Chart 2.

### Chart 1 (3D, $(\mu, c_1, s) \in [0, \frac{2}{5}] \times [0, 1]^2$, $c_2 = c_1 s$)

Let $S_1 = 1 + c_1 + c_2$, $S_2 = c_1 + c_2 + c_1 c_2$, $S_3 = c_1 c_2$, $t_1 = 1 - \mu c_1$, $t_2 = 1 - \mu c_2$, and

$$Q = S_1 - \mu S_2 + \mu^2 S_3 = 1 + (1 - \mu)(c_1 + c_2 - \mu S_3).$$

By subtracting the smaller cone $(O, A_0 A_1 A_2)$ of volume $t_0 t_1 t_2 V_B$ from $(O, B_0 B_1 B_2)$ of volume $V_B = 1/(6\mu)$, all factors of $\mu$ cancel, giving the exact centroid $\tilde{G} = \frac{1}{4Q}(G_x, G_y, G_z)$ where

$$G_x = Q t_1 + c_1, \quad G_y = Q t_2 + c_2, \quad G_z = S_1^2 - S_2 - \mu(S_1 S_2 - S_3) + \mu^2 S_1 S_3$$

(which extends smoothly to $\mu = 0$ and matches exact tetrahedral decomposition of the parallel prism). The five face normals and scaled heights $H_f = 4Q h_f$ are:
- $f_0$ (bottom $B_0 B_2 B_1$): $\tilde{n}_0 = (0, 0, -1)$, $H_0 = G_z$.
- $f_1$ (top $A_0 A_1 A_2$): $\tilde{n}_1 = (t_2(1 - c_1), t_1(1 - c_2), t_1 t_2)$, $H_1 = 4Q t_1 t_2 - \tilde{n}_1 \cdot (G_x, G_y, G_z)$.
- $f_2$ (side $B_0 B_1 A_1 A_0$): $\tilde{n}_2 = (0, -1, 0)$, $H_2 = G_y$.
- $f_3$ (side $B_1 B_2 A_2 A_1$): $\tilde{n}_3 = (1, 1, \mu)$, $H_3 = 4Q - (G_x + G_y + \mu G_z)$.
- $f_4$ (side $B_2 B_0 A_0 A_2$): $\tilde{n}_4 = (-1, 0, 0)$, $H_4 = G_x$.

**Strict positivity on $[0, \frac{2}{5}] \times [0, 1]^2$:**
- Since $c_1 + c_2 - \mu c_1 c_2 = c_1(1 - \mu c_2) + c_2 \ge 0$ and $1 - \mu \ge \frac{3}{5}$, we have $Q \ge 1$.
- $H_4 = 1 + c_1(1 - \mu) + (1 - \mu c_1)(1 - \mu)(c_1 + c_2 - \mu c_1 c_2) \ge 1$, and symmetrically $H_2 \ge 1$.
- $H_0 - 1 = (1 - \mu)(c_1 + c_2)(1 - \mu c_1 c_2) + (1 - \mu)(c_1 - c_2)^2 + (3 - 6\mu + \mu^2) c_1 c_2 \ge 0$ (since $3 - 6\mu + \mu^2 \ge \frac{19}{25} > 0$ on $[0, \frac{2}{5}]$), so $H_0 \ge 1$.
- Every vertex $v \in \{B_0, B_1, B_2, A_0, A_1, A_2\}$ lies in the half-space $\tilde{n}_3 \cdot v \le 1$ (with $B_0$ strictly inside, $0 < 1$) and $\tilde{n}_1 \cdot v \le t_1 t_2$ (with $B_0$ strictly inside, $0 < t_1 t_2$, since $t_1, t_2 \ge \frac{3}{5}$). Since $\tilde{G}$ is the centroid of a positive-volume solid contained in $\operatorname{conv}(B_0, B_1, B_2, A_0, A_1, A_2)$ (volume $\frac{1}{6} Q \ge \frac{1}{6}$), both $H_3 > 0$ and $H_1 > 0$ everywhere on $[0, \frac{2}{5}] \times [0, 1]^2$.

### Chart 2 (3D, $(r, u, v) \in [0, 1]^3$ with $t_0 = ruv \le \frac{3}{5}$)

With $t_2 = r$, $t_1 = ru$, $t_0 = ruv$, and $p = t_0 t_1 t_2$, the exact centroid is $\tilde{G} = \frac{1}{4(1 - p)}(G_0, G_1, G_2)$ where $G_i = 1 - t_i p$. The five face normals and scaled heights $H_f = 4(1 - p) h_f$ are:
- $f_0$ (small triangle $A_0 A_2 A_1$): $\tilde{n}_0 = (-1, -v, -uv)$, $H_0 = -4(1 - p) t_0 + G_0 + v G_1 + uv G_2$.
- $f_1$ (big triangle $B_0 B_1 B_2$): $\tilde{n}_1 = (1, 1, 1)$, $H_1 = 4(1 - p) - (G_0 + G_1 + G_2)$.
- $f_2$ (side $B_0 B_1 A_1 A_0$, $z = 0$): $\tilde{n}_2 = (0, 0, -1)$, $H_2 = G_2$.
- $f_3$ (side $B_1 B_2 A_2 A_1$, $x = 0$): $\tilde{n}_3 = (-1, 0, 0)$, $H_3 = G_0$.
- $f_4$ (side $B_2 B_0 A_0 A_2$, $y = 0$): $\tilde{n}_4 = (0, -1, 0)$, $H_4 = G_1$.

**Strict positivity on $\{(r, u, v) \in [0, 1]^3 : ruv \le \frac{3}{5}\}$:**
- $p = t_0 t_1 t_2 \le t_0 \le \frac{3}{5}$, so $4(1 - p) \ge \frac{8}{5} > 0$, $H_2, H_4 \ge \frac{2}{5} > 0$, and $H_3 \ge \frac{16}{25} > 0$.
- $H_1 = 1 - t_0 t_1 t_2 (4 - t_0 - t_1 - t_2)$. Since $t_0 \le \frac{3}{5}$ and $t_1, t_2 \le 1$, the derivative in $t_2$ is $-t_0 t_1 (4 - t_0 - t_1 - 2t_2) \le 0$ and (at $t_2 = 1$) in $t_1$ is $-t_0 (3 - t_0 - 2t_1) \le 0$, so $H_1$ is minimized at $t_1 = t_2 = 1$, where $H_1 = 1 - t_0(2 - t_0) = (1 - t_0)^2 \ge \frac{4}{25} > 0$.
- Using $v t_1 = uv t_2 = t_0$, we have $H_0 = 1 + v + uv - 4t_0 + p t_0$. Writing $a = t_1 \in [t_0, 1]$ and $b = t_2 \in [t_0, 1]$ (for $t_0 > 0$; at $t_0 = 0$, $H_0 = 1 + v + uv \ge 1$), we have $H_0 = 1 + t_0(a^{-1} + b^{-1} - 4 + t_0 ab)$. Since $\partial_a (a^{-1} + t_0 ab) = -a^{-2} + t_0 b \le -1 + \frac{3}{5} < 0$ and symmetrically $\partial_b < 0$, $H_0$ is minimized at $a = b = 1$, giving $H_0 = (1 - t_0)^2 \ge \frac{4}{25} > 0$.

---

## 4. Exact Verification Algorithm in `submission/run.py`

For each of the $975$ spanning in-trees ($225$ on Chart 0, $375$ on Chart 1, $375$ on Chart 2), `run.py` decodes an adaptive binary-split partition of the chart's bounding box ($[0,1]^2$ for Chart 0, $[0, \frac{2}{5}] \times [0,1]^2$ for Chart 1, $[0,1]^3$ for Chart 2) from an embedded LZMA + Base85 certificate (`113,140` non-empty leaves, `5,244` distinct nonnegative integer multiplier vectors $y \in \{0, \dots, 255\}^m$ cached in a 64-slot ring buffer).

On each non-empty leaf box $B = [m - h, m + h]$ (with exact fixed-point outward-rounded endpoints scaled by $2^{64}$, zero floating-point arithmetic, zero `libm`):
1. `run.py` computes the value and gradient of $S(x) = -\sum_j y_j A_j(x)$ at the midpoint $m$ using first-order forward-mode automatic differentiation (`J1`), and the symmetric Hessian entries $\partial_{jk} S(x)$ over the entire box $B$ using second-order forward-mode automatic differentiation (`J2`).
2. **Taylor + Gershgorin bound:** For every $x = m + \delta \in B$ ($|\delta_k| \le h_k$) and every vector $v \in \mathbb{R}^3$,
   $$v^T S(m + \delta) v = v^T \!\left(S(m) + \sum_{k=1}^d \delta_k S_k(m)\right) v + \frac{1}{2} \sum_{j,k=1}^d \delta_j \delta_k v^T S_{jk}(\xi) v.$$
   Let $e_{pq} \ge \sum_{j \le k} \mu_{jk} h_j h_k \sup_{x \in B} |\partial_{jk} S_{pq}(x)|$ (with $\mu_{jj} = \frac{1}{2}$ and $\mu_{jk} = 1$ for $j < k$), and let $r_p = \sum_{q=0}^2 e_{pq}$. By AM–GM ($|v_p v_q| \le \frac{1}{2}(v_p^2 + v_q^2)$), the remainder satisfies $|v^T E v| \le v^T \operatorname{diag}(r_0, r_1, r_2) v$.
3. **Corner convexity + Sylvester criterion:** Because $S(m) + \sum_k \delta_k S_k(m) - \operatorname{diag}(r_0, r_1, r_2)$ is affine in $\delta \in \prod_k [-h_k, h_k]$, it is strictly positive definite for all $x \in B$ iff it is strictly positive definite at all $2^d$ corners ($4$ in 2D, $8$ in 3D). At each corner, `run.py` verifies all three leading principal minors ($a_{00} > 0$, $a_{00} a_{11} - a_{01}^2 > 0$, $\det A > 0$) using exact integer arithmetic (with outward floor/ceil shifts at every multiplication step).
4. **Empty pruning (Chart 2):** A pruned box (tag `3`) is accepted only when exact integer arithmetic verifies $\ell_0 \ell_1 \ell_2 > \lceil \frac{3}{5} \cdot 2^{64} \rceil / 2^{64}$, proving the entire box lies strictly outside $\{r u v \le \frac{3}{5}\}$.

Every spanning in-tree on all three charts — including all base-stable trees (sink $s = 0$ on Chart 0) and all boundary cases ($\mu = 0$ parallel prisms, $s = 0$ degenerate limit, and $t_0 = \frac{3}{5}$ seam) — is certified directly by the exact box certificate above, with no uncertified edge cases.

### Binary Certificate Format

- Header (4 bytes): `[mu_num, mu_den, n_trees_lo, n_trees_hi]` (`[2, 5, 207, 3]` for $975$ trees).
- For each tree in the deterministic enumeration order (225 Chart 0, 375 Chart 1, 375 Chart 2), a prefix-order stream of single-byte tags:
  - `0`, `1`, `2`: split box along axis `tag` at midpoint, followed by left child then right child;
  - `3`: empty pruned box (Chart 2 only, strictly verified $\ell_0 \ell_1 \ell_2 > 1 - \mu$);
  - `4`: leaf with new $y$ vector, followed by $m = \deg(\text{sink}) + 4$ unsigned bytes ($y_j \in \{0, \dots, 255\}$, $\sum y_j > 0$), pushed into the 64-slot circular ring buffer;
  - `16..79`: leaf reusing ring slot `tag - 16`.
- Total bytes consumed must equal `len(raw)` with zero trailing bytes.

### Reproducing

```bash
python3 -I submission/run.py
```

Outputs `# certified F_min >= 6: 975/975 spanning in-trees, 113140 exact leaves (5244 y vectors)` followed by `{"interval": ["6", "14"]}`. If any check fails, the program falls back safely to `{"interval": ["5", "14"]}`.

## References

1. J. H. Conway and R. K. Guy, *Stability of polyhedra*, SIAM Review **11** (1969), 78–82.
2. A. Reshetov, *A unistable polyhedron with 14 faces*, Int. J. Comput. Geom. Appl. **24** (2014), 39–59.
3. G. Domokos and P. L. Várkonyi, *Geometry and self-righting of turtles*, Proc. R. Soc. B **275** (2008), 11–17.
4. S. Bozóki, G. Domokos, D. Papp, and K. Regős, *The smallest mono-unstable, homogeneous convex polyhedron has at least 7 vertices*, arXiv:2401.17906 (2024).
