# Certified Lower Bound for the Simple Cubic Lattice Dimer Constant

## Result

We prove rigorously that the dimer constant $\ell_3$ of the simple cubic lattice $\mathbb{Z}^3$,
$$
\ell_3 = \lim_{\substack{n \to \infty \\ n\text{ even}}} \frac{\log M(\Lambda_n)}{n^3}, \qquad \Lambda_n = (\mathbb{Z}/n\mathbb{Z})^3,
$$
satisfies the certified enclosure
$$
\ell_3 \in [0.4448662593,\; 0.4576].
$$
The lower endpoint improves the published baseline `0.441075` (Csikvári 2016,
$\tfrac12\log(5^5/6^4) + 0.001$) by **+0.0037912593** (a **3.79×** larger gap
above the Minc–Schrijver bound $\tfrac12\log(5^5/6^4) \approx 0.4400758426$,
closing **34.7%** of the open window $[0.441075, 0.452010]$). It also exceeds
the unreferenced analytic lower bound $\tfrac12\log(3125/1296) + 47/10000 \approx 0.4447758426$
by **+0.0000904167**. The upper endpoint `0.4576` is the established Lundow
(2001) bound cited in the problem specification.

## Complete Self-Contained Proof

Fix any even integer $n \ge 4$, and let $G = \Lambda_n = (\mathbb{Z}/n\mathbb{Z})^3$
with $N = n^3$ vertices, degree $d = 6$, and $E = 3N$ edges. Because $n$ is even,
$G$ is bipartite (colored by $(x_1 + x_2 + x_3) \bmod 2$), vertex-transitive,
edge-transitive, and possesses at least one perfect matching (e.g., the parallel
edges $\{((2k, y, z), (2k+1, y, z))\}$), so $M(G) \ge 1$.

For any finite graph $H$ and dimer activity $z > 0$, define the monomer-dimer
partition function
$$
Z_H(z) = \sum_{M \in \mathcal{M}(H)} z^{|M|},
$$
summing over all matchings $M$ of $H$, and write $\mathbb{P}_{H,z}(M) = z^{|M|}/Z_H(z)$.
For $G = \Lambda_n$, by vertex- and edge-transitivity, let
$$
p(z) = \mathbb{P}_{G,z}(v\text{ unmatched}) = \frac{Z_{G\setminus v}(z)}{Z_G(z)},
\qquad
q(z) = \mathbb{P}_{G,z}(e \in M) = z\,\frac{Z_{G\setminus\{u,v\}}(z)}{Z_G(z)}
$$
for any vertex $v$ and any edge $e = uv$. Since the 6 incident edges at $v$ and
the event that $v$ is unmatched partition the sample space, $6q(z) + p(z) = 1$.
Let $\theta(z) = 6q(z) = 1 - p(z) = \frac{2}{N}\mathbb{E}_{G,z}[|M|]$ be the
expected fraction of matched vertices. Since $\frac{d\theta}{d\log z} = \frac{2}{N}\operatorname{Var}_{G,z}(|M|) > 0$,
$\theta : (0,\infty) \to (0,1)$ is a smooth strictly increasing bijection with
smooth inverse $z(\theta)$.

### Step 1: Exact Entropy-Gap Integral

Define $H(\theta) = \frac{1}{N}\log Z_G(z(\theta)) - \frac{\theta}{2}\log z(\theta)$
for $\theta \in (0, 1)$. Differentiating and using
$\frac{z Z_G'(z)}{Z_G(z)} = \mathbb{E}[|M|] = \frac{N\theta}{2}$, the $z'(\theta)$
terms cancel identically:
$$
H'(\theta) = -\frac{1}{2}\log z(\theta).
$$
As $\theta \to 0^+$ ($z \to 0^+$), $Z_G(z) = 1 + 3Nz + O(z^2)$ and $\theta = O(z)$,
so $H(\theta) \to 0$. As $\theta \to 1^-$ ($z \to \infty$), write
$Z_G(z) = z^{N/2}(M(G) + \sum_{k < N/2} m_k z^{k - N/2})$; since $M(G) \ge 1$,
$$
0 \le 1 - \theta = \frac{2}{N}\frac{\sum_{k < N/2}(N/2-k)m_k z^{k-N/2}}{M(G) + \sum_{k < N/2} m_k z^{k-N/2}} = O(z^{-1}),
$$
so $(1-\theta)\log z \to 0$ and $H(\theta) \to \frac{1}{N}\log M(G)$.

Compare with the Bethe activity $z_6(q) = \frac{q(1-q)}{(1-6q)^2}$ for $q \in (0, 1/6)$.
Direct differentiation confirms that
$$
F(q) = -\tfrac13(1-6q)\log(1-6q) - q\log q + (1-q)\log(1-q)
$$
satisfies $F'(q) = 2\log(1-6q) - \log q - \log(1-q) = -\log z_6(q)$, with
$F(0^+) = 0$ and
$$
3F(\tfrac16) = 3\Big(\tfrac16\log 6 + \tfrac56\log\tfrac56\Big)
= \tfrac12\log\frac{5^5}{6^4} = \tfrac12\log\frac{3125}{1296}.
$$
Substituting $q = \theta/6$ ($d\theta = 6\,dq$) yields the exact identity (for
every $0 < \varepsilon < 1/12$, then letting $\varepsilon \to 0^+$):
$$
\frac{\log M(G)}{N} - \frac{1}{2}\log\frac{3125}{1296}
= \lim_{\varepsilon \to 0^+} 3 \int_{\varepsilon}^{1/6-\varepsilon} \log\!\left(\frac{z_6(q)}{z(6q)}\right) dq.
$$

### Step 2: Exact Bipartite Alternating-Path Identity

**Lemma 1.** *Let $H = (A \cup B, E)$ be any finite bipartite graph, $u \in A$,
$v \in B$, and $z > 0$. Then*
$$
Z_H(z)\,Z_{H\setminus\{u,v\}}(z) - Z_{H\setminus u}(z)\,Z_{H\setminus v}(z)
= \sum_{P \in \mathrm{SAP}(H;\,u\to v)} z^{|P|} \big(Z_{H\setminus V(P)}(z)\big)^2,
$$
*where the sum runs over all simple (self-avoiding) paths $P$ in $H$ from $u$ to $v$,
and $|P|$ is the number of edges of $P$.*

*Proof.* Interpret the left-hand side as the weighted difference between
$\mathcal{S}_1 = \mathcal{M}(H) \times \mathcal{M}(H\setminus\{u,v\})$ and
$\mathcal{S}_2 = \mathcal{M}(H\setminus u) \times \mathcal{M}(H\setminus v)$,
where a pair $(M_1, M_2)$ has weight $z^{|M_1|+|M_2|}$. Form the symmetric
difference multigraph $M_1 \Delta M_2$ (a vertex-disjoint union of alternating
cycles, alternating paths, and isolated vertices).
- In $\mathcal{S}_1$, $u, v \notin V(M_2)$, so each of $u, v$ has degree $\le 1$
  in $M_1 \Delta M_2$ (matched only in $M_1$ if at all).
- In $\mathcal{S}_2$, $u \notin V(M_1)$ and $v \notin V(M_2)$, so $u$ can only
  touch $M_2$ and $v$ can only touch $M_1$.

Let $K_u$ be the connected component of $u$ in $M_1 \Delta M_2$.
- If $v \notin K_u$, swapping $M_1 \leftrightarrow M_2$ on all edges of $K_u$
  (leaving isolated $\{u\}$ unchanged) preserves weights and gives a bijection
  between $\mathcal{S}_1 \cap \{v \notin K_u\}$ and $\mathcal{S}_2 \cap \{v \notin K_u\}$.
- If $v \in K_u$, then $K_u$ is an alternating path $P$ between $u \in A$ and
  $v \in B$. Because $H$ is bipartite, $|P|$ is odd, so the first and last edges
  of $P$ must belong to the same matching. Thus $\mathcal{S}_2 \cap \{v \in K_u\} = \emptyset$,
  while in $\mathcal{S}_1$ the first, third, ..., last edges of $P$ must lie in
  $M_1$ and the remaining even edges of $P$ must lie in $M_2$. This uniquely
  fixes $(M_1, M_2)$ on $E(P)$ with weight $z^{|P|}$, leaving an arbitrary pair
  of matchings on $H \setminus V(P)$, which sums to $(Z_{H\setminus V(P)}(z))^2$. $\square$

Apply Lemma 1 to $H = G - e$, where $e = uv$ is the edge $(0,0,0)\text{--}(1,0,0)$.
Note that $Z_{G-e} = (1-q)Z_G$, $z Z_{G\setminus\{u,v\}} = q Z_G$, and
$Z_{G\setminus u} = Z_{G\setminus v} = p Z_G$, so
$$
\frac{Z_{G-e} Z_{G\setminus\{u,v\}}}{Z_{G\setminus u} Z_{G\setminus v}}
= \frac{q(1-q)}{z p^2} = \frac{z_6(q)}{z}.
$$
Dividing Lemma 1 by $Z_{G\setminus u} Z_{G\setminus v} = p^2 Z_G^2$ gives
$$
\frac{z_6(q)}{z} = 1 + \sum_{P \in \mathrm{SAP}(G-e;\,u\to v)} z^{|P|} \frac{Z_{G\setminus V(P)}(z)^2}{p^2 Z_G(z)^2}
= 1 + \frac{1}{z p^2} \sum_{P \in \mathrm{SAP}(G-e;\,u\to v)} \left(z^{(|P|+1)/2} \frac{Z_{G\setminus V(P)}(z)}{Z_G(z)}\right)^2.
$$
Note that for every odd-length simple path $P$ from $u$ to $v$, the $(|P|+1)/2$
odd edges of $P$ form a matching $M_P$ covering $V(P)$, so
$z^{(|P|+1)/2} Z_{G\setminus V(P)}(z) / Z_G(z) = \mathbb{P}_{G,z}(M_P \subseteq M)$.

### Step 3: Retention of 4 Length-3 and 12 Length-7 Paths

In $G - e$ (for every even $n \ge 4$), we drop all terms except the following 16
pairwise distinct simple paths from $u = (0,0,0)$ to $v = (1,0,0)$:

1. **4 paths of length 3** (the four unit squares containing $e$):
   $(0,0,0) \to s\mathbf{e}_j \to \mathbf{e}_1 + s\mathbf{e}_j \to (1,0,0)$
   for $j \in \{2,3\}$ and $s \in \{\pm 1\}$.
   By cubic symmetry, each has identical probability
   $$
   q_{\mathrm{opp}}(z) := \mathbb{P}_{G,z}(e_1, e_3 \in M),
   $$
   where $e_1, e_3$ are two opposite edges of a coordinate unit square.

2. **12 paths of length 7** symmetric under the reflection
   $\Theta_1(x_1, x_2, x_3) = (1 - x_1 \bmod n, x_2, x_3)$:
   - *Type A (4 planar paths)*, $j \in \{2,3\}$, $s \in \{\pm 1\}$:
     $$(0,0,0) \to (-1,0,0) \to (-1,s\mathbf{e}_j) \to (0,s\mathbf{e}_j) \to (1,s\mathbf{e}_j) \to (2,s\mathbf{e}_j) \to (2,0,0) \to (1,0,0).$$
     Since $n \ge 4$, the $x_1$-coordinates $\{n-1, 0, 1, 2\}$ are all distinct.
   - *Type B (8 cube paths)*, ordered $(j,k) \in \{(2,3),(3,2)\}$, $s_j, s_k \in \{\pm 1\}$:
     $$(0,0,0) \to s_j\mathbf{e}_j \to s_j\mathbf{e}_j + s_k\mathbf{e}_k \to s_k\mathbf{e}_k \to \mathbf{e}_1 + s_k\mathbf{e}_k \to \mathbf{e}_1 + s_j\mathbf{e}_j + s_k\mathbf{e}_k \to \mathbf{e}_1 + s_j\mathbf{e}_j \to (1,0,0).$$

   All 12 paths are pairwise distinct (distinguished by their first two steps
   $v_1, v_2$), avoid $e$, and have the exact same structural property:
   splitting $G$ along the bond planes $x_1 = \tfrac12$ and $x_1 = \tfrac{n}{2} + \tfrac12$
   into $\Lambda_- = \{x_1 \in \{0, n-1, \dots, n/2+1\}\}$ and
   $\Lambda_+ = \{x_1 \in \{1, 2, \dots, n/2\}\}$ with cut $C_1$, the first two
   odd edges $e_1 = v_0 v_1$ and $e_3 = v_2 v_3$ lie entirely in $\Lambda_-$ and
   are opposite edges of a coordinate unit square, the last two odd edges are
   their exact mirrors $\Theta_1(e_1) = v_7 v_6$ and $\Theta_1(e_3) = v_5 v_4$ in
   $\Lambda_+$, and the two edges $c_0 = v_0 v_7$ and $c_3 = v_3 v_4$ lie in the
   cut $C_1$ and are opposite edges of a coordinate unit square.

Denoting the 4-edge probability of each such path $P$ by $q_4(P)$, retaining only
these $4 + 12 = 16$ paths yields
$$
q(1-q) \ge z p^2 + 4 q_{\mathrm{opp}}^2 + \sum_{P} q_4(P)^2,
$$
and therefore (since $z p^2 > 0$ implies the denominator is strictly positive)
$$
\frac{z_6(q)}{z} = \frac{q(1-q)}{z p^2} \ge \left(1 - \frac{4 q_{\mathrm{opp}}^2 + \sum_{P} q_4(P)^2}{q(1-q)}\right)^{-1}.
$$

### Step 4: Bond-Plane Reflection Positivity with Exclusion

**Lemma 2.** *For any even $n \ge 4$ and any $z > 0$, let $q = q(z)$ and
$q_{\mathrm{opp}} = q_{\mathrm{opp}}(z)$. Then:*
1. $q_{\mathrm{opp}} \ge q_{\mathrm{rp}}(q) := \frac{-(1-2q) + \sqrt{(1-2q)^2 + 4q^2}}{2}$;
2. *for each of the 12 length-7 paths $P$ above,*
   $q_4(P) \ge q_4(q) := \frac{q_{\mathrm{rp}}(q)^2}{1 - 2q + q_{\mathrm{rp}}(q)} = \frac{q_{\mathrm{rp}}(q)^3}{q^2}$.

*Proof.* Split $G = \Lambda_n$ ($n \ge 4$ even) along two parallel bond planes
into exact mirror halves $\Lambda_-$ and $\Lambda_+$ with involution $\Theta$
mapping $\Lambda_-$ bijectively onto $\Lambda_+$. Every cut edge in $C$ between
$\Lambda_-$ and $\Lambda_+$ has the form $(w, \Theta(w))$. Consequently,
conditioning on $S = M \cap C$ decouples the matching measures on
$\Lambda_- \setminus V_-(S)$ and $\Lambda_+ \setminus V_+(S) = \Theta(\Lambda_- \setminus V_-(S))$
into two independent, isomorphic copies.

Therefore, for **any** event $A$ depending only on edges inside $\Lambda_-$,
writing $a(S) = \mathbb{P}_{G,z}(A \mid M \cap C = S)$, we have
$\mathbb{P}_{G,z}(A \cap \Theta(A)) = \mathbb{E}_S[a(S)^2]$ and
$\mathbb{P}_{G,z}(A) = \mathbb{E}_S[a(S)]$.
If moreover two cut edges $c_0, c_3 \in C$ are opposite edges of a unit square
and each shares an endpoint with an edge required by $A$, then $a(S) = 0$ outside
the event $E_0 = \{c_0 \notin S,\; c_3 \notin S\}$. By inclusion–exclusion and
cubic symmetry,
$$
\mathbb{P}(E_0) = 1 - \mathbb{P}(c_0 \in M) - \mathbb{P}(c_3 \in M) + \mathbb{P}(c_0, c_3 \in M) = 1 - 2q + q_{\mathrm{opp}}.
$$
By Cauchy–Schwarz,
$$
\mathbb{P}(A)^2 = \big(\mathbb{E}[a(S)\mathbf{1}_{E_0}]\big)^2
\le \mathbb{E}[a(S)^2\mathbf{1}_{E_0}]\,\mathbb{P}(E_0)
= \mathbb{P}(A \cap \Theta(A))\,(1 - 2q + q_{\mathrm{opp}}).
$$

- **Part 1:** Take $\Theta = \Theta_2(x_1, x_2, x_3) = (x_1, 1 - x_2 \bmod n, x_3)$,
  $A = \{e_1 \in M\}$ where $e_1 = (0,0,0)\text{--}(1,0,0) \subset \Lambda_-$,
  and $c_0 = (0,0,0)\text{--}(0,1,0)$, $c_3 = (1,0,0)\text{--}(1,1,0)$.
  Then $\mathbb{P}(A) = q$ and $\mathbb{P}(A \cap \Theta(A)) = q_{\mathrm{opp}}$,
  giving $q_{\mathrm{opp}}^2 + (1-2q)q_{\mathrm{opp}} - q^2 \ge 0$. Since
  $q_{\mathrm{opp}} \ge 0$, taking the positive root yields $q_{\mathrm{opp}} \ge q_{\mathrm{rp}}(q)$.
- **Part 2:** Take $\Theta = \Theta_1$, $A = \{e_1, e_3 \in M\}$ for any of the
  12 length-7 paths $P$, and $c_0 = v_0 v_7, c_3 = v_3 v_4$. Then
  $\mathbb{P}(A) = q_{\mathrm{opp}}$ and $\mathbb{P}(A \cap \Theta(A)) = q_4(P)$,
  giving $q_4(P) \ge \frac{q_{\mathrm{opp}}^2}{1 - 2q + q_{\mathrm{opp}}}$.
  Since $x \mapsto \frac{x^2}{1 - 2q + x}$ has derivative
  $\frac{x(2 - 4q + x)}{(1 - 2q + x)^2} > 0$ for all $x > 0$ and $q \in (0, 1/6]$,
  substituting $q_{\mathrm{opp}} \ge q_{\mathrm{rp}}(q)$ gives
  $q_4(P) \ge q_4(q)$. Finally, $q_{\mathrm{rp}}(1 - 2q + q_{\mathrm{rp}}) = q^2$
  implies $q_4(q) = q_{\mathrm{rp}}(q)^3 / q^2$. $\square$

### Step 5: Final Integral Bound

Combining Steps 1–4 and noting that $x \mapsto -\log(1-x)$ is strictly
increasing on $[0, 1)$, we obtain for every even $n \ge 4$:
$$
\frac{\log M(\Lambda_n)}{n^3} \ge \frac{1}{2}\log\frac{3125}{1296} + 3 \int_0^{1/6} g(q)\,dq,
$$
where, via the singularity-free substitution
$r(q) := q_{\mathrm{rp}}(q)/q = \frac{2q}{(1-2q) + \sqrt{(1-2q)^2 + 4q^2}}$
(so $q_4(q) = q\,r(q)^3$),
$$
g(q) = -\log\!\left(1 - \frac{q\,\big(4\,r(q)^2 + 12\,r(q)^6\big)}{1 - q}\right), \qquad q \in [0, \tfrac16].
$$
Since the right-hand side is independent of $n$, taking $n \to \infty$ gives the
same lower bound on $\ell_3$.

## Certified Numerical Evaluation (`run.py`)

`run.py` uses `mpmath==1.3.0` (`mpmath.iv` at 80 decimal digits) to compute a
rigorous enclosure of
$$
\frac{1}{2}\log\frac{3125}{1296} + 3\int_0^{1/6} g(q)\,dq.
$$
The interval $[0, 1/6]$ is partitioned into $M = 1000$ uniform subintervals
$[a_j, b_j]$ of width $h = \frac{1}{6M}$. On every subinterval, `Jet2`
(exact interval 2-jet automatic differentiation over `mpmath.iv`) evaluates
a rigorous lower bound $d_j \le \min_{q \in [a_j, b_j]} g''(q)$ (certifying
$g''(q) \ge 0$ everywhere on $[0, 1/6]$). By Taylor's theorem around the
midpoint $m_j = (a_j + b_j)/2$,
$$
\int_{a_j}^{b_j} g(q)\,dq \ge h\,g(m_j) + \frac{h^3}{24}\,d_j,
$$
which holds regardless of the sign of $d_j$. Summing over $j = 0, \dots, M-1$,
multiplying by $3$, adding $\frac{1}{2}\log\frac{3125}{1296}$, and flooring
to 10 decimal places yields `0.4448662593`. Runtime is ~0.3 s under
`python3 -I`. On any unexpected exception, `run.py` emits the proven fallback
`["0.440", "0.4576"]`.
