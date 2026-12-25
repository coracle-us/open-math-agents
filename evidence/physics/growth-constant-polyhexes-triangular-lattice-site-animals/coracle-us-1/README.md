# Certified upper bound for the growth constant of polyhexes

We prove and certify the rigorous enclosure

$$\lambda_H \in [4.80,\; 5.875] = \left[\frac{24}{5},\; \frac{47}{8}\right],$$

strictly improving the best previously proved upper bound $\lambda_H \le 5.9047$ (Vöge and Guttmann, *Theoret. Comput. Sci.* 307 (2003) 433–453) by $-0.0297$. The lower endpoint $4.80$ is the refereed bound from the same paper permitted by the problem statement.

## 1. Canonical DFS exploration of fixed polyhexes

Represent the triangular lattice (dual to the hexagonal tiling) in axial coordinates $\mathbb{Z}^2$ with counterclockwise unit neighbor directions
$$N = \bigl((1,0),\,(0,1),\,(-1,1),\,(-1,0),\,(0,-1),\,(1,-1)\bigr).$$
Impose the total order $\operatorname{lkey}(x,y) = (x,-y)$. Every fixed polyhex $S\subset\mathbb{Z}^2$ of size $n\ge 1$ has a unique translate whose $\operatorname{lkey}$-minimum site is $U_0 = (1,-1)$.

Define the canonical local frame with parent $P_0 = (0,0)$ and current site $U_0 = (1,-1)$. For any adjacent pair $(p,u)$ with $u - p = N[d]$, let $\operatorname{fwd}(\cdot;u,p)$ be the unique orientation-preserving lattice isometry mapping $(P_0,U_0)\mapsto (p,u)$ (rotation by $d-5\pmod 6$ around $P_0$, followed by translation to $p$). In the canonical frame, the three remaining neighbors of $U_0$ in counterclockwise order are
$$\mathrm{SLOTS} = \bigl((1,-2),\,(2,-2),\,(2,-1)\bigr),$$
while the two neighbors flanking $P_0$ are $P_{\mathrm{cw}}=(0,-1)$ and $P_{\mathrm{ccw}}=(1,0)$. We also fix the two-cell export target
$$T = \bigl((2,0),\,(1,1)\bigr).$$

Given a polyhex $S$ with $\min_{\operatorname{lkey}} S = U_0$, observe that all three sites $P_0=(0,0)$, $P_{\mathrm{cw}}=(0,-1)$, and $P_{\mathrm{ccw}}=(1,0)$ have $\operatorname{lkey}$ strictly smaller than $\operatorname{lkey}(U_0)=(1,1)$, so none of them lies in $S$. Initialize the set of **claimed** sites to
$$C = \{P_0,\, P_{\mathrm{cw}},\, P_{\mathrm{ccw}},\, U_0\},$$
marking $P_0, P_{\mathrm{cw}}, P_{\mathrm{ccw}}$ as `OUT` and $U_0$ as `IN`. Execute a recursive DFS `visit(u, p)`:
1. By invariant, $\operatorname{fwd}(\{P_0, U_0, P_{\mathrm{cw}}, P_{\mathrm{ccw}}\}; u, p) \subseteq C$.
2. Immediately claim every site $w\in \operatorname{fwd}(\mathrm{SLOTS}; u, p)$ not yet in $C$, adding $w$ to $C$ and marking it `IN` if $w\in S$, else `OUT`.
3. Recursively call `visit(w, u)` in order `pos = 0, 1, 2` for each newly marked `IN` site $w$.

Because $S$ is connected and every neighbor of every visited site is claimed upon entry, this DFS visits every site of $S$ exactly once and determines a unique rooted ordered spanning tree of $S$ (injective encoding of $S$).

## 2. Soundness of the 156-state polynomial recurrence

Let $C_{\mathrm{before}}(u)$ and $C_{\mathrm{after}}(u)$ denote the set $C$ immediately before and immediately after `visit(u, p)`. Track a state triple $(fm, em, t)$ where:
- $fm \in \{0,\dots,7\}$ is a **superset** bitmask of the truly unclaimed slots of $u$: bit `pos` is $1$ whenever $\operatorname{fwd}(\mathrm{SLOTS}[\mathrm{pos}]; u, p)\notin C_{\mathrm{before}}(u)$.
- $em \in \{0,\dots,3\}$ is a **proven-claimed subset** bitmask of $T$: bit $j$ is $1$ only if $\operatorname{fwd}(T[j]; u, p)\in C_{\mathrm{after}}(u)$.
- $t\in\{-4,\dots,4\}$ is the signed run length of consecutive `pos = 0` steps ($t\in\{1,2,3,4\}$) or consecutive `pos = 2` steps ($t\in\{-1,-2,-3,-4\}$) ending at $u$ (with $t=0$ at the root and immediately after any `pos = 1` step).

### Lemma 1 (Base claimed set and sibling export)
1. When `visit(u, p)` enters step 3, all $7$ sites in $\mathrm{BASE} = \{P_0, U_0, P_{\mathrm{cw}}, P_{\mathrm{ccw}}\}\cup\mathrm{SLOTS}$ lie in $C$. Thus clearing any slot of child `pos` that lies in $\mathrm{BASE}$ preserves the superset invariant on $fm$.
2. When child `pos` returns with proven export mask $cem$, every site in `child_slots[pos]` (all neighbors of `pos` claimed upon entry) and every site in $\operatorname{fwd}(T_k; \mathrm{SLOTS}[\mathrm{pos}], U_0)$ with $(cem\gg k)\&1=1$ lies in $C_{\mathrm{after}}(\mathrm{pos}) \subseteq C_{\mathrm{before}}(\mathrm{pos}')$ for all $\mathrm{pos}'>\mathrm{pos}$, and also in $C_{\mathrm{after}}(u)$. Thus clearing those slots of future siblings and OR-ing their $T$-projections into $em$ preserves both invariants.

### Lemma 2 (6-cycle return elimination at $t = \pm 4$)
Direct verification over all $6$ lattice directions (checked inside `run.py`) establishes that for any starting edge $(p,u)$:
- After $4$ consecutive `pos = 0` steps from $(p,u)$, the `pos = 0` slot of the resulting node is identically $p$.
- After $4$ consecutive `pos = 2` steps from $(p,u)$, the `pos = 2` slot of the resulting node is identically $p$.

Because $p$ is either an ancestor in $S$ or the root's virtual parent $P_0$ (with $\operatorname{lkey}(P_0)<\operatorname{lkey}(U_0)$), $p\in C_{\mathrm{before}}$ unconditionally. Clearing bit $0$ when $t=+4$ and bit $2$ when $t=-4$ therefore preserves the superset invariant on $fm$.

### Lemma 3 (Generating-function domination and supersolution bound)
For each state $s = (fm, em, t)$, define the polynomial recurrence $G_s(x) = x\,P_s(G(x))$ summing over all subsets of effective free slots $efm$ (taking branch `0` for empty or already-claimed slots and branch `1` for newly claimed `IN` children, summing over realizable child export masks $cem$). By structural induction on DFS subtrees (since choosing branch `0` for any slot already claimed externally only drops claimed bits from $em$, keeping $em_{\mathrm{model}}\subseteq em_{\mathrm{real}}$ and preserving the superset invariant for later siblings), every fixed polyhex $S$ of size $n$ yields at least one valid model tree of size $n$ rooted at $(fm=7, em, t=0)$ for some $em$. Therefore
$$H(n) \le \sum_{em} [x^n]\,G_{(7,em,0)}(x).$$

Now suppose $x = p/q \in \mathbb{Q}_{>0}$ and there exists a strictly positive rational vector $v_s = V_s/S > 0$ ($V_s\in\mathbb{Z}_{>0}$, $S=10^9$) satisfying
$$v_s \ge x\,P_s(v) \qquad \text{for every reachable state } s.$$
Since every polynomial $P_s$ has non-negative coefficients, induction on the truncation degree $N$ shows that the truncated power-series values satisfy $G_s^{(N)}(x) \le v_s$ for all $N\ge 0$ and all $s$. Hence $\sum_{n\ge 1} H(n)x^n \le \sum_{em} v_{(7,em,0)} < \infty$, which implies $\limsup_{n\to\infty} H(n)^{1/n} \le 1/x = q/p$.

## 3. Exact integer verification

Clearing denominators in $v_s \ge (x_{\mathrm{num}}/x_{\mathrm{den}})P_s(v)$ with degree $\le 3$ yields the exact integer inequality
$$x_{\mathrm{den}}\,S^2\,V_s \;\ge\; x_{\mathrm{num}} \sum_{(\mathrm{mult},\,\mathrm{kids})\in\mathrm{rules}[s]} \mathrm{mult}\cdot S^{3-|\mathrm{kids}|}\prod_{k\in\mathrm{kids}} V_k.$$

In `run.py`, we set $x = 8/47$ ($1/x = 47/8 = 5.875$) and $S = 10^9$:
1. Build the exact state space (`156` reachable states, `818` aggregated polynomial rules) after verifying the lattice rotation, root lex-order inequalities, and 6-cycle return identities for all $6$ directions.
2. Run untrusted floating-point fixed-point iteration to obtain an approximate vector, then round and polish monotonically by exact integer ceiling updates $V_s \leftarrow \max(V_s, \lceil \mathrm{rhs}_s / (x_{\mathrm{den}} S^2)\rceil)$.
3. Audit every single one of the `156` states independently in exact arbitrary-precision Python integer arithmetic: all $V_s > 0$ ($\max V_s = 475{,}613{,}744$) and every inequality holds with minimum slack $10^{18} > 0$.

Thus $\lambda_H \le 47/8 = 5.875$.

## 4. Reproducibility and resource usage

- `run.py` (11,568 bytes) uses only the Python standard library (`fractions`, `json`, `sys`), contains zero floating-point arithmetic in the verification logic, and fails safe to `["4.80", "5.91"]` if any check fails.
- Runtime: ~0.16 s under `python3 -I run.py` with negligible memory.
- Output (last stdout line): `{"interval": ["4.80", "5.875"]}`, matching `claim.json` (32 bytes).
