# Certified upper bound for the growth constant of polycubes

We prove and certify the rigorous enclosure

$$\lambda_3 \in [6.3795,\; 9.26] = \left[\frac{12759}{2000},\; \frac{463}{50}\right],$$

strictly improving the best previously proved upper bound $\lambda_3 \le 9.3835$ (Barequet and Shalah, *Algorithmica* 84 (2022), arXiv:1906.11447) by $-0.1235$. The lower endpoint $6.3795$ is the refereed Barequet–Shalah bound from $A_3(19)$ permitted by the problem statement.

## 1. Canonical DFS exploration of fixed polycubes

Consider the simple cubic lattice $\mathbb{Z}^3$ with standard lexicographic order. Every fixed polycube $S\subset\mathbb{Z}^3$ of size $n\ge 1$ has a unique translate whose lexicographically minimum cell is $U_0 = (0,0,0)$.

Set virtual parent $P_0 = (-1,0,0)$. In the canonical right-handed local frame $(P_0, U_0)$ with axes $(e_x, e_y, e_z) = ((1,0,0),(0,1,0),(0,0,1))$, the five non-parent neighbors of $U_0$ are
$$\mathrm{SL} = \bigl((0,1,0),\,(0,0,1),\,(0,-1,0),\,(0,0,-1),\,(1,0,0)\bigr),$$
consisting of four side neighbors (`pos = 0,1,2,3`) and one forward neighbor (`pos = 4`).

When moving from $(p, u)$ to a child `pos` at $w = u + \mathrm{SL}[\mathrm{pos}]$, assign $w$ the right-handed frame:
- For a side child (`pos` $\in\{0,1,2,3\}$): $e_x' = w - u$, $e_y' = -(u - p)$ (so local slot `0` of $w$ points directly to $p + (w-u)$, a side neighbor of $p$), and $e_z' = e_x' \times e_y'$.
- For the forward child (`pos = 4`): keep the frame unchanged ($e_x' = e_x, e_y' = e_y, e_z' = e_z$).

For any fixed polycube $S$ with $\min_{\mathrm{lex}} S = U_0$, note that $P_0 = (-1,0,0)$ and all four side neighbors of $P_0$ — namely $(-1,\pm 1,0)$ and $(-1,0,\pm 1)$ — have $x = -1 < 0$, and $(0,-1,0), (0,0,-1)$ also precede $U_0$ lexicographically. Hence all seven of these sites lie outside $S$. Initialize the set of **claimed** sites to
$$C = \{P_0, U_0\} \cup \mathrm{sides}(P_0) \cup \{(0,-1,0), (0,0,-1)\},$$
with $U_0$ marked `IN` and all other sites marked `OUT`. Run the recursive DFS `visit(u, frame)`:
1. By invariant, $\{p, u\} \cup \mathrm{sides}(p) \subseteq C_{\mathrm{before}}(u)$, where $\mathrm{sides}(p)$ denotes the four neighbors of $p$ orthogonal to $u - p$.
2. Immediately claim every site $w\in\mathrm{SL}(u)$ not yet in $C$, adding it to $C$ and marking it `IN` iff $w\in S$, else `OUT`.
3. Recursively call `visit(w, child_frame)` in order `pos = 0, 1, 2, 3, 4` for each newly marked `IN` site $w$.

Because $S$ is connected and every neighbor of every visited site is claimed upon entry, this DFS visits every site of $S$ exactly once and determines a unique rooted ordered spanning tree of $S$ (injective encoding of $S$).

## 2. Soundness of the 192-state DFA polynomial recurrence

Each node in the model tree carries a state $(fm, st)\in\{0,\dots,31\}\times\{0,\dots,5\}$ ($32\times 6 = 192$ states, `1,210` aggregated polynomial rules):
- $fm$ is a $5$-bit **superset** mask of the truly unclaimed slots among $\mathrm{SL}(u)$: bit `pos` is $1$ whenever $\mathrm{SL}(u)[\mathrm{pos}]\notin C_{\mathrm{before}}(u)$.
- $st$ is a $6$-state DFA tracking the relevant suffix of recent move indices:
  - `0`: root, or immediately after a forward move `pos = 4`;
  - `1`: after a side move `s` $\in\{0,1,2,3\}$ not ending in `(s,1)`, `(s,3)`, `(s,1,3)`, or `(s,3,1)`;
  - `2`: suffix `(s, 1)` for some side move `s`;
  - `3`: suffix `(s, 3)` for some side move `s`;
  - `4`: suffix `(s, 1, 3)` for some side move `s`;
  - `5`: suffix `(s, 3, 1)` for some side move `s`.

### Lemma 1 (Base and sibling claim exclusions)
1. Upon entering step 3 of `visit(u, frame)`, every site in $\mathrm{BASE} = \{P_0, U_0\}\cup\mathrm{sides}(P_0)\cup\mathrm{SL}$ lies in $C$. Clearing any slot of child `pos` that lies in $\mathrm{BASE}$ (via `cbk[pos]`; in particular, slot `0` for every side child `pos < 4`) preserves the superset invariant on $fm$.
2. Before recursing on child `pos`, every earlier newly-`IN` child `prev < pos` has already entered and returned, so all five sites of `child_slots[prev]` lie in $C_{\mathrm{before}}(\mathrm{pos})$. Clearing `kmat[prev][pos]` preserves the superset invariant on $fm$.

### Lemma 2 (Length-4 side-neighbor return at $st \in \{4, 5\}$)
Direct verification over all $24$ proper rotations of $\mathbb{Z}^3$ (checked inside `run.py`) establishes that for any starting frame $(p, u)$ and any side move $s\in\{0,1,2,3\}$:
- The length-$4$ move sequence `(s, 1, 3, 1)` lands identically on a site in $\mathrm{sides}(p)$.
- The length-$4$ move sequence `(s, 3, 1, 3)` lands identically on a site in $\mathrm{sides}(p)$.

Because $\mathrm{sides}(p)\subseteq C_{\mathrm{before}}$ unconditionally (both for interior ancestors by step 1 of the invariant and for the root's virtual parent $P_0=(-1,0,0)$ whose side neighbors all have $x=-1<0$), clearing bit `1` when $st=4$ and clearing bit `3` when $st=5$ preserves the superset invariant on $fm$.

### Lemma 3 (Generating-function domination and supersolution bound)
For each state $s = (fm, st)$, let $G_s(x) = x\,P_s(G(x))$ sum over all subsets of effective free slots $efm$ (taking branch `0` for empty or already-claimed slots and branch `1` for newly claimed `IN` children). By structural induction on DFS subtrees, every fixed polycube of size $n$ maps injectively to a valid model tree of size $n$ rooted at $(fm_0 = 19, st_0 = 0)$ (slots `0,1,4`), so $A_3(n) \le [x^n] G_{(19,0)}(x)$.

If $x = x_{\mathrm{num}}/x_{\mathrm{den}} \in \mathbb{Q}_{>0}$ and there exists a strictly positive rational vector $v_s = V_s/S > 0$ ($V_s\in\mathbb{Z}_{>0}$, $S = 10^9$) satisfying $v_s \ge x\,P_s(v)$ for all $192$ states, induction on truncation degree gives $G_s^{(N)}(x)\le v_s$ for all $N$, hence $\sum_{n\ge 1} A_3(n)x^n \le v_{(19,0)} < \infty$ and $\lambda_3 \le 1/x = x_{\mathrm{den}}/x_{\mathrm{num}}$.

## 3. Exact integer verification

Since each polynomial $P_s$ has degree at most $5$, clearing denominators yields the exact integer inequality
$$x_{\mathrm{den}}\,S^4\,V_s \;\ge\; x_{\mathrm{num}} \sum_{(\mathrm{kids},\,\mathrm{mult})\in\mathrm{rules}[s]} \mathrm{mult}\cdot S^{5-|\mathrm{kids}|}\prod_{k\in\mathrm{kids}} V_k.$$

In `run.py`, we set $x = 50/463$ ($1/x = 463/50 = 9.26$) and $S = 10^9$:
1. Verify all child frames are right-handed, all root lex inequalities hold, and all $8$ length-$4$ collision identities hold across all $24$ proper rotations of $\mathbb{Z}^3$.
2. Build the exact `192`-state, `1,210`-rule polynomial system.
3. Generate a candidate vector via untrusted floating-point fixed-point iteration, polish monotonically via exact integer ceiling updates $V_s \leftarrow \max(V_s, \lceil \mathrm{rhs}_s / (463\,S^4)\rceil)$, and perform an independent final exact arbitrary-precision integer audit across all `192` states: all $V_s > 0$ ($\max V_s = 502{,}366{,}358$) and every inequality holds with minimum slack $4.68\times 10^{36} > 0$.

Thus $\lambda_3 \le 463/50 = 9.26$.

## 4. Reproducibility and resource usage

- `run.py` (10,236 bytes) uses only the Python standard library (`fractions`, `json`, `sys`), contains zero floating-point arithmetic in the verification logic, and fails safe to `["6.3795", "9.3835"]` if any check fails.
- Runtime: ~0.30 s under `python3 -I run.py` with negligible memory.
- Output (last stdout line): `{"interval": ["6.3795", "9.26"]}`, matching `claim.json` (33 bytes).
