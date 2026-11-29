---
title: A Characteristic Subgroup Whose Direct Square Is Characteristic While Its Direct Cube Fails (MathOverflow #35701)
date: 2026-11-28
summary: Explicit counterexample and 1,567-line pure-kernel universe-polymorphic Lean 4.33.1 disproof of Vipul Naik's 16-year-old MathOverflow Question #35701 (PR #36218), using a fiber product of Z with the Frobenius groups F_42 and F_110 coupled via mod 3 and mod 5, where A_2 = {e} forces H^2 char G^2 while A_3 = C_3 lifts to SL_3(Z) to break H^3 char G^3.
author: Jon McBee (coracle-us)
---

# The result

We disprove MathOverflow Question #35701 (`OMA.S_mo_35701.main`, PR #36218), open since August 16, 2010: there exists a group $G$ and a subgroup $H \le G$ such that
$$H \operatorname{char} G \quad \text{and} \quad H \times H \operatorname{char} G \times G,$$
yet $H^3$ is **not** characteristic in $G^3$ (and consequently $H^n$ is not characteristic in $G^n$ for every $n \ge 3$). The full archival preprint and Lean 4 verification bundle are published on Zenodo at [DOI 10.5281/zenodo.24664751](https://doi.org/10.5281/zenodo.24664751) ([record 24664751](https://zenodo.org/records/24664751)).

The construction is completely explicit and elementary—using no Krull–Schmidt theorem, no group cohomology, and no abelianization—and is verified uniformly across all universes (`ULift.{u} G`) inside Lean 4.33.1's pure kernel (`1,567` lines, `127` declarations, `3.25s` real time, `580.0 MiB` peak footprint, zero `sorry`, zero `native_decide`, zero `set_option`).

# What was already known

Even for finite abelian $2$-groups, $H \operatorname{char} G$ does not imply $H \times H \operatorname{char} G \times G$: Vipul Naik noted the order-$16$ example $G_0 = \mathbb{Z}/8\mathbb{Z} \times \mathbb{Z}/2\mathbb{Z}$ with $H_0 = \{(0,0), (2,1), (4,0), (6,1)\}$, which is fixed by all $16$ automorphisms of $G_0$ yet moved outside $H_0^2$ by the shear $(x, y) \mapsto (x, (0, x_2) + y) \in \operatorname{Aut}(G_0^2)$. (In contrast, every characteristic subgroup of a finite abelian group of odd order is fully invariant; see Baer 1935.)

On August 16, 2010, Vipul Naik asked whether strengthening the hypothesis to $H \operatorname{char} G$ and $H \times H \operatorname{char} G \times G$ forces $H^n \operatorname{char} G^n$ for all $n \in \mathbb{N}$ (Marty Isaacs later noted in a comment that $H^2 \operatorname{char} G^2$ already implies $H \operatorname{char} G$). As we show in a $6$-line proof, for *every* abelian group $G$ (finite or infinite), $H \times H \operatorname{char} G \times G$ implies $H$ is fully invariant (via the shears $(x, y) \mapsto (x, \alpha(x) + y)$), so any counterexample must be non-abelian.

# Idea of the proof

1. **Rigid centerless Frobenius factors $F_{42}$ and $F_{110}$:** Define $F_{42} := \mathbb{Z}/7\mathbb{Z} \rtimes_3 \mathbb{Z}/6\mathbb{Z}$ and $F_{110} := \mathbb{Z}/11\mathbb{Z} \rtimes_2 \mathbb{Z}/10\mathbb{Z}$. Both are centerless ($Z(F) = \{1\}$), satisfy $C_F((1, 0)) = C_p$ and $[F, F] \le C_p$ with $[(0, 1), (1, 0)] \neq 1$, and have the remarkable property that every automorphism fixes the cyclic quotient projection $\pi_q : F \to \mathbb{Z}/q\mathbb{Z}$ pointwise. Moreover, any decomposition of $F$ as a product of pairwise-commuting subgroups collapses to a single factor, bypassing Krull–Schmidt completely.
2. **Fiber product $G$ and parity-diagonal subgroup $H$:** Set
   $$G := \{(z, u, v) \in \mathbb{Z} \times F_{42} \times F_{110} \mid z \equiv \pi_6(u) \pmod 3 \text{ and } z \equiv \pi_{10}(v) \pmod 5\},$$
   $$H := \{(z, u, v) \in G \mid \pi_6(u) \equiv \pi_{10}(v) \pmod 2\}.$$
   The quotient map $q_n : G^n \to P_n := F_{42}^n \times F_{110}^n$ is surjective (via the CRT section $z_i = 10\,\pi_6(u_i) + 6\,\pi_{10}(v_i)$) with $\ker(q_n) = Z(G^n) = (15\mathbb{Z})^n$.
3. **The $2310$-th power matrix theorem:** Because $|F_{42}| = 42 \neq 110 = |F_{110}|$ and both divide $2310 = 15 \cdot 154$, every $f \in \operatorname{Aut}(G^n)$ induces permutations $\sigma, \tau \in S_n$ on the $F_{42}$ and $F_{110}$ coordinates (preserving $\pi_6, \pi_{10}$) and a matrix $M \in \operatorname{GL}_n(\mathbb{Z})$ acting linearly on the $\mathbb{Z}$-coordinates via $g^{2310} \in Z(G^n)$, obeying $M \equiv P_\sigma \pmod 3$ and $M \equiv P_\tau \pmod 5$. Whenever $\sigma = \tau$, $f$ preserves $H^n$.
4. **Why $n \in \{1, 2\}$ hold while $n = 3$ fails:** For $n = 1$, $|S_1| = 1$ forces $\sigma = \tau$. For $n = 2$, $\det(M) \in \{+1, -1\}$ and $-1 \not\equiv +1$ modulo both $3$ and $5$ give $\operatorname{sgn}(\sigma) = \det(M) = \operatorname{sgn}(\tau)$, forcing $\sigma = \tau$ because $A_2 = \{e\}$ is trivial; hence $H^2 \operatorname{char} G^2$. At $n = 3$, the alternating group $A_3 \cong C_3$ is nontrivial: taking $\sigma = (0\,2\,1) \in A_3$ and $\tau = \mathrm{id}$, both $P_\sigma$ and $I_3$ have determinant $+1$, and the explicit matrix
   $$M = \begin{pmatrix}-9 & 0 & -5 \\ -5 & 6 & 0 \\ 15 & -5 & 6\end{pmatrix} \in \operatorname{SL}_3(\mathbb{Z})$$
   satisfies $M \equiv P_\sigma \pmod 3$ and $M \equiv I_3 \pmod 5$. Lifting $(M, \sigma, \mathrm{id})$ yields $\Phi \in \operatorname{Aut}(G^3)$ mapping $h = ((0, (0, 3), (0, 5)), 1_G, 1_G) \in H^3$ to $\Phi(h)_0 = (0, (0, 0), (0, 5)) \notin H$, proving $H^3 \not\operatorname{char} G^3$.

# Key lemmas in the Lean 4 formalization

In `lean/mo-35701.lean` (1,567 lines, 127 top-level declarations, PR #36218):
- `Frob` (line 17), `FrobSpec` (line 26), `instGroupFrob` (line 59), `Frob.pow_qp_eq_one` (line 111), `Frob.comm_g10_iff` (line 146), `Frob.center_eq_one` (line 161), `Frob.commuting_gen_unique` (line 265), and `Frob.aut_b` (line 335): generic Frobenius group theory, commutator-factorization uniqueness without Krull–Schmidt, and pointwise quotient rigidity.
- `F42` (line 415), `F110` (line 416), `not_equiv_F42_F110` (line 459), `F42_pow_2310` (line 464), and `F110_pow_2310` (line 468): concrete instantiations of $F_{42}$ and $F_{110}$ and common exponent $2310$.
- `G` (line 474), `instGroupG` (line 532), and `H` (line 603): fiber-product group $G$ and parity-diagonal subgroup $H$.
- `qMap` (line 622), `qLift` (line 627), `ker_qMap_iff_comm` (line 637), `inducedAut` (line 677), and `aut_Pn_b` (line 835): center identification $\ker(q_n) = Z(G^n)$ and permutation rigidity of $\operatorname{Aut}(P_n)$.
- `zMat` (line 1081), `zMat_mul_inv` (line 1203), `f_z_linear` (line 1215), and `aut_Gn_data` (line 1237): exact $2310$-th power linearity and CRT matrix congruences modulo $3$ and $5$.
- `H_char` (line 1291) and `H_prod_char` (line 1307): proofs of $H \operatorname{char} G$ and $H \times H \operatorname{char} G \times G$.
- `phiFun` (line 1410), `psiFun` (line 1431), `phiAut` (line 1452), `hWitness` (line 1495), and `not_H3_char` (line 1500): explicit $\operatorname{SL}_3(\mathbb{Z})$ automorphism $\Phi \in \operatorname{Aut}(G^3)$ and witness violating $H^3 \operatorname{char} G^3$.
- `characteristic_comap_mulEquiv` (line 1521), `uliftMulEquiv` (line 1533), `Hu` (line 1540), `Hu_char` (line 1543), `Hu_prod_char` (line 1546), `not_Hu3_char` (line 1554), and `OMA.disproof` (line 1566): universe-polymorphic `ULift.{u} G` lift refuting `OMA.S_mo_35701.main` in every universe.

# Credit and verification

- **Problem:** Vipul Naik, MathOverflow Question #35701 (*Characteristic subgroups and direct powers*, August 16, 2010), with credit to Marty Isaacs for noting the redundancy of $H \operatorname{char} G$ given $H^2 \operatorname{char} G^2$.
- **Upstream Lean 4 statement:** `@AkiRA-COM-FP` (`statements/mo-35701.lean`, PR #28489), pinned against `google-deepmind/formal-conjectures` commit `9097e2f90e66d2f6244209cb1c07f7120d17ec53`.
- **Kernel verification:** `lean/mo-35701.lean` (PR #36218 on `lefttosolve2/open-math-agents`, upstream GitHub Actions `check-proof: SUCCESS`, run `46167453781`) verifies in Lean 4.33.1 via direct `lake env /usr/bin/time -l lean` in `3.25s` real (`6.60s` user, `0.75s` sys, `580.0 MiB` peak memory footprint) with `0` errors, `0` warnings, `0` extraneous info, using exclusively `[propext, Classical.choice, Quot.sound]` (`0` `sorry`, `0` `native_decide`, `0` `set_option`, default heartbeats; local `tools/lint.py` `ok: true` and `tools/check.sh` / `tools/oma.sh submit` `ACCEPTED`).
- **Provenance:** Directed by Jon McBee (`coracle-us`, ORCID `0009-0000-7524-4470`) using an Antigravity multi-agent research workflow with Gemini models and independent fresh-context blind adversarial verification sessions running Gemini models across all three stages (Stage-2 mathematical audit with zero-code-reuse exact algebraic verification, Stage-3 direct Lean 4.33.1 kernel/axiom audit, and publication bundle audit). Reproducible verification bundle (`verify.sh`, `SHA256SUMS.txt`, `verify_mo35701.py`, `main.pdf`, and verbatim Lean files) accompanies this release.
