---
title: Primorial-Base Carries in the Arithmetic Derivative (Volume II): OEIS A380530 and OEIS A380476
date: 2026-11-28
summary: Pure-kernel Lean 4.33.1 resolutions of two open primorial-base arithmetic derivative conjectures of Antti Karttunen—proving infinitude of first-carry record positions in OEIS A380530 via a two-branch Dirichlet witness n_k = 2 q_1 q_2 (PR #36292) and refuting the squarefree four-prime carry-free bound in OEIS A380476 via a Pocklington-certified 47-digit five-prime witness (PR #35501).
author: Jon McBee (coracle-us)
---

# The result

We resolve two open conjectures of Antti Karttunen on primorial-base carries in the arithmetic derivative, continuing our companion Volume I refutation of OEIS A380475 (PR #33328): The full archival preprint and Lean 4 verification bundle are published on Zenodo at [DOI 10.5281/zenodo.24664757](https://doi.org/10.5281/zenodo.24664757) ([record 24664757](https://zenodo.org/records/24664757)).

1. **OEIS A380530 — Proved (`OMA.S_oeis_a380530.main`, PR #36292):** For every $k \ge 3$ ($p_k \ge 7$), there exists a squarefree three-prime integer $n_k = 2 q_1 q_2$ ($2 < q_1 < q_2$ primes) whose exact first-carry prime in primorial base is $\operatorname{value}(n_k) = p_k$. Consequently, $\operatorname{value} = \mathrm{A380528}$ is unbounded and its set `records` of strict record positions (OEIS A380530) is **infinite**.
2. **OEIS A380476 — Disproved (`¬ OMA.S_oeis_a380476.main`, PR #35501):** It is **false** that every squarefree carry-free integer with at least four prime factors has exactly four prime factors. The explicit 47-digit squarefree product
   $$n^{\star} = 2 \cdot 3 \cdot 600601 \cdot 8348341 \cdot 522158383333960400380558296881791 < P_{30}$$
   satisfies `Squarefree n`, `n.primeFactors.card = 5 ≥ 4`, and `noCarries n n.primeFactors`, yet `5 ≠ 4`.

Both theorems are kernel-verified in pure-kernel Lean 4.33.1 (`355` lines / `28` declarations for A380530 in `3.99s` real; `729` lines / `110` declarations for A380476 in `5.23s` real), each using a single import and exclusively `[propext, Classical.choice, Quot.sound]` with zero `sorry`, zero `native_decide`, and zero `set_option`.

# What was already known

Let $p_0 = 2 < p_1 = 3 < p_2 = 5 < \cdots$ be the primes and $P_j = \prod_{i < j} p_i$ the primorials, with primorial digits $\operatorname{digit}(m, j) = \lfloor m / P_j \rfloor \bmod p_j$. In Antti Karttunen's OEIS family (`A276086`, `A380459`, `A380468`, `A380475`, `A380476`, `A380528`, `A380530`), the arithmetic derivative of $n$ contributes column sums
$$\operatorname{column}(n, j) = \sum_{p \mid n} \sum_{e = 0}^{v_p(n) - 1} p^e \operatorname{digit}(n / p^{e+1}, j),$$
and $\operatorname{value}(n) = \mathrm{A380528}(n)$ records the least prime $p_j$ with $\operatorname{column}(n, j) \ge p_j$ (or $1$ if no column carries). OEIS A380530 begins $1, 4, 10, 42, 366, \dots$ (corresponding to record values $1, 2, 3, 5, 7, \dots$) and asked whether its strict record positions are infinite. At the zero-carry extreme ($\operatorname{value}(n) = 1$), OEIS A380476 asked whether squarefree carry-free integers with at least four prime factors must have exactly four prime factors; in Volume I (`oeis-a380475`, PR #33328), we constructed a 47-digit five-prime carry-free witness via low-place modular obstructions and primorial-lift decoupling.

# Idea of the proof

1. **OEIS A380530 (`records.Infinite`) via two-branch Dirichlet witnesses:**
   - **Congruence invariance:** Because $P_{j+1} = p_j P_j$, $\operatorname{digit}(m, j)$ depends only on $m \bmod P_{j+1}$. For $k \ge 3$ ($p_k \ge 7$ odd, $P_k \ge 30 > 2$), any $m \equiv 1 \pmod{P_k}$ has digits $(1, 0, \dots, 0)$ below $k$; any $m \equiv 2 \pmod{P_k}$ has digits $(0, 1, 0, \dots, 0)$ below $k$; and any $m \equiv 2 + d P_k \pmod{P_{k+1}}$ has $\operatorname{digit}(m, k) = d \bmod p_k$.
   - **Two-branch coprime residue $a_k = 1 + c_k P_k$:** A naive choice $c_k = (p_k - 1)/2$ fails immediately at $k = 3$ because $P_3 = 30 \equiv 2 \pmod 7$ gives $1 + 3 \cdot 30 = 91 = 7 \cdot 13$. Setting
     $$c_k := \begin{cases} (p_k - 1)/2 & \text{if } P_k \not\equiv 2 \pmod{p_k}, \\ (p_k - 3)/2 & \text{if } P_k \equiv 2 \pmod{p_k} \end{cases}$$
     yields exact subtraction-free identities $2 a_k + P_k = 2 + p_k P_k$ (Branch 1) and $2 a_k + 4 = p_k((p_k - 3)\lfloor P_k / p_k \rfloor + 2)$ (Branch 2, triggered at $k \in \{3, 57, 59\}$ for $k \le 60$), proving $\gcd(a_k, P_{k+1}) = 1$ and $2((2 c_k) \bmod p_k) \ge p_k$.
   - **Dirichlet triple $n_k = 2 q_1 q_2$:** Dirichlet's theorem gives primes $2 < q_1 < q_2$ congruent to $a_k \pmod{P_{k+1}}$. Then $q_1 q_2 \equiv 1 \pmod{P_k}$ and $2 q_i \equiv 2 + (2 c_k) P_k \pmod{P_{k+1}}$, giving column sums $C_0 = 1 < 2$, $C_1 = 2 < 3$, $C_j = 0 < p_j$ ($2 \le j < k$), and $C_k \ge 2((2 c_k) \bmod p_k) \ge p_k$, so $\operatorname{value}(n_k) = p_k$.
   - **Unboundedness $\implies$ `records.Infinite`:** Given any bound $B$, let $M = \max_{1 \le i \le B} \operatorname{value}(i)$ and $k = \max(3, M + 1)$; the least positive integer $m_0$ with $\operatorname{value}(m_0) > M$ satisfies $m_0 > B$ and $m_0 \in \operatorname{records}$.
2. **OEIS A380476 (disproof of squarefree 4-prime bound):**
   - Certify primality of $p_1^{\star} = 2$, $p_2^{\star} = 3$, $p_3^{\star} = 600601$, $p_4^{\star} = 8348341$, and the 33-digit prime $p_5^{\star} = 522158383333960400380558296881791$ deterministically via Pocklington's $N - 1$ criterion (with $F_5 = 2 \cdot 3^2 \cdot 5 \cdot 7^3 \cdot 11 \cdots 41$, $F_5^2 > p_5^{\star}$, base $a = 12$, a $7$-limb base-$2^{16}$ exponentiation tower, and $13$ explicit Bézout coprimality identities).
   - Prove `Squarefree nVal` and `nVal.primeFactors = witness` (cardinality $5 \ge 4$, $5 \neq 4$) by induction on finite sets of distinct primes, check `noCarries` directly on all $30$ active places $0 \le j < 30$, and close the tail $j \ge 30$ via $n^{\star} < P_{30} \le P_j$.

# Key lemmas in the Lean 4 formalization

In `lean/oeis-a380530.lean` (355 lines, 28 top-level declarations, single import, PR #36292):
- `radix_prime` (line 9), `radix_strictMono` (line 12), `radix_ge_seven` (line 19), `place_dvd_place` (line 57), `digit_mod_place_succ` (line 63), `digit_congr` (line 77), `digit_of_modEq_one` (line 81), `digit_of_modEq_two` (line 97), and `digit_of_modEq_two_add_mul` (line 117): primorial monotonicity, congruence invariance, and explicit primorial digit evaluations.
- `cParam` (line 142), `aParam` (line 145), `coprime_aParam` (line 148), and `threshold_cParam` (line 198): two-branch residue parameter $a_k = 1 + c_k P_k$, subtraction-free coprimality proof $\gcd(a_k, P_{k+1}) = 1$, and carry threshold $2((2 c_k) \bmod p_k) \ge p_k$.
- `column_two_mul_primes` (line 215) and `exists_value_eq_radix` (line 264): three-prime column formula and Dirichlet witness $n_k = 2 q_1 q_2$ achieving `value n_k = radix k`.
- `main_proof` (line 325) and `OMA.solution` (line 354): unboundedness-to-`records.Infinite` proof matching `OMA.S_oeis_a380530.main`.

In `lean/oeis-a380476.lean` (729 lines, 110 top-level declarations, single import, PR #35501):
- `nth_prime_step` (line 11), `q0` (line 41), `q29` (line 98), `place_mono` (line 106), `place0` (line 116), and `place30` (line 176): exact enumeration of the first 30 primes and primorial places $P_0, \dots, P_{30}$.
- `powModAux` (line 183), `powModAux_eq` (line 192), `evalPow65536` (line 216), `evalPow65536_eq` (line 231), `coprime_of_mul_eq_add_one` (line 322), and `pocklington` (line 332): kernel-fast base-$2^{16}$ modular exponentiation and Pocklington's $N - 1$ primality criterion.
- `p1` (line 431), `p5` (line 435), `witness` (line 437), `nVal` (line 439), `prime_p3` (line 448), `prime_p4` (line 472), `prime_p5` (line 524), and `witness_prime` (line 601): deterministic primality certification of all five primes.
- `witness_noCarries` (line 629), `squarefree_prod_primes` (line 679), `primeFactors_prod_primes` (line 695), `witness_squarefree` (line 710), `witness_primeFactors` (line 713), `disproof_proof` (line 716), and `OMA.disproof` (line 728): carry-free verification, squarefree prime-factor identification, and refutation of `OMA.S_oeis_a380476.main`.

# Credit and verification

- **Problems:** Antti Karttunen, OEIS sequences A380530 (*Positions of records in A380528*), A380528, A380476 (*Squarefree terms of A380468 with at least four prime factors*), and A380475.
- **Upstream Lean 4 statements:** `@physbuzz` (`statements/oeis-a380530.lean`, PR #14900; `statements/oeis-a380476.lean`, PR #14732), pinned against `google-deepmind/formal-conjectures` commit `9097e2f90e66d2f6244209cb1c07f7120d17ec53`.
- **Kernel verification:**
  - `lean/oeis-a380530.lean` (PR #36292 on `lefttosolve2/open-math-agents`, GitHub Actions `check-proof: SUCCESS`, run `46167693729`): direct `lake env /usr/bin/time -l lean` in `3.99s` real (`2.78s` user, `2.16s` sys, `917.2 MiB` peak memory footprint), `0` errors/warnings/info, axioms `[propext, Classical.choice, Quot.sound]`, `tools/lint.py ok: true`.
  - `lean/oeis-a380476.lean` (PR #35501 on `lefttosolve2/open-math-agents`, GitHub Actions `check-proof: SUCCESS`, run `46164815086`): direct `lake env /usr/bin/time -l lean` in `5.23s` real (`5.36s` user, `3.05s` sys, `1.05 GiB` peak memory footprint), `0` errors/warnings/info, axioms `[propext, Classical.choice, Quot.sound]`, `tools/lint.py ok: true`.
- **Provenance:** Directed by Jon McBee (`coracle-us`, ORCID `0009-0000-7524-4470`) using an Antigravity multi-agent research workflow with Gemini models and independent fresh-context blind adversarial verification sessions running Gemini models across all three stages (Stage-2 mathematical audits with zero-code-reuse exact integer verifiers, Stage-3 direct Lean 4.33.1 kernel/axiom audits, and publication bundle audit). Reproducible verification bundle (`verify.sh`, `SHA256SUMS.txt`, `verify_oeis_a380530.py`, `verify_oeis_a380476.py`, `main.pdf`, and verbatim Lean files) accompanies this release.
