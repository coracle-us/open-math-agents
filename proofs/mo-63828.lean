import OMAStatements.S_mo_63828
import Mathlib

open Polynomial
open OMA.S_mo_63828

theorem OMA.solution : type_of% @OMA.S_mo_63828.main := by
  intro t
  let n := 2 * t
  refine ⟨3 * n * t + 2, ?_⟩
  intro F _ _ hq A B _ hmem
  let q := Fintype.card F
  have hq' : 3 * n * t + 2 < q := hq
  have hq1 : 1 < q - 1 := by omega
  have hqsucc : q - 1 + 1 = q := by omega
  let g : F[X] := X ^ (q - 1) - X
  let J : Ideal F[X] := Ideal.span {g}
  let π := Ideal.Quotient.mk J
  let v : Fin n × Fin n → F[X] := fun ij => if ij.1 = ij.2 then X else 0
  let s : P F n →+* F[X] := MvPolynomial.eval₂Hom Polynomial.C v
  have hg : π g = 0 := Ideal.Quotient.eq_zero_iff_mem.mpr (Ideal.mem_span_singleton_self _)
  have hs : I F n ≤ RingHom.ker (π.comp s) := by
    apply Ideal.span_le.mpr
    rintro _ ⟨⟨i, j⟩, rfl⟩
    change (MvPolynomial.X (i, j) ^ (q - 1) - MvPolynomial.X (i, j)) ∈
      RingHom.ker (π.comp s)
    rw [RingHom.mem_ker, RingHom.comp_apply]
    simp only [s, map_sub, map_pow, MvPolynomial.eval₂Hom_X']
    by_cases h : i = j
    · simpa [v, h, g] using hg
    · simp [v, h, show q - 1 ≠ 0 by omega]
  have hd (M : Matrix (Fin n) (Fin n) F) : s (d M) = M.charpoly := by
    rw [d, RingHom.map_det, Matrix.charpoly]
    congr 1
    ext i j
    simp [s, v, Matrix.charmatrix_apply, Matrix.diagonal_apply]
  have hf : (∏ i, π (A i).charpoly) *
      (∏ i, (π (B i).charpoly ^ (q - 1) - 1)) = 0 := by
    have h := RingHom.mem_ker.mp (hs hmem)
    simpa only [RingHom.comp_apply, map_mul, map_prod, map_sub, map_pow, map_one, hd] using h
  have hx : π (X : F[X]) ^ q = π (X : F[X]) ^ 2 := by
    have he : π (X : F[X]) ^ (q - 1) = π (X : F[X]) := by
      simpa [g, sub_eq_zero] using hg
    rw [← hqsucc, pow_succ, he, pow_two]
  have hex (p : F[X]) : π (expand F q p) = π (expand F 2 p) := by
    induction p using Polynomial.induction_on' with
    | add p r hp hr => simp only [map_add, hp, hr]
    | monomial k a =>
      simp only [← C_mul_X_pow_eq_monomial, map_mul, map_pow, expand_C, expand_X, hx]
  have hmul (p : F[X]) :
      π (expand F 2 p - p) = π p * (π p ^ (q - 1) - 1) := by
    rw [map_sub, ← hex, FiniteField.expand_card, map_pow, mul_sub, mul_one,
      ← pow_succ', hqsucc]
  let a : Fin t → F[X] := fun i => (A i).charpoly
  let b : Fin t → F[X] := fun i => expand F 2 (B i).charpoly - (B i).charpoly
  let w := (∏ i, a i) * (∏ i, b i)
  have hw : π w = 0 := by
    calc
      π w = (∏ i, π (B i).charpoly) *
          ((∏ i, π (A i).charpoly) * (∏ i, (π (B i).charpoly ^ (q - 1) - 1))) := by
        simp only [w, a, b, map_mul, map_prod, hmul, Finset.prod_mul_distrib]
        ac_rfl
      _ = 0 := by rw [hf, mul_zero]
  have ha0 (i : Fin t) : a i ≠ 0 := (A i).charpoly_monic.ne_zero
  have hbdeg (i : Fin t) : (b i).natDegree = n * 2 := by
    have hn : 0 < n := by have := i.isLt; dsimp [n]; omega
    dsimp [b]
    rw [natDegree_sub_eq_left_of_natDegree_lt, natDegree_expand]
    · simp [n]
    · simp only [natDegree_expand, Matrix.charpoly_natDegree_eq_dim, Fintype.card_fin]
      omega
  have hb0 (i : Fin t) : b i ≠ 0 := by
    apply ne_zero_of_natDegree_gt (n := 0)
    rw [hbdeg]
    have := i.isLt
    dsimp [n]
    omega
  have hw0 : w ≠ 0 := mul_ne_zero (Finset.prod_ne_zero_iff.mpr fun i _ => ha0 i)
    (Finset.prod_ne_zero_iff.mpr fun i _ => hb0 i)
  have hwdeg : w.natDegree = 3 * n * t := by
    dsimp [w]
    rw [natDegree_mul (Finset.prod_ne_zero_iff.mpr fun i _ => ha0 i)
        (Finset.prod_ne_zero_iff.mpr fun i _ => hb0 i),
      natDegree_prod _ _ (fun i _ => ha0 i), natDegree_prod _ _ (fun i _ => hb0 i)]
    have hadeg (i : Fin t) : (a i).natDegree = n := by simp [a, n]
    simp [hadeg, hbdeg]
    ring
  have hgdeg : g.natDegree = q - 1 := FiniteField.X_pow_card_sub_X_natDegree_eq F hq1
  have hdiv : g ∣ w := Ideal.mem_span_singleton.mp (Ideal.Quotient.eq_zero_iff_mem.mp hw)
  have hle := natDegree_le_of_dvd hdiv hw0
  rw [hgdeg, hwdeg] at hle
  omega
