import OMAStatements.S_mo_254825
import Mathlib

namespace OMA.Mo254825
noncomputable section
open scoped TensorProduct
open Matrix
private abbrev Mat := Matrix (Fin 2) (Fin 2) ℂ
local instance : LieRing Mat := LieRing.ofAssociativeRing
private def P : LieSubalgebra ℝ Mat where
  __ := LinearMap.ker (Matrix.traceLinearMap (Fin 2) ℝ ℂ)
  lie_mem' {x y} _ _ := by
    change Matrix.trace (x * y - y * x) = 0
    rw [Matrix.trace_sub, Matrix.trace_mul_comm, sub_self]
private theorem p_mem (x : Mat) : x ∈ P ↔ Matrix.trace x = 0 := Iff.rfl
private def mat (a b c : ℂ) : P :=
  ⟨!![b, a; c, -b], by simp [p_mem, Matrix.trace, Fin.sum_univ_two]⟩
private abbrev e (a : ℂ) := mat a 0 0
private abbrev h (b : ℂ) := mat 0 b 0
private abbrev f (c : ℂ) := mat 0 0 c
private theorem mat_ext (x : P) : mat (x.val 0 1) (x.val 0 0) (x.val 1 0) = x := by
  have ht := (p_mem x.val).mp x.property
  simp [Matrix.trace, Fin.sum_univ_two] at ht
  apply Subtype.ext
  ext i j
  fin_cases i <;> fin_cases j <;> simp [mat] <;> linear_combination -ht
private theorem mat_add (a b c d g j : ℂ) :
    mat (a+d) (b+g) (c+j) = mat a b c + mat d g j := by
  apply Subtype.ext
  ext i j
  fin_cases i <;> fin_cases j <;> simp [mat, add_comm]
private theorem mat_smul (r : ℝ) (a b c : ℂ) :
    mat (r • a) (r • b) (r • c) = r • mat a b c := by
  apply Subtype.ext
  ext i j
  fin_cases i <;> fin_cases j <;> simp [mat, smul_neg]
private theorem mat_zero : mat 0 0 0 = 0 := by
  apply Subtype.ext
  ext i j
  fin_cases i <;> fin_cases j <;> simp [mat]
private theorem comm (a b c d g j : ℂ) :
    ⁅mat a b c, mat d g j⁆ =
      mat (2*(b*d-a*g)) (a*j-c*d) (2*(c*g-b*j)) := by
  apply Subtype.ext
  ext i k
  fin_cases i <;> fin_cases k <;>
    simp [mat, LieRing.of_associative_ring_bracket, Matrix.mul_apply, Fin.sum_univ_two] <;> ring
private theorem simple : LieAlgebra.IsSimple ℝ P := by
  constructor
  · intro J
    by_cases hb : J = ⊥
    · exact Or.inl hb
    right
    obtain ⟨x, hx, hn⟩ := SetLike.exists_of_lt (bot_lt_iff_ne_bot.mpr hb)
    simp only [LieSubmodule.mem_bot] at hn
    rw [← mat_ext x] at hx hn
    let a := x.val 0 1
    let b := x.val 0 0
    let c := x.val 1 0
    change mat a b c ∈ J at hx
    have ex : ∃ t : ℂ, t ≠ 0 ∧ e t ∈ J := by
      by_cases hc : c = 0
      · by_cases hd : b = 0
        · refine ⟨a, fun ha => hn ?_, ?_⟩
          · change mat a b c = 0
            rw [ha, hd, hc, mat_zero]
          · simpa [hc, hd] using hx
        · refine ⟨-(2*b), by aesop, ?_⟩
          simpa [comm, hc, mul_neg] using J.lie_mem (x := e 1) hx
      · have h1 : mat (-(2*b)) c 0 ∈ J := by
          simpa [comm, mul_neg] using J.lie_mem (x := e 1) hx
        refine ⟨-(2*c), by aesop, ?_⟩
        simpa [comm, mul_neg] using J.lie_mem (x := e 1) h1
    obtain ⟨t, ht, he⟩ := ex
    have he' (z : ℂ) : e z ∈ J := by
      have hz : 2 * (z / (2*t) * t) = z := by field_simp
      simpa [comm, hz] using J.lie_mem (x := h (z / (2*t))) he
    have hh (z : ℂ) : h z ∈ J := by
      simpa [comm] using J.lie_mem (x := f (-z)) (he' 1)
    have hf (z : ℂ) : f z ∈ J := by
      simpa [comm, show 2*(z/2) = z by ring] using J.lie_mem (x := f (z/2)) (hh 1)
    apply top_unique
    intro y _
    rw [← mat_ext y]
    simpa [← mat_add] using J.add_mem (J.add_mem (he' (y.val 0 1)) (hh (y.val 0 0))) (hf (y.val 1 0))
  · intro H
    have hb := H.trivial (h 1) (e 1)
    rw [comm] at hb
    have hc := congrArg (fun x : P => x.val 0 1) hb
    norm_num [comm, mat] at hc

private abbrev E := e 1
private abbrev F := f 1
private abbrev H := h 1
private abbrev Ei := e Complex.I
private abbrev Fi := f Complex.I
private abbrev Hi := h Complex.I
private def C : P ⊗[ℝ] P :=
  (2 : ℝ) • (E ⊗ₜ F) + 2 • (F ⊗ₜ E) + H ⊗ₜ H -
    (2 : ℝ) • (Ei ⊗ₜ Fi) - 2 • (Fi ⊗ₜ Ei) - Hi ⊗ₜ Hi
private def D : P ⊗[ℝ] P :=
  (2 : ℝ) • (Ei ⊗ₜ F) + 2 • (Fi ⊗ₜ E) + Hi ⊗ₜ H +
    (2 : ℝ) • (E ⊗ₜ Fi) + 2 • (F ⊗ₜ Ei) + H ⊗ₜ Hi

private theorem normalize (z : ℂ) :
    e (-z) = -e z ∧ h (-z) = -h z ∧ f (-z) = -f z ∧
    e (2*z) = (2 : ℝ) • e z ∧ h (2*z) = (2 : ℝ) • h z ∧
    f (2*z) = (2 : ℝ) • f z := by
  have neg (a b c : ℂ) : mat (-a) (-b) (-c) = -mat a b c := by
    apply Subtype.ext
    ext i j
    fin_cases i <;> fin_cases j <;> simp [mat]
  have dbl (a b c : ℂ) :
      mat (2*a) (2*b) (2*c) = (2 : ℝ) • mat a b c := by
    rw [← mat_smul]
    simp [Complex.real_smul]
  exact ⟨by simpa using neg z 0 0, by simpa using neg 0 z 0,
    by simpa using neg 0 0 z, by simpa using dbl z 0 0,
    by simpa using dbl 0 z 0, by simpa using dbl 0 0 z⟩
private theorem normalizeTwo :
    e 2 = (2 : ℝ) • E ∧ h 2 = (2 : ℝ) • H ∧ f 2 = (2 : ℝ) • F :=
  ⟨by simpa using (normalize 1).2.2.2.1, by simpa using (normalize 1).2.2.2.2.1,
    by simpa using (normalize 1).2.2.2.2.2⟩
set_option maxHeartbeats 1000000 in
private theorem inv (p : P) : ⁅p, C⁆ = 0 ∧ ⁅p, D⁆ = 0 := by
  have aux (a b c : ℂ) :
      mat a b c = a.re • E + a.im • Ei + b.re • H + b.im • Hi + c.re • F + c.im • Fi := by
    simp only [← mat_smul, ← mat_add, smul_zero, add_zero, zero_add,
      Complex.real_smul, mul_one, Complex.re_add_im]
  have six : ∀ p ∈ ({E, F, H, Ei, Fi, Hi} : Set P), ⁅p, C⁆ = 0 ∧ ⁅p, D⁆ = 0 := by
    intro p hp
    simp only [Set.mem_insert_iff, Set.mem_singleton_iff] at hp
    rcases hp with rfl | rfl | rfl | rfl | rfl | rfl <;> constructor <;>
      simp [C, D, lie_add, lie_sub, lie_smul, TensorProduct.LieModule.lie_tmul_right, comm,
        Complex.I_mul_I, mul_neg, neg_mul, mat_zero, normalize, normalizeTwo,
        ← TensorProduct.smul_tmul', TensorProduct.tmul_smul, TensorProduct.neg_tmul,
        TensorProduct.tmul_neg] <;> module
  have he := six E (by simp)
  have hf := six F (by simp)
  have hh := six H (by simp)
  have hei := six Ei (by simp)
  have hfi := six Fi (by simp)
  have hhi := six Hi (by simp)
  rw [← mat_ext p, aux]
  exact ⟨by simp [add_lie, smul_lie, he.1, hf.1, hh.1, hei.1, hfi.1, hhi.1],
    by simp [add_lie, smul_lie, he.2, hf.2, hh.2, hei.2, hfi.2, hhi.2]⟩

private def tr : Mat →ₗ[ℝ] ℂ := Matrix.traceLinearMap (Fin 2) ℝ ℂ
private def encode : ℂ →ₗ[ℝ] P ⊗[ℝ] P :=
  Complex.reLm.smulRight C + Complex.imLm.smulRight D
private def coord : P →ₗ[ℝ] ℂ where
  toFun x := x.val 0 0
  map_add' _ _ := rfl
  map_smul' _ _ := rfl
private def probe : P ⊗[ℝ] P →ₗ[ℝ] ℂ :=
  TensorProduct.lift (((LinearMap.mul ℝ ℂ).comp coord).compl₂ coord)
private theorem encode_inj (z : ℂ) (hz : encode z = 0) : z = 0 := by
  have hp (x y : P) : probe (x ⊗ₜ y) = coord x * coord y := by simp [probe]
  have hc (a b c : ℂ) : coord (mat a b c) = b := rfl
  have ht := congrArg probe hz
  norm_num [encode, hp, C, D, hc, Complex.I_mul_I, Complex.real_smul] at ht
  apply Complex.ext
  · have hr := congrArg Complex.re ht
    simp [Complex.mul_re, Complex.mul_im] at hr
    simpa using hr
  · have hi := congrArg Complex.im ht
    simp [Complex.mul_re, Complex.mul_im] at hi
    simpa using hi
private abbrev Q : LieSubmodule ℝ P Mat := ⊤
private def tq : Q →ₗ[ℝ] ℂ := tr.comp Q.toSubmodule.subtype
private def delta : Q →ₗ⁅ℝ, P⁆ (P ⊗[ℝ] P) where
  __ := encode.comp tq
  map_lie' := by
    intro p x
    have ht : tq ⁅p, x⁆ = 0 := by
      change Matrix.trace (p.val * x.val - x.val * p.val) = 0
      rw [Matrix.trace_sub, Matrix.trace_mul_comm, sub_self]
    change encode (tq ⁅p, x⁆) = ⁅p, encode (tq x)⁆
    rw [ht, map_zero]
    simp [encode, lie_add, lie_smul, (inv p).1, (inv p).2]
private theorem dimQ :
    2 ≤ Module.finrank ℝ (Q.toSubmodule ⧸ P.toSubmodule.comap Q.toSubmodule.subtype) := by
  have hk : LinearMap.ker tq = P.toSubmodule.comap Q.toSubmodule.subtype := rfl
  have hs : Function.Surjective tq := by
    intro z
    refine ⟨⟨!![z, 0; 0, 0], by trivial⟩, ?_⟩
    change Matrix.trace (!![z, 0; 0, 0] : Mat) = z
    simp [Matrix.trace, Fin.sum_univ_two]
  rw [← hk]
  change 2 ≤ Module.finrank ℝ (Q ⧸ LinearMap.ker tq)
  rw [LinearEquiv.finrank_eq (tq.quotKerEquivOfSurjective hs), Complex.finrank_real_complex]
private def incl : (P ⊗[ℝ] P) →ₗ[ℝ] (Mat ⊗[ℝ] Mat) :=
  TensorProduct.map P.toSubmodule.subtype P.toSubmodule.subtype
private def project : (Mat ⊗[ℝ] Mat) →ₗ[ℝ] (ℂ ⊗[ℝ] Mat) :=
  TensorProduct.map tr LinearMap.id
private theorem annihilate (w : Mat) (v : P ⊗[ℝ] P) :
    project (incl v * (1 ⊗ₜ w + w ⊗ₜ 1) - (1 ⊗ₜ w + w ⊗ₜ 1) * incl v) = 0 := by
  induction v using TensorProduct.induction_on with
  | zero => simp
  | add u v hu hv =>
    rw [map_add, add_mul (incl u) (incl v), mul_add _ (incl u) (incl v)]
    rw [show ∀ a b c d : Mat ⊗[ℝ] Mat, a+b-(c+d) = (a-c)+(b-d) by intros; abel]
    rw [map_add, hu, hv, add_zero]
  | tmul x y =>
    have ht : tr (x.val * w - w * x.val) = 0 := by
      change Matrix.trace (x.val * w - w * x.val) = 0
      rw [Matrix.trace_sub, Matrix.trace_mul_comm, sub_self]
    have htx : tr x.val = 0 := (p_mem x.val).mp x.property
    simp only [incl, TensorProduct.map_tmul, mul_add, add_mul,
      Algebra.TensorProduct.tmul_mul_tmul, mul_one, one_mul]
    rw [show ∀ a b c d : Mat ⊗[ℝ] Mat, a+b-(c+d) = (a-c)+(b-d) by intros; abel,
      ← TensorProduct.tmul_sub, ← TensorProduct.sub_tmul]
    change tr x.val ⊗ₜ[ℝ] (y.val * w - w * y.val) +
      tr (x.val * w - w * x.val) ⊗ₜ[ℝ] y.val = 0
    rw [ht, htx, TensorProduct.zero_tmul, TensorProduct.zero_tmul, add_zero]
end

end OMA.Mo254825
open OMA.Mo254825
open scoped TensorProduct
theorem OMA.disproof : ¬ (type_of% @OMA.S_mo_254825.main) := by
  intro H
  letI : LieAlgebra.IsSimple ℝ P := simple
  have hker (x : Q) : delta x = 0 ↔ x.val ∈ P := by
    change encode (tq x) = 0 ↔ tq x = 0
    exact ⟨encode_inj _, fun hx => by rw [hx, map_zero]⟩
  obtain ⟨z, w, _, _, _, u, hu, hn⟩ := H ℝ Mat P Q (by simp) dimQ delta hker
  have hproj : TensorProduct.map tq (LinearMap.id : Mat →ₗ[ℝ] Mat) u = 0 := by
    have hp := congrArg project hu
    rw [show ∀ a b c d : Mat ⊗[ℝ] Mat, a - b + (c - d) = (a - b) - (d - c)
      by intros; abel] at hp
    rw [map_sub project] at hp
    change _ = project (incl (delta z) * (1 ⊗ₜ w.val + w.val ⊗ₜ 1) -
      (1 ⊗ₜ w.val + w.val ⊗ₜ 1) * incl (delta z)) -
      project (incl (delta w) * (1 ⊗ₜ z.val + z.val ⊗ₜ 1) -
      (1 ⊗ₜ z.val + z.val ⊗ₜ 1) * incl (delta w)) at hp
    rw [annihilate, annihilate, sub_zero] at hp
    unfold project at hp
    rw [TensorProduct.map_map, LinearMap.id_comp] at hp
    exact hp
  apply hn
  change TensorProduct.map ((incl.comp encode).comp tq) (LinearMap.id : Mat →ₗ[ℝ] Mat) u = 0
  have hm := TensorProduct.map_map (incl.comp encode) (LinearMap.id : Mat →ₗ[ℝ] Mat)
    tq (LinearMap.id : Mat →ₗ[ℝ] Mat) u
  rw [LinearMap.id_comp, hproj, map_zero] at hm
  exact hm.symm
