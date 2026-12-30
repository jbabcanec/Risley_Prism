import SeriesSpace
import Mathlib.Analysis.Analytic.Constructions
import Mathlib.Analysis.Normed.Operator.CompleteCodomain

/-! An analytic family near a power of the backward shift gives a monic
polynomial. Apply a left inverse on the shifted tail and read component zero. -/
noncomputable section
namespace Wedge.Prepare
open Filter Topology Set
set_option maxHeartbeats 420000
set_option maxRecDepth 4000
variable {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]

omit [NormedSpace ℝ E] in
theorem stable_readout {p : E} {J : E → Alg} (hd : ContinuousAt J p) (dp : J p = 1) :
    ∀ᶠ z in 𝓝 (p, (0:ℝ)), zeroRead (J z.1 (v z.2)) ≠ 0 := by
  have fst : Tendsto Prod.fst (𝓝 (p,(0:ℝ))) (𝓝 p) := continuousAt_fst
  have snd : Tendsto Prod.snd (𝓝 (p,(0:ℝ))) (𝓝 0) := continuousAt_snd
  have ht : Tendsto (fun z : E × ℝ => J z.1) (𝓝 (p,(0:ℝ))) (𝓝 1) :=
    dp ▸ (hd.tendsto.comp fst : Tendsto (fun z : E × ℝ => J z.1) (𝓝 (p,(0:ℝ))) (𝓝 (J p)))
  have hv : Tendsto (fun z : E × ℝ => v z.2) (𝓝 (p,(0:ℝ))) (𝓝 (v 0)) :=
    v_cont.tendsto.comp snd
  have lt : Tendsto (fun z : E × ℝ => ‖zeroRead‖ * (‖J z.1 - 1‖ * ‖v z.2‖))
      (𝓝 (p, (0:ℝ))) (𝓝 (‖zeroRead‖ * (‖(1:Alg) - 1‖ * ‖v 0‖))) :=
    tendsto_const_nhds.mul ((ht.sub tendsto_const_nhds).norm.mul hv.norm)
  have small : ∀ᶠ z in 𝓝 (p, (0:ℝ)), ‖z.2‖ < 1 :=
    snd.norm.eventually (gt_mem_nhds (by simp))
  filter_upwards [lt.eventually (gt_mem_nhds (by simp : ‖zeroRead‖ * (‖(1:Alg) - 1‖ * ‖v 0‖) < 1)),small] with z b sz
  intro e
  have bound := zeroRead.le_opNorm ((J z.1 - 1) (v z.2))
  have bound' := (J z.1 - 1).le_opNorm (v z.2)
  have loss := lt_of_le_of_lt (bound.trans
    (mul_le_mul_of_nonneg_left bound' (norm_nonneg zeroRead))) b
  rw [sub_apply,one_apply_eq_self,map_sub,e,read_v sz.le] at loss
  simp at loss

theorem polynomial_of_shift {p : E} (m : ℕ) (B : E → Alg)
    (ha : AnalyticAt ℝ B p) (hp : B p = D ^ m) (g : E × ℝ → ℝ)
    (he : ∀ᶠ z in 𝓝 (p, (0:ℝ)), B z.1 (v z.2) = g z • v z.2) :
    ∃ c : Fin m → E → ℝ, (∀ i, AnalyticAt ℝ (c i) p) ∧
      ∀ᶠ z in 𝓝 (p, (0:ℝ)), g z = 0 ↔ z.2 ^ m + ∑ i : Fin m, c i z.1 * z.2 ^ i.val = 0 := by
  let C (x : E) := B x * R ^ m
  have hc : AnalyticAt ℝ C p := by
    change AnalyticAt ℝ (B * fun _ => R ^ m) p
    exact AnalyticAt.mul (𝕜:=ℝ) (A:=Alg) (f:=B) (g:=fun _ => R ^ m) ha analyticAt_const
  have cp : C p = 1 := by simp only [C,hp,DR]
  let J (x : E) := Ring.inverse (C x)
  have hd : AnalyticAt ℝ J p := by
    have hin : AnalyticAt ℝ Ring.inverse (C p) := by
      rw [cp]
      exact analyticAt_inverse (1 : Algˣ)
    exact hin.comp hc
  have dp : J p = 1 := by simp [J,cp]
  let L (x : E) := J x * B x
  have hl : AnalyticAt ℝ L p := AnalyticAt.mul (𝕜:=ℝ) (A:=Alg) (f:=J) (g:=B) hd ha
  let c (i : Fin m) (x : E) := zeroRead (L x ((R ^ i.val) (v 0)))
  refine ⟨c,fun i => ?_,?_⟩
  · let φ : Alg →L[ℝ] X := ContinuousLinearMap.apply ℝ X ((R ^ i.val) (v 0))
    exact (zeroRead.analyticAt _).comp ((φ.analyticAt _).comp hl)
  have hu : ∀ᶠ z in 𝓝 (p, (0:ℝ)), IsUnit (C z.1) :=
    by
      have h0 : ∀ᶠ a in 𝓝 (C p), IsUnit a :=
        Units.isOpen.mem_nhds (show IsUnit (C p) by rw [cp]; exact isUnit_one)
      have h1 := hc.continuousAt.eventually h0
      exact (show Tendsto Prod.fst (𝓝 (p,(0:ℝ))) (𝓝 p) from continuousAt_fst).eventually h1
  have small : ∀ᶠ z in 𝓝 (p, (0:ℝ)), ‖z.2‖ < 1 :=
    (continuousAt_snd.norm).eventually (gt_mem_nhds (by simp))
  have hn := stable_readout hd.continuousAt dp
  filter_upwards [he,hu,hn,small] with z ez uz nz sz
  have lt : L z.1 * R ^ m = 1 := by
    rw [show L z.1 = J z.1 * B z.1 from rfl,mul_assoc]
    exact Ring.inverse_mul_cancel (C z.1) uz
  have ev : zeroRead (L z.1 (v z.2)) = g z * zeroRead (J z.1 (v z.2)) := by
    change zeroRead (J z.1 (B z.1 (v z.2))) = _
    rw [ez,map_smul,map_smul,smul_eq_mul]
  have tail : L z.1 ((R ^ m) (v z.2)) = v z.2 := by
    change (L z.1 * R ^ m) (v z.2) = v z.2
    rw [lt,one_apply_eq_self]
  have eq : zeroRead (L z.1 (v z.2)) = z.2 ^ m + ∑ i : Fin m, c i z.1 * z.2 ^ i.val := by
    conv => lhs; rw [split_v sz.le m]
    rw [map_add,map_add,map_smul,tail,map_smul,read_v sz.le,smul_eq_mul,mul_one,
      add_comm,map_sum,map_sum]
    refine congrArg (fun y : ℝ => z.2 ^ m + y) ?_
    apply Finset.sum_congr rfl
    intro i _
    rw [map_smul,map_smul,smul_eq_mul,mul_comm]
  rw [← eq,ev,mul_eq_zero,or_iff_left nz]

#print axioms stable_readout
#print axioms polynomial_of_shift
end Wedge.Prepare
