import TenthUpper
import TenthShift

/-! Reduction to the ordinary grid starting at zero. Speeds are unchanged
by the shift and each phase is placed back in its single-turn window. -/
noncomputable section
open Set
namespace Wedge.Tenth
open Wedge.AnalyticOptics Wedge.AnalyticOptics.Record
set_option maxHeartbeats 1600000

theorem translatedFace (r : ℝ) (z : Fin 18 → ℤ) (x : Parameters)
    (t : ℝ) (i : Fin 3) :
    face ((unpack (translate r z x)).rotor i) t =
    face ((unpack x).rotor i) (r+t) := by
  let j := Fin.castLE (by decide : 3 ≤ 18) i
  have hp : phase (j+6) := by unfold j; revert i; decide
  have hn : ¬ phase j := by unfold j; revert i; decide
  have hw : ¬ phase (j+3) := by unfold j; revert i; decide
  have e : angle ((unpack (translate r z x)).rotor i) t =
      angle ((unpack x).rotor i) (r+t) - (z (j+6) : ℝ) * (2*Real.pi) := by
    unfold j at hp hn ⊢
    simp only [angle,unpack,translate,if_pos hp,if_neg hn,add_sub_cancel_right]
    ring
  have tilt : ((unpack (translate r z x)).rotor i).wedge =
      ((unpack x).rotor i).wedge := by
    unfold j at hw
    simp only [unpack,translate,if_neg hw]
  simp only [face,e,tilt,Real.sin_sub_int_mul_two_pi,Real.cos_sub_int_mul_two_pi]

theorem translatedRay (r : ℝ) (z : Fin 18 → ℤ) (x : Parameters) (t : ℝ) :
    snapshot (unpack (translate r z x)) t = snapshot (unpack x) (r+t) := by
  have idx (i : Fin 3) : ((unpack (translate r z x)).rotor i).glass =
      ((unpack x).rotor i).glass := by
    have no : ¬ phase (Fin.castLE (by decide : 3 ≤ 18) i + 9) := by
      revert i; decide
    simp only [unpack,translate,if_neg no]
  simp only [snapshot,translatedFace,idx]
  rfl

theorem translatedDomain {q : ℚ} {n : ℕ} (z : Fin 18 → ℤ) {x : Parameters}
    (h : x ∈ domain (tick q n)) : translate q z x ∈ domain (tick 0 n) := by
  refine ⟨⟨?_,h.chart.ax,h.chart.ay⟩,?_⟩
  · intro i
    have no : ¬ phase (Fin.castLE (by decide : 3 ≤ 18) i + 3) := by revert i; decide
    simpa only [unpack,translate,if_neg no] using h.chart.wedge i
  · intro i
    simp only [translatedRay,tick,Rat.cast_zero,zero_add]
    exact h.strict i

theorem shiftedGrid {P : Set Parameters} (prior : independentPhases P)
    (q : ℚ) (n : ℕ) (base : IsMeagre (gridExceptions P 0 n)) :
    IsMeagre (gridExceptions P q n) := by
  have bad : IsMeagre (⋃ z : Fin 18 → ℤ, translate q z ⁻¹' gridExceptions P 0 n) :=
    isMeagre_iUnion fun z => rebaseSmall q z base
  apply bad.mono
  rintro x ⟨hx,dx,y,hy,dy,d,e⟩
  obtain ⟨z,zp⟩ := normalize prior hx q
  obtain ⟨w,wp⟩ := normalize prior hy q
  refine mem_iUnion.mpr ⟨z,zp,translatedDomain z dx,translate q w y,wp,
    translatedDomain w dy,fun h => d (distinguish (prior.1 x hx) (prior.1 y hy) h),?_⟩
  funext i
  simp only [trace,observations,translatedRay,tick,Rat.cast_zero,zero_add]
  exact congrFun e i

/-- Choose a tenth time in any open interval. The generic-grid premise
now uses only unshifted clocks. There is no tameness premise here. -/
theorem designedTime {P : Set Parameters} (prior : IsLocallyClosed P)
    (phases : independentPhases P) (τ : Fin 9 → ℝ)
    (nine : IsMeagre {x | ¬ (rivals P τ x).Countable})
    (S : ℝ) (grid : ∀ n : ℕ, 0 < (n : ℝ) → S < n →
      IsMeagre (gridExceptions P 0 n)) {a b : ℝ} (lt : a < b) :
    ∃ t ∈ Ioo a b, IsMeagre (exceptions P τ t) :=
  chooseTenth prior (tenthGeneric prior τ nine S
    (fun q n pos sn => shiftedGrid phases q n (grid n pos sn))) lt

#print axioms translatedFace
#print axioms translatedRay
#print axioms translatedDomain
#print axioms shiftedGrid
#print axioms designedTime
end Wedge.Tenth
