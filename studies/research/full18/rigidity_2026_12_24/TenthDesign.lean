import TenthBounds
import TenthTransfer
import NineNative

/-! Nine equally spaced initial observations followed by one freely
designed reading. Admissibility uses precisely the nine original times
and the extra time. The unknown scanner does not enter the time choice. -/
noncomputable section
namespace Wedge.Tenth
open Set Wedge.AnalyticOptics Wedge.AnalyticOptics.Record Wedge.Sampling
open Wedge.Candidates Wedge.Specialization Wedge.GlobalReduction
set_option maxHeartbeats 2000000

theorem boundsWindow {P : Set Parameters} {s : ℝ} (hs : 0 < s)
    (b : Bounds P s) {x : Parameters} (hx : x ∈ P) (d : x ∈ domain (clock s 9)) :
    windowAt s x := by
  have speed (i : Fin 3) : |((unpack x).rotor i).speed| < s/2 :=
    (b.speed x hx i).trans_lt (by linarith)
  intro i
  fin_cases i
  · exact speed 0
  · exact speed 1
  · exact speed 2
  · exact d.chart.wedge 0
  · exact d.chart.wedge 1
  · exact d.chart.wedge 2
  · exact b.phase x hx 0
  · exact b.phase x hx 1
  · exact b.phase x hx 2
  · exact d.chart.ax
  · exact d.chart.ay

theorem countableNine {P : Set Parameters} {s : ℝ} (hs : 0 < s) (b : Bounds P s) :
    IsMeagre {x | ¬ (rivals P (clock s 9) x).Countable} := by
  obtain ⟨G,op,_,dense,fin⟩ := Wedge.Nine.native_finite hs
  apply (thinPlanes.union (edge op)).mono
  intro x large
  by_cases exc : x ∈ exceptionalPlanes
  · exact Or.inl exc
  right
  have h : (rivals P (clock s 9) x).Nonempty := by
    apply nonempty_iff_ne_empty.mpr
    intro e
    apply large
    rw [e]
    exact countable_empty
  obtain ⟨z,hx,_,_,dx,_⟩ := h
  have ng (i : Fin 3) : 1 < ((unpack x).rotor i).glass := by
    apply lt_of_le_of_ne (b.glass x hx i)
    intro e
    exact exc (Or.inr (mem_iUnion.mpr ⟨i,e.symm⟩))
  refine ⟨dense ⟨dx,ng⟩,?_⟩
  intro hG
  apply large
  apply (fin x hG).countable.mono
  rintro y ⟨_,hy,_,_,dy,e⟩
  exact ⟨dy,b.glass y hy,boundsWindow hs b hy dy,e⟩

theorem gridGuide {P : Set Parameters} {s : ℝ} (b : Bounds P s)
    (n : ℕ) (pos : 0 < (n : ℝ)) (sn : s < n) : ClockPrior P n pos := by
  apply deriveClock
  refine ⟨?_,b.tilt,b.phase,b.glass⟩
  intro x hx i
  exact (b.speed x hx i).trans (by linarith)

/-- Existence of a generic tenth reading needs no tameness theorem. -/
theorem chooseAfterNine (proof17 : GenericIdentification)
    {P : Set Parameters} (prior : IsLocallyClosed P) (phases : independentPhases P)
    {s : ℝ} (hs : 0 < s) (b : Bounds P s) {u v : ℝ} (uv : u < v) :
    ∃ t ∈ Ioo u v, IsMeagre (exceptions P (clock s 9) t) :=
  designedTime prior phases (clock s 9) (countableNine hs b) s
    (fun n pos sn => referenceGrid proof17 (gridGuide b n pos sn)) uv

theorem finiteAfterNine (proof17 : GenericIdentification)
    {P : Set Parameters} (prior : IsLocallyClosed P) (phases : independentPhases P)
    {s : ℝ} (hs : 0 < s) (b : Bounds P s) (I : Set ℝ)
    (tame : (I ∩ failures P (clock s 9)).Infinite →
      (interior (I ∩ failures P (clock s 9))).Nonempty) :
    ∃ T : Set ℝ, T.Finite ∧ T ⊆ I ∧ ∀ t ∈ I, t ∉ T →
      ∃ E : Set Parameters, IsMeagre E ∧
        ∀ x ∈ P, x ∉ E → x ∈ domain (clock s 9) → valid x t →
        ∀ y ∈ P, y ∈ domain (clock s 9) → valid y t →
        trace (clock s 9) x = trace (clock s 9) y → posn x t = posn y t → x = y :=
  finiteDesign proof17 prior (fun _ h => h) phases (clock s 9)
    (countableNine hs b) s (gridGuide b) I tame

#print axioms boundsWindow
#print axioms countableNine
#print axioms gridGuide
#print axioms chooseAfterNine
#print axioms finiteAfterNine
end Wedge.Tenth
