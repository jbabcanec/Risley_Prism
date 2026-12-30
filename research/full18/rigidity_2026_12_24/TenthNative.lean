import TenthBaire

/-! One additional exposure with a variable real time, using the same
coupled Snell chart as every fixed record. -/
noncomputable section
open Set TopologicalSpace
namespace Wedge.Tenth
open Wedge.AnalyticOptics Wedge.AnalyticOptics.Record
set_option maxHeartbeats 1200000

def startAt (p : Parameters × ℝ) : Parameters :=
  fun i => if 6 ≤ i.val ∧ i.val < 9 then
    2 * Real.pi * p.1 (i-6) * p.2 + p.1 i else p.1 i

theorem startContinuous : Continuous startAt := by
  apply continuous_pi
  intro i
  by_cases h : 6 ≤ i.val ∧ i.val < 9
  · simp only [startAt, if_pos h]
    exact (((continuous_const.mul ((continuous_apply _).comp continuous_fst)).mul
      continuous_snd).add ((continuous_apply _).comp continuous_fst))
  · simp only [startAt, if_neg h]
    exact (continuous_apply _).comp continuous_fst

theorem startFace (x : Parameters) (i : Fin 3) (t : ℝ) :
    face ((unpack (startAt (x,t))).rotor i) 0 = face ((unpack x).rotor i) t := by
  have h : 6 ≤ (Fin.castLE (by decide : 3 ≤ 18) i + 6).val ∧
      (Fin.castLE (by decide : 3 ≤ 18) i + 6).val < 9 := by revert i; decide
  have no : ¬ (6 ≤ (Fin.castLE (by decide : 3 ≤ 18) i + 3).val ∧
      (Fin.castLE (by decide : 3 ≤ 18) i + 3).val < 9) := by revert i; decide
  simp only [face,angle,unpack,mul_zero,zero_add,startAt,if_pos h,if_neg no,add_sub_cancel_right]

theorem startSnapshot (x : Parameters) (t : ℝ) :
    snapshot (unpack (startAt (x,t))) 0 = snapshot (unpack x) t := by
  have idx (i : Fin 3) : ((unpack (startAt (x,t))).rotor i).glass =
      ((unpack x).rotor i).glass := by
    have no : ¬ (6 ≤ (Fin.castLE (by decide : 3 ≤ 18) i + 9).val ∧
        (Fin.castLE (by decide : 3 ≤ 18) i + 9).val < 9) := by revert i; decide
    simp only [unpack,startAt,if_neg no]
  simp only [snapshot,startFace,idx]
  rfl

def valid (x : Parameters) (t : ℝ) :=
  Chart (unpack x) ∧ (snapshot (unpack x) t).Strict

def posn (x : Parameters) (t : ℝ) := (snapshot (unpack x) t).screen

def zeroTime (_ : Unit) : ℝ := 0

theorem startDomain (x : Parameters) (t : ℝ) :
    startAt (x,t) ∈ domain zeroTime ↔ valid x t := by
  have wedge (i : Fin 3) : ((unpack (startAt (x,t))).rotor i).wedge =
      ((unpack x).rotor i).wedge := by
    have no : ¬ (6 ≤ (Fin.castLE (by decide : 3 ≤ 18) i + 3).val ∧
        (Fin.castLE (by decide : 3 ≤ 18) i + 3).val < 9) := by revert i; decide
    simp only [unpack,startAt,if_neg no]
  constructor
  · intro h
    refine ⟨⟨fun i => (wedge i) ▸ h.chart.wedge i,h.chart.ax,h.chart.ay⟩,?_⟩
    rw [← startSnapshot]
    exact h.strict ()
  · rintro ⟨v,s⟩
    refine ⟨⟨fun i => (wedge i).symm ▸ v.wedge i,v.ax,v.ay⟩,?_⟩
    intro i
    rw [zeroTime,startSnapshot]
    exact s

theorem localExposure :
    IsOpen {p : Parameters × ℝ | valid p.1 p.2} ∧
    ∀ p : Parameters × ℝ, valid p.1 p.2 →
      ContinuousAt (fun q : Parameters × ℝ => posn q.1 q.2) p := by
  constructor
  · have e : {p : Parameters × ℝ | valid p.1 p.2} = startAt ⁻¹' domain zeroTime := by
      ext p
      exact (startDomain p.1 p.2).symm
    rw [e]
    exact (finiteChart _).1.preimage startContinuous
  · intro p hp
    have q := ((finiteChart zeroTime).2 (startAt p)
      ((startDomain _ _).mpr hp)).continuousAt.comp (x:=p) startContinuous.continuousAt
    have h : (fun q : Parameters × ℝ => posn q.1 q.2) =
        fun q => trace zeroTime (startAt q) () := by
      funext q
      exact congrArg Scanner.screen (startSnapshot q.1 q.2).symm
    rw [h]
    exact (continuous_apply ()).continuousAt.comp q

#print axioms startContinuous
#print axioms startFace
#print axioms startSnapshot
#print axioms startDomain
#print axioms localExposure
end Wedge.Tenth
