import Witness

namespace PhaseScan
open Real
noncomputable section

namespace RunData

/-- A numerical success includes mechanics, the actual outer radius, and
two-sided coverage together with exclusion of all smaller trains. -/
structure Complete (d : RunData) : Prop where
  mechanics : MotorOK d.ticks d.turns d.sequence
  two : d.rig.count = 2
  outer : (∀ i, (d.target i).1^2+(d.target i).2^2 ≤ d.radius^2) ∧
      ∃ i, (d.target i).1^2+(d.target i).2^2 = d.radius^2
  interval : 0 ≤ d.bound ∧ d.bound ≤ d.radius/20
  fits : ∀ e : ℝ, d.bound ≤ e → ScanCovers d.atAnchor d.rig.trace e
  minimal : ∀ (T : Type) (q : Train T) (a : Spot) (e : ℝ),
      q.Prior → 0 ≤ e → e ≤ d.radius/20 →
      ScanCovers (anchored d.target a) q.trace e → d.rig.count ≤ q.count

variable (d : RunData)

theorem certified (v : Fin 4 → Spot) (r : ℝ)
    (keys : ∀ i : Fin 4, toSpot (d.four i) = v i)
    (radius : (d.radiusSq:ℝ)/(iScale:ℝ)^2 = r)
    (exclude : ∀ {T : Type} {m : ℕ} {w : Train T} {z : Fin m → Spot} {a : Spot} {e : ℝ},
      (∀ i, ∃ j, z j = v i) → 0 ≤ e → 400*e^2 ≤ r →
      w.Prior → ScanCovers (anchored z a) w.trace e → 2 ≤ w.count)
    (test : d.audit = true) : d.Complete := by
  have h := d.audit_ok test
  have mech := d.mechanics h
  have two : d.rig.count = 2 := mech.count
  have nr : 0 ≤ d.radius := Real.sqrt_nonneg _
  have ne : 0 ≤ d.bound := by unfold bound; positivity
  refine ⟨mech,two,d.radius_exact h,⟨ne,?_⟩,?_,?_⟩
  · unfold bound
    linarith
  · intro e he
    have sq := pow_le_pow_left₀ ne he 2
    constructor
    · intro i
      obtain ⟨t,ht⟩ := (d.coverage h).1 i
      exact ⟨t,le_trans ht sq⟩
    · intro t
      obtain ⟨i,hi⟩ := (d.coverage h).2 t
      exact ⟨i,le_trans hi sq⟩
  · intro T q a e valid he le covers
    rw [two]
    have hex : ∀ i, ∃ j, d.target j = v i := by
      intro i
      obtain ⟨hi,eq⟩ := h.keys i i.isLt
      refine ⟨⟨d.index i,hi⟩,?_⟩
      exact (congrArg toSpot eq).trans (keys i)
    have r2 : d.radius^2 = r :=
      (Real.sq_sqrt (div_nonneg (by exact_mod_cast h.radius : (0:ℝ) ≤ d.radiusSq)
        (sq_nonneg (iScale:ℝ)))).trans radius
    have b := pow_le_pow_left₀ he le 2
    exact exclude hex he (by linarith only [r2,b]) valid covers

end RunData
end
end PhaseScan

#print axioms PhaseScan.RunData.certified
