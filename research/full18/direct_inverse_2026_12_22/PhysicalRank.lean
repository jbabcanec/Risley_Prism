import PhysicalPairing
import Columns
import MomentumAngles

/-! No auxiliary rank, direction, forward-flight or continuation hypotheses.
The active angular columns follow their own motor angles everywhere. -/
namespace PhaseScan
open Real Set
noncomputable section

theorem physical_columns {a b c : Glass} {v : BeamState} (h : Hardware a b c v) :
    let F := rayScreen a b c v
    (a.active → Follows (fun t : Motor => t.1) (fun t => fderiv ℝ F t e₁)) ∧
    (b.active → Follows (fun t : Motor => t.2.1) (fun t => fderiv ℝ F t e₂)) ∧
    (c.active → Follows (fun t : Motor => t.2.2) (fun t => fderiv ℝ F t e₃)) := by
  have hf := snell_analytic h.ha h.hb h.hc h.hx
  have ac := momentum_angles h.ha h.hb h.hc h.hx
  have cc := momentum_continuous h.ha h.hb h.hc h.hx
  have J := snell_frechet_columns h.ha h.hb h.hc h.hx
  have g := snell_prior h.ha h.hb h.hc h.hx
  refine ⟨fun a₁ => follows_column hf ac.1 cc.1 e₁ ?_,
    fun a₂ => follows_column hf ac.2.1 cc.2.1 e₂ ?_,
    fun a₃ => follows_column hf ac.2.2 cc.2.2 e₃ ?_⟩
  · intro t
    rw [(J t).1]
    exact positive_scale (active_kick (g t).1 a₁) (physical_pairing h t).1
  · intro t
    rw [(J t).2.1]
    exact positive_scale (active_kick (g t).2.2.1 a₂) (physical_pairing h t).2.1
  · intro t
    rw [(J t).2.2]
    exact positive_scale (active_kick (g t).2.2.2.2.1 a₃) (physical_pairing h t).2.2

theorem column_ne_zero {θ : Motor → ℝ} {J : Motor → XY}
    (h : Follows θ J) (t : Motor) : J t ≠ 0 := by
  obtain ⟨f,_,_,_,d⟩ := h
  obtain ⟨r,p,e⟩ := d t
  have q : 0 < len (J t) := by rw [e,face_len p.le]; exact p
  intro z
  simp [z,len,dp] at q

theorem physical_nonvanishing {a b c : Glass} {v : BeamState} (h : Hardware a b c v)
    (t : Motor) :
    let J := fderiv ℝ (rayScreen a b c v) t
    (a.active → J e₁ ≠ 0) ∧ (b.active → J e₂ ≠ 0) ∧ (c.active → J e₃ ≠ 0) := by
  have D := physical_columns h
  exact ⟨fun A => column_ne_zero (D.1 A) t,fun B => column_ne_zero (D.2.1 B) t,
    fun C => column_ne_zero (D.2.2 C) t⟩

theorem physical_transverse_chart {a b c : Glass} {v : BeamState}
    (h : Hardware a b c v) (A : a.active) (B : b.active) (C : c.active)
    (s p q : ℝ) {D : Set XY} (hi : (interior D).Nonempty) :
    interior ((rayScreen a b c v ∘ phaseChart (s,s,s) (direction₁ p) (direction₂ q)) '' D) ≠ ∅ := by
  have d := physical_columns h
  exact snell_transverse h.ha h.hb h.hc h.hx ⟨d.1 A,d.2.1 B,d.2.2 C⟩ s p q hi

end
end PhaseScan

#print axioms PhaseScan.physical_columns
#print axioms PhaseScan.column_ne_zero
#print axioms PhaseScan.physical_nonvanishing
#print axioms PhaseScan.physical_transverse_chart
