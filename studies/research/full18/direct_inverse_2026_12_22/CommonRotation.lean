import PhysicalStrip

/-! A failed converse would force a single specific type of identically
vanishing determinant on an entire plane, including its signed extension. -/
namespace PhaseScan
open Real Set
noncomputable section

theorem diagonal_in_plane {a b c : Glass} {u v : Motor}
    (hn : ¬FlatPair a b c u v) (hd : wedge2 (diffAngles u) (diffAngles v) = 0) :
    ∃ p q : ℝ, p • u + q • v = diagonal := by
  have h : u.1*v.2.1 - v.1*u.2.1 ≠ 0 ∨ u.1*v.2.2 - v.1*u.2.2 ≠ 0 ∨
      u.2.1*v.2.2 - v.2.1*u.2.2 ≠ 0 := by
    unfold FlatPair at hn
    tauto
  dsimp only [wedge2,diffAngles] at hd
  rcases h with g | g | g
  · refine ⟨(v.2.1-v.1)/(u.1*v.2.1-v.1*u.2.1),
      (u.1-u.2.1)/(u.1*v.2.1-v.1*u.2.1),?_⟩
    apply Prod.ext
    · change (v.2.1-v.1)/(u.1*v.2.1-v.1*u.2.1)*u.1 +
        (u.1-u.2.1)/(u.1*v.2.1-v.1*u.2.1)*v.1 = 1
      rw [div_mul_eq_mul_div,div_mul_eq_mul_div,← add_div,div_eq_iff g,one_mul]
      ring
    · apply Prod.ext
      · change (v.2.1-v.1)/(u.1*v.2.1-v.1*u.2.1)*u.2.1 +
          (u.1-u.2.1)/(u.1*v.2.1-v.1*u.2.1)*v.2.1 = 1
        rw [div_mul_eq_mul_div,div_mul_eq_mul_div,← add_div,div_eq_iff g,one_mul]
        ring
      · change (v.2.1-v.1)/(u.1*v.2.1-v.1*u.2.1)*u.2.2 +
          (u.1-u.2.1)/(u.1*v.2.1-v.1*u.2.1)*v.2.2 = 1
        rw [div_mul_eq_mul_div,div_mul_eq_mul_div,← add_div,div_eq_iff g,one_mul]
        linarith only [hd]
  · refine ⟨(v.2.2-v.1)/(u.1*v.2.2-v.1*u.2.2),
      (u.1-u.2.2)/(u.1*v.2.2-v.1*u.2.2),?_⟩
    apply Prod.ext
    · change (v.2.2-v.1)/(u.1*v.2.2-v.1*u.2.2)*u.1 +
        (u.1-u.2.2)/(u.1*v.2.2-v.1*u.2.2)*v.1 = 1
      rw [div_mul_eq_mul_div,div_mul_eq_mul_div,← add_div,div_eq_iff g,one_mul]
      ring
    · apply Prod.ext
      · change (v.2.2-v.1)/(u.1*v.2.2-v.1*u.2.2)*u.2.1 +
          (u.1-u.2.2)/(u.1*v.2.2-v.1*u.2.2)*v.2.1 = 1
        rw [div_mul_eq_mul_div,div_mul_eq_mul_div,← add_div,div_eq_iff g,one_mul]
        linarith only [hd]
      · change (v.2.2-v.1)/(u.1*v.2.2-v.1*u.2.2)*u.2.2 +
          (u.1-u.2.2)/(u.1*v.2.2-v.1*u.2.2)*v.2.2 = 1
        rw [div_mul_eq_mul_div,div_mul_eq_mul_div,← add_div,div_eq_iff g,one_mul]
        ring
  · refine ⟨(v.2.2-v.2.1)/(u.2.1*v.2.2-v.2.1*u.2.2),
      (u.2.1-u.2.2)/(u.2.1*v.2.2-v.2.1*u.2.2),?_⟩
    apply Prod.ext
    · change (v.2.2-v.2.1)/(u.2.1*v.2.2-v.2.1*u.2.2)*u.1 +
        (u.2.1-u.2.2)/(u.2.1*v.2.2-v.2.1*u.2.2)*v.1 = 1
      rw [div_mul_eq_mul_div,div_mul_eq_mul_div,← add_div,div_eq_iff g,one_mul]
      linarith only [hd]
    · apply Prod.ext
      · change (v.2.2-v.2.1)/(u.2.1*v.2.2-v.2.1*u.2.2)*u.2.1 +
          (u.2.1-u.2.2)/(u.2.1*v.2.2-v.2.1*u.2.2)*v.2.1 = 1
        rw [div_mul_eq_mul_div,div_mul_eq_mul_div,← add_div,div_eq_iff g,one_mul]
        ring
      · change (v.2.2-v.2.1)/(u.2.1*v.2.2-v.2.1*u.2.2)*u.2.2 +
          (u.2.1-u.2.2)/(u.2.1*v.2.2-v.2.1*u.2.2)*v.2.2 = 1
        rw [div_mul_eq_mul_div,div_mul_eq_mul_div,← add_div,div_eq_iff g,one_mul]
        ring

def minorOnPlane (F : Motor → XY) (s u v : Motor) (y : XY) : ℝ :=
  let L := fderiv ℝ F (phaseChart s u v y)
  wedge2 (L u) (L v)

theorem remaining_obstruction {a b c : Glass} {x : BeamState} (h : Hardware a b c x)
    {s w : Motor} {V : Submodule ℝ Motor}
    (thin : interior (rayScreen a b c x '' reducedPhase s w V) = ∅)
    (bad : ¬projectedLine a b c w V) :
    a.active ∧ b.active ∧ c.active ∧
    ∃ u ∈ insert w (V : Set Motor), ∃ v ∈ V, ¬FlatPair a b c u v ∧
      (∃ p q : ℝ, p • u + q • v = diagonal) ∧
      ∀ y : XY, minorOnPlane (rayScreen a b c x) s u v y = 0 := by
  have H : ¬(a.active → b.active → c.active →
      ∀ u ∈ insert w (V : Set Motor), ∀ v ∈ V, ¬FlatPair a b c u v →
        wedge2 (diffAngles u) (diffAngles v) ≠ 0) :=
    fun cov => bad ((physical_phase_iff h s w V cov).mp thin)
  push Not at H
  obtain ⟨A,B,C,u,hu,v,hv,hn,hd⟩ := H
  refine ⟨A,B,C,u,hu,v,hv,hn,diagonal_in_plane hn hd,?_⟩
  let D : Set XY := Prod.fst ⁻¹' Ioo (0:ℝ) 1
  have ho : IsOpen D := isOpen_Ioo.preimage continuous_fst
  have hi : (interior D).Nonempty := by
    rw [ho.interior_eq]
    exact ⟨(1/2,0),show (1:ℝ)/2 ∈ Ioo (0:ℝ) 1 by norm_num⟩
  let F := rayScreen a b c x
  have incl : (F ∘ phaseChart s u v) '' D ⊆ F '' reducedPhase s w V := by
    rintro _ ⟨z,hz,rfl⟩
    refine ⟨phaseChart s u v z,?_,rfl⟩
    change z.1 ∈ Ioo (0:ℝ) 1 at hz
    rcases mem_insert_iff.mp hu with rfl | hk
    · exact ⟨z.1,⟨hz.1.le,hz.2.le⟩,z.2 • v,V.smul_mem _ hv,rfl⟩
    · refine ⟨0,⟨le_rfl,zero_le_one⟩,z.1 • u+z.2 • v,
        V.add_mem (V.smul_mem _ hk) (V.smul_mem _ hv),?_⟩
      rw [phaseChart,zero_smul,add_zero,add_assoc]
  exact chart_minors (s := s) (u := u) (v := v) (snell_analytic h.ha h.hb h.hc h.hx)
    hi (Set.eq_empty_of_subset_empty ((interior_mono incl).trans_eq thin))

/-- This is the remaining hypothesis. No value of this type is assumed globally. -/
def CommonRotationTest (a b c : Glass) (x : BeamState) : Prop :=
  a.active → b.active → c.active → ∀ s u v : Motor, ¬FlatPair a b c u v →
    (∃ p q : ℝ, p • u + q • v = diagonal) →
    ∃ y : XY, minorOnPlane (rayScreen a b c x) s u v y ≠ 0

theorem phase_iff_of_common_rotation {a b c : Glass} {x : BeamState}
    (h : Hardware a b c x) (test : CommonRotationTest a b c x)
    (s w : Motor) (V : Submodule ℝ Motor) :
    interior (rayScreen a b c x '' reducedPhase s w V) = ∅ ↔ projectedLine a b c w V := by
  refine ⟨?_,fun p => physical_thin_of_active_line h.ha h.hb h.hc h.hx
    (projected_active_line s p)⟩
  intro thin
  by_contra bad
  obtain ⟨A,B,C,u,_,v,_,hn,hd,zero⟩ := remaining_obstruction h thin bad
  obtain ⟨y,hy⟩ := test A B C s u v hn hd
  exact hy (zero y)

end
end PhaseScan

#print axioms PhaseScan.diagonal_in_plane
#print axioms PhaseScan.remaining_obstruction
#print axioms PhaseScan.phase_iff_of_common_rotation
