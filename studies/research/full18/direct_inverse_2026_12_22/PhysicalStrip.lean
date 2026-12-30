import PhysicalRank
import StripRank
import TiltStrip

/-! Active projection of a reduced phase strip, in unwrapped radians.
The three-active common-rotation planes of rank two are excluded from the iff. -/
namespace PhaseScan
open Real Set
noncomputable section

def phaseStrip (s u v : Motor) : Set Motor :=
  {w | ∃ t ∈ Icc (0:ℝ) 1, ∃ r : ℝ, w = s + t • u + r • v}

def FlatPair (a b c : Glass) (u v : Motor) : Prop :=
  (a.active → b.active → u.1*v.2.1 - v.1*u.2.1 = 0) ∧
  (a.active → c.active → u.1*v.2.2 - v.1*u.2.2 = 0) ∧
  (b.active → c.active → u.2.1*v.2.2 - v.2.1*u.2.2 = 0)

private theorem flat_or_pivot {a b c : Glass} {u v : Motor} (h : FlatPair a b c u v) :
    (∃ k : ℝ, (a.active → v.1=k*u.1) ∧ (b.active → v.2.1=k*u.2.1) ∧
      (c.active → v.2.2=k*u.2.2)) ∨
    ((a.active → u.1=0) ∧ (b.active → u.2.1=0) ∧ (c.active → u.2.2=0)) := by
  by_cases A : a.active ∧ u.1 ≠ 0
  · have hn := A.2
    left
    refine ⟨v.1/u.1,fun _ => (div_mul_cancel₀ _ hn).symm,?_,?_⟩
    · intro B
      field_simp
      linarith only [h.1 A.1 B]
    · intro C
      field_simp
      linarith only [h.2.1 A.1 C]
  by_cases B : b.active ∧ u.2.1 ≠ 0
  · have hn := B.2
    left
    refine ⟨v.2.1/u.2.1,?_,fun _ => (div_mul_cancel₀ _ hn).symm,?_⟩
    · intro D
      field_simp
      linarith only [h.1 D B.1]
    · intro C
      field_simp
      linarith only [h.2.2 B.1 C]
  by_cases C : c.active ∧ u.2.2 ≠ 0
  · have hn := C.2
    left
    refine ⟨v.2.2/u.2.2,?_,?_,fun _ => (div_mul_cancel₀ _ hn).symm⟩
    · intro D
      field_simp
      linarith only [h.2.1 D C.1]
    · intro D
      field_simp
      linarith only [h.2.2 D C.1]
  exact Or.inr ⟨fun a' => Classical.byContradiction fun n => A ⟨a',n⟩,
    fun b' => Classical.byContradiction fun n => B ⟨b',n⟩,fun c' => Classical.byContradiction fun n => C ⟨c',n⟩⟩

theorem physical_strip_thin {a b c : Glass} {x : BeamState} (h : Hardware a b c x)
    {s u v : Motor} {U : Set Motor} (hs : U ⊆ phaseStrip s u v)
    (hr : FlatPair a b c u v) : interior (rayScreen a b c x '' U) = ∅ := by
  apply physical_thin_of_active_line h.ha h.hb h.hc h.hx
  rcases flat_or_pivot hr with ⟨k,A,B,C⟩ | ⟨A,B,C⟩
  · refine ⟨s,u,?_⟩
    intro w hw
    obtain ⟨t,_,r,rfl⟩ := hs hw
    refine ⟨t+r*k,?_,?_,?_⟩
    · intro H
      change s.1+t*u.1+r*v.1 = s.1+(t+r*k)*u.1
      rw [A H]
      ring
    · intro H
      change s.2.1+t*u.2.1+r*v.2.1 = s.2.1+(t+r*k)*u.2.1
      rw [B H]
      ring
    · intro H
      change s.2.2+t*u.2.2+r*v.2.2 = s.2.2+(t+r*k)*u.2.2
      rw [C H]
      ring
  · refine ⟨s,v,?_⟩
    intro w hw
    obtain ⟨t,_,r,rfl⟩ := hs hw
    refine ⟨r,?_,?_,?_⟩
    · intro H
      change s.1+t*u.1+r*v.1 = s.1+r*v.1
      rw [A H,mul_zero,add_zero]
    · intro H
      change s.2.1+t*u.2.1+r*v.2.1 = s.2.1+r*v.2.1
      rw [B H,mul_zero,add_zero]
    · intro H
      change s.2.2+t*u.2.2+r*v.2.2 = s.2.2+r*v.2.2
      rw [C H,mul_zero,add_zero]

theorem physical_strip_rank {a b c : Glass} {x : BeamState} (h : Hardware a b c x)
    {s u v : Motor} {U : Set Motor} (hs : phaseStrip s u v ⊆ U)
    (hr : TwoActiveRank a b c u v ∨
      (a.active ∧ b.active ∧ c.active ∧ wedge2 (diffAngles u) (diffAngles v) ≠ 0)) :
    interior (rayScreen a b c x '' U) ≠ ∅ := by
  have cols := physical_columns h
  rcases hr with pair | ⟨A,B,C,det⟩
  · exact snell_strip_interior h.ha h.hb h.hc h.hx cols (s := s)
      (fun z hz => hs ⟨z.1,hz,z.2,rfl⟩) pair
  · exact transverse_strip_interior (snell_analytic h.ha h.hb h.hc h.hx)
      ⟨cols.1 A,cols.2.1 B,cols.2.2 C⟩ (s := s) det
      (fun t ht r => hs ⟨t,ht,r,rfl⟩)

theorem physical_strip_iff {a b c : Glass} {x : BeamState} (h : Hardware a b c x)
    (s u v : Motor)
    (covered : a.active → b.active → c.active → ¬FlatPair a b c u v →
      wedge2 (diffAngles u) (diffAngles v) ≠ 0) :
    interior (rayScreen a b c x '' phaseStrip s u v) = ∅ ↔ FlatPair a b c u v := by
  refine ⟨?_,physical_strip_thin h (Subset.refl _)⟩
  intro thin
  by_contra H
  refine physical_strip_rank h (Subset.refl (phaseStrip s u v)) ?_ thin
  by_cases D : a.active ∧ b.active ∧ c.active
  · exact Or.inr ⟨D.1,D.2.1,D.2.2,covered D.1 D.2.1 D.2.2 H⟩
  left
  unfold FlatPair at H
  unfold TwoActiveRank
  tauto

theorem physical_two_active_iff {a b c : Glass} {x : BeamState} (h : Hardware a b c x)
    (s u v : Motor) (few : ¬(a.active ∧ b.active ∧ c.active)) :
    interior (rayScreen a b c x '' phaseStrip s u v) = ∅ ↔ FlatPair a b c u v :=
  physical_strip_iff h s u v (fun A B C => (few ⟨A,B,C⟩).elim)

/-- The lift of a whole reduced phase set, with any subspace of free phases. -/
def reducedPhase (s w : Motor) (V : Submodule ℝ Motor) : Set Motor :=
  {x | ∃ t ∈ Icc (0:ℝ) 1, ∃ v ∈ V, x = s+t • w+v}

def projectedLine (a b c : Glass) (w : Motor) (V : Submodule ℝ Motor) : Prop :=
  ∀ u ∈ insert w (V : Set Motor), ∀ v ∈ V, FlatPair a b c u v

private theorem flat_flip {a b c : Glass} {u v : Motor} (h : FlatPair a b c u v) :
    FlatPair a b c v u := by
  refine ⟨fun A B => ?_,fun A C => ?_,fun B C => ?_⟩
  · linarith only [h.1 A B]
  · linarith only [h.2.1 A C]
  · linarith only [h.2.2 B C]

theorem projected_active_line {a b c : Glass} {w : Motor} {V : Submodule ℝ Motor}
    (s : Motor) (hr : projectedLine a b c w V) :
    ActiveLine a b c (reducedPhase s w V) := by
  let D := insert w (V : Set Motor)
  let null := fun u : Motor =>
    (a.active → u.1=0) ∧ (b.active → u.2.1=0) ∧ (c.active → u.2.2=0)
  have span : ∃ d : Motor, ∀ v ∈ D, ∃ k : ℝ, (a.active → v.1=k*d.1) ∧
      (b.active → v.2.1=k*d.2.1) ∧ (c.active → v.2.2=k*d.2.2) := by
    by_cases hl : ∃ d ∈ D, ¬null d
    · obtain ⟨d,hd,hn⟩ := hl
      refine ⟨d,?_⟩
      intro v hv
      have M : FlatPair a b c d v := by
        rcases mem_insert_iff.mp hv with rfl | hv'
        · rcases mem_insert_iff.mp hd with rfl | hd'
          · exact ⟨fun _ _ => by ring,fun _ _ => by ring,fun _ _ => by ring⟩
          · exact flat_flip (hr _ (mem_insert _ _) _ hd')
        · exact hr _ hd _ hv'
      exact (flat_or_pivot M).resolve_right hn
    · refine ⟨0,?_⟩
      intro v hv
      have hv' : null v := Classical.byContradiction fun e => hl ⟨v,hv,e⟩
      refine ⟨0,fun h => ?_,fun h => ?_,fun h => ?_⟩
      · rw [hv'.1 h,zero_mul]
      · rw [hv'.2.1 h,zero_mul]
      · rw [hv'.2.2 h,zero_mul]
  obtain ⟨d,hd⟩ := span
  obtain ⟨k,A,B,C⟩ := hd w (mem_insert _ _)
  refine ⟨s,d,?_⟩
  rintro _ ⟨t,_,v,hv,rfl⟩
  obtain ⟨l,E,F,G⟩ := hd v (mem_insert_of_mem _ hv)
  refine ⟨t*k+l,?_,?_,?_⟩
  · intro H
    change s.1+t*w.1+v.1 = s.1+(t*k+l)*d.1
    rw [A H,E H]
    ring
  · intro H
    change s.2.1+t*w.2.1+v.2.1 = s.2.1+(t*k+l)*d.2.1
    rw [B H,F H]
    ring
  · intro H
    change s.2.2+t*w.2.2+v.2.2 = s.2.2+(t*k+l)*d.2.2
    rw [C H,G H]
    ring

theorem physical_phase_iff {a b c : Glass} {x : BeamState} (h : Hardware a b c x)
    (s w : Motor) (V : Submodule ℝ Motor)
    (covered : a.active → b.active → c.active →
      ∀ u ∈ insert w (V : Set Motor), ∀ v ∈ V, ¬FlatPair a b c u v →
        wedge2 (diffAngles u) (diffAngles v) ≠ 0) :
    interior (rayScreen a b c x '' reducedPhase s w V) = ∅ ↔ projectedLine a b c w V := by
  refine ⟨?_,fun p => physical_thin_of_active_line h.ha h.hb h.hc h.hx
    (projected_active_line s p)⟩
  intro thin u hu v hv
  have incl : phaseStrip s u v ⊆ reducedPhase s w V := by
    rintro _ ⟨t,ht,r,rfl⟩
    rcases mem_insert_iff.mp hu with rfl | hk
    · exact ⟨t,ht,r • v,V.smul_mem r hv,rfl⟩
    · refine ⟨0,⟨le_rfl,zero_le_one⟩,t • u+r • v,
        V.add_mem (V.smul_mem t hk) (V.smul_mem r hv),?_⟩
      rw [zero_smul,add_zero,add_assoc]
  have sub := interior_mono (image_mono (f := rayScreen a b c x) incl)
  exact (physical_strip_iff h s u v (fun A B C => covered A B C u hu v hv)).mp
    (Set.eq_empty_of_subset_empty (sub.trans_eq thin))

theorem physical_phase_two_active {a b c : Glass} {x : BeamState} (h : Hardware a b c x)
    (s w : Motor) (V : Submodule ℝ Motor) (few : ¬(a.active ∧ b.active ∧ c.active)) :
    interior (rayScreen a b c x '' reducedPhase s w V) = ∅ ↔ projectedLine a b c w V :=
  physical_phase_iff h s w V (fun A B C => (few ⟨A,B,C⟩).elim)

end
end PhaseScan

#print axioms PhaseScan.physical_strip_thin
#print axioms PhaseScan.physical_strip_rank
#print axioms PhaseScan.physical_strip_iff
#print axioms PhaseScan.physical_two_active_iff
#print axioms PhaseScan.projected_active_line
#print axioms PhaseScan.physical_phase_iff
#print axioms PhaseScan.physical_phase_two_active
