import ArbitraryRecordDimension

/-! The native parameter box in Table 2. Distances are in millimetres,
angles are in radians and rates are signed revolutions per second. -/
noncomputable section
namespace Wedge.Publication
open Set Filter Topology Wedge.Specialization Wedge.Witness Wedge.Graph
open Wedge.Readout Wedge.Identification Wedge.Flow Wedge.Dimension
open Wedge.AnalyticOptics Wedge.AnalyticOptics.Record Wedge.Candidates
open Wedge.Sampling Wedge.Tenth
set_option maxHeartbeats 3000000
set_option maxRecDepth 5000

def box (B : ℝ) : Set Parameters := {x |
  (∀ i, |((unpack x).rotor i).speed| ≤ B) ∧
  (∀ i, 0 ≤ ((unpack x).rotor i).wedge ∧ ((unpack x).rotor i).wedge ≤ Real.pi/10) ∧
  (∀ i, 0 ≤ ((unpack x).rotor i).phase ∧ ((unpack x).rotor i).phase < 2*Real.pi) ∧
  (∀ i, 1 ≤ ((unpack x).rotor i).glass ∧ ((unpack x).rotor i).glass ≤ 9/5) ∧
  (20 ≤ x 12 ∧ x 12 ≤ 200) ∧ (1/2 ≤ x 13 ∧ x 13 ≤ 15) ∧
  |x 14| ≤ 5*Real.pi/36 ∧ |x 15| ≤ 5*Real.pi/36 ∧ |x 16| ≤ 5 ∧ |x 17| ≤ 5}

def table (s : ℝ) := box (7*s/40) ∩ domain (clock s 17)

theorem table_sub {s : ℝ} (hs : 0 < s) : table s ⊆ admissible s := by
  rintro x ⟨⟨sp,tilt,ph,idx,_⟩,dom⟩
  exact ⟨dom,fun i => (sp i).trans_lt (by linarith),tilt,ph,fun i => (idx i).1⟩

def core (s : ℝ) : Set Parameters := {x |
  (∀ i, |((unpack x).rotor i).speed| < 7*s/40) ∧
  (∀ i, 0 < ((unpack x).rotor i).wedge ∧ ((unpack x).rotor i).wedge < Real.pi/10) ∧
  (∀ i, 0 < ((unpack x).rotor i).phase ∧ ((unpack x).rotor i).phase < 2*Real.pi) ∧
  (∀ i, 1 < ((unpack x).rotor i).glass ∧ ((unpack x).rotor i).glass < 9/5) ∧
  (20 < x 12 ∧ x 12 < 200) ∧ (1/2 < x 13 ∧ x 13 < 15) ∧
  |x 14| < 5*Real.pi/36 ∧ |x 15| < 5*Real.pi/36 ∧ |x 16| < 5 ∧ |x 17| < 5}

theorem core_open (s : ℝ) : IsOpen (core s) := by
  unfold core Record.unpack
  simp only [Set.ofPred_and,Set.ofPred_forall]
  repeat' first
    | apply IsOpen.inter
    | apply isOpen_iInter_of_finite; intro i
    | exact isOpen_lt (by fun_prop) (by fun_prop)

theorem core_sub (s : ℝ) : core s ∩ allowedAt s ⊆ table s := by
  rintro x ⟨⟨sp,w,p,n,d,g,a,b,c,e⟩,dom⟩
  exact ⟨⟨fun i => (sp i).le,fun i => ⟨(w i).1.le,(w i).2.le⟩,
    fun i => ⟨(p i).1.le,(p i).2⟩,fun i => ⟨(n i).1.le,(n i).2.le⟩,
    ⟨d.1.le,d.2.le⟩,⟨g.1.le,g.2.le⟩,a.le,b.le,c.le,e.le⟩,dom.1⟩

def examplePath (t : ℝ) : Parameters := fun j =>
  if j.val < 9 then t else if j.val < 12 then 3/2 else
    if j.val = 12 then 80 else if j.val = 13 then 4 else 0

theorem example_allowed (s : ℝ) : examplePath 0 ∈ allowedAt s := by
  rw [allowed_iff]
  have eq : Sampling.scale (20 / s) (examplePath 0) = examplePath 0 := by
    funext j
    by_cases h : j.val < 3
    · simp only [Sampling.scale,if_pos h,examplePath,if_pos (show j.val < 9 by omega),mul_zero]
    · simp only [Sampling.scale,if_neg h]
  rw [eq]
  apply flat_subset (fun {_} => flat_allowed)
  have z : Principal 0 := ⟨by linarith [Real.pi_pos],by linarith [Real.pi_pos]⟩
  refine ⟨?_,?_,by norm_num [examplePath],by norm_num [examplePath],z,z⟩
  · intro i; fin_cases i <;> rfl
  · intro i; fin_cases i <;> change (1:ℝ) < 3/2 <;> norm_num

#print axioms table_sub
#print axioms core_open
#print axioms core_sub
#print axioms example_allowed
end Wedge.Publication
