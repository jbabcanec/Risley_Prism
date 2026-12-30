import TimesTameTable
import ArbitraryRivalDimension

/-! Interior and boundary of the physical parameter box. A finite
union of affine hyperplanes covers all faces, including unit indices. -/
noncomputable section
namespace Wedge.Tame
open Set Filter Topology TopologicalSpace Wedge.AnalyticOptics Wedge.AnalyticOptics.Record
open Wedge.Tenth Wedge.Arbitrary Wedge.Fold Wedge.GlobalReduction
set_option maxHeartbeats 2200000
set_option maxRecDepth 5000
variable {τ : Times} {P : Set Parameters}

open Wedge.Publication Wedge.Dimension Wedge.Specialization
variable {B : ℝ} {I : Set ℝ} {t : ℝ}

def endpoints (B : ℝ) : Finset ℝ :=
  {B,0,1,Real.pi/10,9/5,20,200,1/2,15,5*Real.pi/36,5}

def faces (B : ℝ) : Set Parameters :=
  ⋃ c : ↥(endpoints B), ⋃ i : Fin 18,
    {x : Parameters | x i = c.val} ∪ {x : Parameters | x i = -c.val}

theorem faces_dimension (B : ℝ) : dimH (faces B) ≤ 17 := by
  unfold faces
  rw [dimH_iUnion]
  apply iSup_le; intro c
  rw [dimH_iUnion]
  apply iSup_le; intro i
  rw [dimH_union]
  exact max_le (plane i _) (plane i _)

theorem off_faces {x : Parameters} (h : x ∈ box B) (out : x ∉ faces B) :
    x ∈ interior (box B) ∧ ∀ i, 1 < ((unpack x).rotor i).glass := by
  have ne (i : Fin 18) (c : ℝ) (hc : c ∈ endpoints B) :
      x i ≠ c ∧ x i ≠ -c := by
    constructor
    · exact fun eq => out (mem_iUnion.mpr ⟨⟨c,hc⟩,mem_iUnion.mpr ⟨i,Or.inl eq⟩⟩)
    exact fun eq => out (mem_iUnion.mpr ⟨⟨c,hc⟩,mem_iUnion.mpr ⟨i,Or.inr eq⟩⟩)
  have lo (i : Fin 18) (c : ℝ) (hc : c ∈ endpoints B) (k : c ≤ x i) :=
    lt_of_le_of_ne k (ne i c hc).1.symm
  have hi (i : Fin 18) (c : ℝ) (hc : c ∈ endpoints B) (k : x i ≤ c) :=
    lt_of_le_of_ne k (ne i c hc).1
  have ab (i : Fin 18) (c : ℝ) (hc : c ∈ endpoints B) (k : |x i| ≤ c) : |x i| < c := by
    rw [abs_lt]
    exact ⟨lt_of_le_of_ne (abs_le.mp k).1 (ne i c hc).2.symm,hi i c hc (abs_le.mp k).2⟩
  let r (i : Fin 3) := Fin.castLE (by decide : 3 ≤ 18) i
  obtain ⟨s,w,p,g,d,k,a,b,e,f⟩ := h
  have idx : ∀ i, 1 < ((unpack x).rotor i).glass :=
    fun i => lo (r i + 9) 1 (by simp [endpoints]) (g i).1
  let u := 40 * B / 7
  have eq : 7*u/40 = B := by unfold u; ring
  have sub : core u ⊆ box B := by
    rintro y ⟨sy,wy,py,gy,dy,ky,ay,by',ey,fy⟩
    rw [eq] at sy
    exact ⟨fun i => (sy i).le,fun i => ⟨(wy i).1.le,(wy i).2.le⟩,
      fun i => ⟨(py i).1.le,(py i).2⟩,fun i => ⟨(gy i).1.le,(gy i).2.le⟩,
      ⟨dy.1.le,dy.2.le⟩,⟨ky.1.le,ky.2.le⟩,ay.le,by'.le,ey.le,fy.le⟩
  refine ⟨interior_maximal sub (core_open u) ?_,idx⟩
  unfold core
  simp only [Set.mem_ofPred_eq,eq]
  exact ⟨fun i => ab (r i) B (by simp [endpoints]) (s i),
    fun i => ⟨lo (r i + 3) 0 (by simp [endpoints]) (w i).1,
      hi (r i + 3) (Real.pi/10) (by simp [endpoints]) (w i).2⟩,
    fun i => ⟨lo (r i + 6) 0 (by simp [endpoints]) (p i).1,(p i).2⟩,
    fun i => ⟨idx i,hi (r i + 9) (9/5) (by simp [endpoints]) (g i).2⟩,
    ⟨lo 12 20 (by simp [endpoints]) d.1,hi 12 200 (by simp [endpoints]) d.2⟩,
    ⟨lo 13 (1/2) (by simp [endpoints]) k.1,hi 13 15 (by simp [endpoints]) k.2⟩,
    ab 14 (5*Real.pi/36) (by simp [endpoints]) a,ab 15 (5*Real.pi/36) (by simp [endpoints]) b,
    ab 16 5 (by simp [endpoints]) e,ab 17 5 (by simp [endpoints]) f⟩

#print axioms faces_dimension
#print axioms off_faces
end Wedge.Tame
