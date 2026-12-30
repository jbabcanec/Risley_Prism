import TimesTen

/-! A single exceptional set for regularity of every nine-sample
competitor and for separation on every common interval. -/
noncomputable section
namespace Wedge.Tame
open Set Filter Topology TopologicalSpace Wedge.AnalyticOptics Wedge.AnalyticOptics.Record
open Wedge.Tenth Wedge.Arbitrary Wedge.Fold Wedge.GlobalReduction
set_option maxHeartbeats 2200000
set_option maxRecDepth 5000
variable {τ : Times} {P : Set Parameters}

def suitable (τ : Times) (x : Parameters) : Prop :=
  ∀ y ∈ rivals unrestricted τ x,
    Function.Injective (fderiv ℝ (flattened τ) y) ∧ interior (matchAt x y) = ∅

theorem exceptional (proof17 : GenericIdentification) (w : RankWitness τ) :
    IsMeagre {x | ¬ suitable τ x} := by
  let N (m : ℕ) := {n : ℕ // 0 < (n:ℝ) ∧ 6*(m:ℝ) < n}
  let D (m : ℕ) := ⋃ q : ℚ, ⋃ n : N m, gridExceptions (bounded m) q n.val
  have thin (m : ℕ) : IsMeagre (D m) :=
    isMeagre_iUnion fun _ => isMeagre_iUnion fun n =>
      transferGrid proof17 (fun _ h => h) (bounded_phases m)
        (gridGuide (bounded_rates m) n.val n.property.1 n.property.2)
  let F := flattened τ
  let G := regular F (openNine τ)
  obtain ⟨op,dense⟩ := regular_nine w
  have off : IsMeagre (G ∩ F ⁻¹' criticalRecords F (domain τ)) :=
    thin_regular_preimage (fun z hz => flatAnalytic τ z hz.1.1) op (fun _ hz => hz.2)
      (critical_cover (flatAnalytic τ) (finiteChart τ).1)
      (critical_empty (flatAnalytic τ) (finiteChart τ).1)
  apply (thinPlanes.union ((edge op).union (off.union (isMeagre_iUnion thin)))).mono
  intro x bad
  by_contra clear
  apply bad
  intro y hy
  have idx (i : Fin 3) : 1 < ((unpack x).rotor i).glass :=
    lt_of_le_of_ne (hy.1.2.1 i) (fun e => clear (Or.inl (Or.inr (mem_iUnion.mpr ⟨i,e.symm⟩))))
  have gx : x ∈ G := Classical.byContradiction fun nb =>
    clear (Or.inr (Or.inl ⟨dense ⟨hy.2.2.2.1,idx⟩,nb⟩))
  constructor
  · by_contra ne
    have eq : F y = F x := congrArg coord hy.2.2.2.2.2.symm
    exact clear (Or.inr (Or.inr (Or.inl ⟨gx,y,⟨hy.2.2.2.2.1,ne⟩,eq⟩)))
  by_contra nonempty
  obtain ⟨m,bx,by'⟩ := together hy.1 hy.2.1
  obtain ⟨q,n,pos,sn,incl⟩ := embedGrid (6*(m:ℝ)) isOpen_interior
    (nonempty_iff_ne_empty.mpr nonempty)
  apply clear
  refine Or.inr (Or.inr (Or.inr (mem_iUnion.mpr
    ⟨m,mem_iUnion.mpr ⟨q,mem_iUnion.mpr ⟨⟨n,pos,sn⟩,?_⟩⟩⟩)))
  apply gridSubset (bounded m) τ q n
  exact ⟨y,⟨bx,by',hy.2.2⟩,fun k => interior_subset (incl k)⟩

theorem regular_domain (τ : Times) : IsOpen (regular (flattened τ) (domain τ)) := by
  let F := flattened τ
  let D := domain τ
  have eq : regular F D = D ∩ (fun x => (jac F x).det) ⁻¹' ({0} : Set ℝ)ᶜ := by
    ext x
    change (_ ∧ Function.Injective (fderiv ℝ F x)) ↔ (_ ∧ (jac F x).det ≠ 0)
    rw [← jac_mulVec,Matrix.mulVec_injective_iff_isUnit,Matrix.isUnit_iff_isUnit_det,
      isUnit_iff_ne_zero]
  rw [eq]
  exact ContinuousOn.isOpen_inter_preimage (fun x hx =>
    (jac_cont (flatAnalytic τ) x hx).continuousWithinAt) (finiteChart τ).1
    isClosed_singleton.isOpen_compl

#print axioms exceptional
#print axioms regular_domain
end Wedge.Tame
