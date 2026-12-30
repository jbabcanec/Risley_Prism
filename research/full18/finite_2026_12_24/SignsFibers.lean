import SignsCompact
import SignsRivals

/-! A bounded set of regular preimages is finite. Local inversion makes
each coordinate of the rival a locally constant value on the lifted
set. Each of the eighteen coordinate sets is finite by compactness and
real analytic isolation. -/

noncomputable section
namespace Wedge.Local
open Set Filter Topology Wedge.Formula Wedge.Tame
open Wedge.Tenth Wedge.AnalyticOptics Wedge.AnalyticOptics.Record
set_option maxHeartbeats 2200000
set_option maxRecDepth 4000

open Wedge.Publication Wedge.Dimension Wedge.Arbitrary Wedge.Fold Wedge.Specialization

variable {τ : Times} {x y : Parameters} {B : ℝ}

def firstNineFiber (B : ℝ) (τ : Times) (x : Parameters) :=
  {y ∈ box B ∩ domain τ | trace τ y = trace τ x}

theorem rival_local (mem : y ∈ firstNineFiber B τ x)
    (reg : Function.Injective (fderiv ℝ (flattened τ) y)) (i : Fin 18) :
    y i ∈ localValues (rivalCoordinate B τ x i) := by
  obtain ⟨U,op,m,_,inj⟩ := local_inverse (flatAnalytic τ y mem.1.2) reg
    ((finiteChart τ).1.mem_nhds mem.1.2)
  let W := (fun z : Trials => z.2.1) ⁻¹' U
  have openW : IsOpen W := op.preimage (continuous_fst.comp continuous_snd)
  refine ⟨W,openW,⟨(x,y,y i),m,rfl,mem.1.1,mem.1.2,mem.2,rfl⟩,?_⟩
  rintro z ⟨w,e,_,_,s,v⟩
  have same : trace τ z.2.1 = trace τ y := by rw [s,e,mem.2]
  have eq : z.2.1 = y := inj w m (congrArg coord same)
  exact v.trans (congrFun eq i)

theorem bounded_regular_fiber (iso : trialIso)
    (reg : ∀ y ∈ firstNineFiber B τ x, Function.Injective (fderiv ℝ (flattened τ) y)) :
    (firstNineFiber B τ x).Finite := by
  let C (i : Fin 18) := localValues (rivalCoordinate B τ x i)
  have s (i : Fin 18) : (C i).Finite :=
    finite_of_isolates iso (coordinate_bound B τ x i) (coordinate_test B τ x i)
  let : ∀ i, Finite (C i) := fun i => (s i).to_subtype
  let vector : (∀ i, C i) → Parameters := fun u i => (u i).val
  apply (finite_range vector).subset
  intro y m
  exact ⟨fun i => ⟨y i,rival_local m (reg y m) i⟩,rfl⟩

#print axioms rival_local
#print axioms bounded_regular_fiber
end Wedge.Local
