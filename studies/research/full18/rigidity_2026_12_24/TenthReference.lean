import TenthUniform
import GlobalReduction
import FiniteCandidates

/-! Connect the native reference-clock implication to any freely designed
tenth reading. The conclusion is genericity in the sense of Baire category
on the specified scanner prior. -/
noncomputable section
open Set
namespace Wedge.Tenth
open Wedge.AnalyticOptics Wedge.AnalyticOptics.Record Wedge.Sampling
open Wedge.GlobalReduction Wedge.Specialization Wedge.Candidates
open Wedge.Readout Wedge.Identification Wedge.Readout.RealClock
set_option maxHeartbeats 1500000

theorem edge {G : Set Parameters} (op : IsOpen G) :
    IsMeagre (closure G ∩ Gᶜ) := by
  apply small_closed (isClosed_closure.inter op.isClosed_compl)
  apply Set.eq_empty_iff_forall_notMem.mpr
  intro x hx
  obtain ⟨y,hy,h⟩ := mem_closure_iff.mp (interior_subset hx).1 _ isOpen_interior hx
  exact (interior_subset hy).2 h

def rescale (n : ℕ) (hn : 0 < (n : ℝ)) : Parameters ≃ₜ Parameters where
  toFun := Sampling.scale (20 / (n : ℝ))
  invFun := Sampling.scale ((n : ℝ) / 20)
  left_inv := undo hn
  right_inv := undo' hn
  continuous_toFun := scale_continuous _
  continuous_invFun := scale_continuous _

theorem smallRescaled {A : Set Parameters} (h : IsMeagre A)
    {n : ℕ} (hn : 0 < (n : ℝ)) : IsMeagre (rescale n hn ⁻¹' A) := by
  let e := rescale n hn
  obtain ⟨U,sub,g,d⟩ := mem_residual.mp h
  exact mem_residual.mpr ⟨e ⁻¹' U,fun _ p => sub p,g.preimage e.continuous,
    d.preimage e.isOpenMap⟩

/-- The distinction between the generating scanner and the competitor
is preserved. Only the generator needs to avoid the meagre set. -/
structure ClockPrior (P : Set Parameters) (n : ℕ) (hn : 0 < (n : ℝ)) : Prop where
  admitted : ∀ x ∈ P, x ∈ domain (tick 0 n) →
    let z := rescale n hn x
    indicesAtLeastOne z ∧ Admitted december (scanner.native z) (scanner.beam z)
  physical : ∃ E : Set Parameters, IsMeagre E ∧ ∀ x ∈ P, x ∉ E →
    x ∈ domain (tick 0 n) →
    let z := rescale n hn x
    z ∈ Wedge.Witness.allowed ∧ Physical december (scanner.native z) (scanner.beam z)

theorem referenceGrid (proof17 : GenericIdentification) {P : Set Parameters}
    {n : ℕ} {hn : 0 < (n : ℝ)} (prior : ClockPrior P n hn) :
    IsMeagre (gridExceptions P 0 n) := by
  obtain ⟨q,op,dense,identify⟩ := proof17
  obtain ⟨E,small,gen⟩ := prior.physical
  have eq : tick 0 n = Sampling.clock n 17 := by
    funext i
    simp only [tick,Rat.cast_zero,zero_add,Sampling.clock]
  apply (small.union (smallRescaled (edge op) hn)).mono
  rintro x ⟨hx,dx,y,hy,dy,d,same⟩
  by_cases h : x ∈ E
  · exact Or.inl h
  right
  obtain ⟨u,phys⟩ := gen x hx h dx
  obtain ⟨one,adm⟩ := prior.admitted y hy dy
  refine ⟨dense u,?_⟩
  intro hx'
  apply d
  apply (rescale n hn).injective
  rw [eq] at dy same
  refine identify _ hx' _ ((Sampling.domain_eq n y 17).mpr dy) one phys adm ?_
  change trace (clock20 17) (Sampling.scale (20 / (n : ℝ)) x) =
    trace (clock20 17) (Sampling.scale (20 / (n : ℝ)) y)
  rw [Sampling.trace_eq,Sampling.trace_eq]
  exact same

#print axioms edge
#print axioms smallRescaled
#print axioms referenceGrid
end Wedge.Tenth
