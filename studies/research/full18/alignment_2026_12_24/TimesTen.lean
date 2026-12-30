import TimesGeneric
import ArbitraryUnbounded

/-! Generic first-nine schedules versus every schedule. The second
conclusion uses the open ambiguity claim for the first nine. -/
noncomputable section
namespace Wedge.Arbitrary
open Set Wedge.AnalyticOptics.Record Wedge.Fold Wedge.Specialization Wedge.GlobalReduction

theorem generic_ten (proof17 : GenericIdentification) :
    ∃ A : Set Times, IsOpen A ∧ Dense A ∧ ∀ τ ∈ A, TenIdentifies τ :=
  ⟨_,generic_schedules.1,generic_schedules.2,fun _ w => unbounded proof17 w⟩

theorem every_ten_of_open_folds (proof17 : GenericIdentification)
    {P : Set Parameters} (idx : ∀ x ∈ P, indicesAtLeastOne x)
    (fold : ∀ τ : Times, Function.Injective τ → Multiple τ P) :
    ∀ τ : Times, Function.Injective τ → TenIdentifies τ :=
  fun τ dist => unbounded_of_multiple proof17 idx (fold τ dist)

#print axioms generic_ten
#print axioms every_ten_of_open_folds
end Wedge.Arbitrary
