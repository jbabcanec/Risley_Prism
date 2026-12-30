import SignsFractions
import SignsRadical

/-! Every sign test in the original language depends on finitely many
positive sign bits of globally real analytic functions. This includes
the full strict coincidence set. -/

noncomputable section
namespace Wedge.Formula
open Set Wedge.Tame Wedge.Tenth
set_option maxHeartbeats 2400000
set_option maxRecDepth 4000

open Signs

theorem Expr.enlarge {f : Trials → ℝ} (h : Expr f) (R : Family) :
    ∃ S : Family, R.Extends S ∧ S.has f := by
  induction h generalizing R with
  | analytic a => exact ⟨R,fun {_} h => h,R.analytic a⟩
  | const c => exact ⟨R,fun {_} h => h,R.const c⟩
  | add _ _ x y =>
    obtain ⟨S,e,m⟩ := x R
    obtain ⟨T,k,n⟩ := y S
    exact ⟨T,fun {_} h => k (e h),T.add (k m) n⟩
  | sub _ _ x y =>
    obtain ⟨S,e,m⟩ := x R
    obtain ⟨T,k,n⟩ := y S
    exact ⟨T,fun {_} h => k (e h),T.sub (k m) n⟩
  | mul _ _ x y =>
    obtain ⟨S,e,m⟩ := x R
    obtain ⟨T,k,n⟩ := y S
    exact ⟨T,fun {_} h => k (e h),T.mul (k m) n⟩
  | div _ _ x y =>
    obtain ⟨S,e,m⟩ := x R
    obtain ⟨T,k,n⟩ := y S
    obtain ⟨U,l,t⟩ := T.adjoin_div (k m) n
    exact ⟨U,fun {_} h => l (k (e h)),t⟩
  | sqrt _ x =>
    obtain ⟨S,e,m⟩ := x R
    obtain ⟨T,k,n⟩ := S.adjoin_sqrt m
    exact ⟨T,fun {_} h => k (e h),n⟩
  | abs _ x =>
    obtain ⟨S,e,m⟩ := x R
    obtain ⟨T,k,n⟩ := S.adjoin_abs m
    exact ⟨T,fun {_} h => k (e h),n⟩

theorem Expr.common {f g : Trials → ℝ} (h : Expr f) (k : Expr g) :
    ∃ R : Family, R.has f ∧ R.has g := by
  obtain ⟨S,_,m⟩ := h.enlarge Family.base
  obtain ⟨T,e,n⟩ := k.enlarge S
  exact ⟨T,e m,n⟩

theorem Test.known {E : Set Trials} (h : Test E) :
    Known (fun x => x ∈ E) := by
  induction h with
  | lt x y =>
    obtain ⟨R,m,n⟩ := x.common y
    exact R.lt m n
  | le x y =>
    obtain ⟨R,m,n⟩ := x.common y
    exact R.le m n
  | eq x y =>
    obtain ⟨R,m,n⟩ := x.common y
    exact R.eq m n
  | and _ _ p q => exact p.and q
  | neg _ p => exact p.neg
  | @all ι _ P _ p => exact Known.all (A := P) p

theorem Test.signs {E : Set Trials} (h : Test E) :
    ∃ F : Set (Trials → ℝ), F.Finite ∧ (∀ f ∈ F, AnalyticOnNhd ℝ f univ) ∧
      ∀ x y : Trials, (∀ f ∈ F, (0 < f x ↔ 0 < f y)) → (x ∈ E ↔ y ∈ E) :=
  h.known

#print axioms Expr.enlarge
#print axioms Expr.common
#print axioms Test.known
#print axioms Test.signs
end Wedge.Formula
