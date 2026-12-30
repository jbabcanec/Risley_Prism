import SignsFamily

/-! Positive denominators preserve sign. Total division at zero is
obtained by choosing a denominator equal to one on the zero set. -/

noncomputable section
namespace Wedge.Formula
open Set Wedge.Tame Wedge.Tenth
set_option maxHeartbeats 2400000
set_option maxRecDepth 4000

namespace Signs

namespace Family

variable (R : Family) {f g : Scalar}

def fractions : Family where
  has f := ∃ a b, R.has a ∧ R.has b ∧ (∀ z, 0 < b z) ∧ ∀ z, f z = a z / b z
  analytic {f} h := ⟨f,_,R.analytic h,R.const 1,fun _ => one_pos,fun _ => (div_one _).symm⟩
  add := by
    rintro f g ⟨a,b,ha,hb,bp,p⟩ ⟨c,d,hc,hd,dp,q⟩
    refine ⟨_,_,R.add (R.mul ha hd) (R.mul hb hc),R.mul hb hd,
      fun z => mul_pos (bp z) (dp z),fun z => ?_⟩
    simp only [p z,q z]
    have nb := (bp z).ne'
    have nd := (dp z).ne'
    field_simp
  sub := by
    rintro f g ⟨a,b,ha,hb,bp,p⟩ ⟨c,d,hc,hd,dp,q⟩
    refine ⟨_,_,R.sub (R.mul ha hd) (R.mul hb hc),R.mul hb hd,
      fun z => mul_pos (bp z) (dp z),fun z => ?_⟩
    simp only [p z,q z]
    have nb := (bp z).ne'
    have nd := (dp z).ne'
    field_simp
  mul := by
    rintro f g ⟨a,b,ha,hb,bp,p⟩ ⟨c,d,hc,hd,dp,q⟩
    refine ⟨_,_,R.mul ha hc,R.mul hb hd,fun z => mul_pos (bp z) (dp z),fun z => ?_⟩
    simp only [p z,q z,div_mul_div_comm]
  pos := by
    rintro f ⟨a,b,ha,hb,bp,p⟩
    apply (R.pos ha).change
    intro z
    simp only [p z,lt_div_iff₀ (bp z),zero_mul]

theorem fractions_extends : R.Extends R.fractions :=
  fun {f} h => ⟨f,_,h,R.const 1,fun _ => one_pos,fun _ => (div_one _).symm⟩

theorem adjoin_div (hf : R.has f) (hg : R.has g) :
    ∃ S : Family, R.Extends S ∧ S.has (fun z => f z / g z) := by
  have splitAt := R.eq hg (R.const 0)
  let U := R.split splitAt
  have inc : R.Extends U := R.split_extends splitAt
  let d (z : Trials) := if g z = 0 then (1 : ℝ) else g z * g z
  have mem : U.has d := ⟨_,_,R.const 1,R.mul hg hg,fun _ => rfl⟩
  refine ⟨U.fractions,fun {_} h => U.fractions_extends (inc h),
    _,_,inc (R.mul hf hg),mem,?_,?_⟩
  · intro z
    unfold d
    split
    · exact one_pos
    · exact mul_self_pos.mpr (by assumption)
  intro z
  unfold d
  split
  · rename_i h
    simp [h]
  · rename_i h
    exact (mul_div_mul_right (f z) (g z) h).symm

#print axioms fractions
#print axioms fractions_extends
#print axioms adjoin_div
end Family
end Signs
end Wedge.Formula
