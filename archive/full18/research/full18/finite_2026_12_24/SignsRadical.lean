import SignsFamily

/-! A square root of a nonnegative member yields a quadratic extension.
The sign of every member is determined by signs in the original family. -/

noncomputable section
namespace Wedge.Formula
open Set Wedge.Tame Wedge.Tenth
set_option maxHeartbeats 2400000
set_option maxRecDepth 4000

namespace Signs

theorem radical_sign (a b u : ℝ) (p : 0 ≤ u) :
    (0 < a ∧ (0 ≤ b ∨ b*b*u < a*a)) ∨ (0 ≤ b ∧ a*a < b*b*u) ↔
    0 < a + b * Real.sqrt u := by
  let y := b * Real.sqrt u
  have sq : b*b*u = y*y := by
    calc
      _ = b*b*(Real.sqrt u)^2 := by rw [Real.sq_sqrt p]
      _ = _ := by unfold y; ring
  rw [sq]
  change _ ↔ 0 < a + y
  by_cases hb : 0 ≤ b
  · have hy : 0 ≤ y := mul_nonneg hb (Real.sqrt_nonneg _)
    simp only [hb, true_or, and_true, true_and]
    constructor
    · rintro (h|h)
      · exact add_pos_of_pos_of_nonneg h hy
      by_contra! e
      nlinarith only [mul_nonpos_of_nonneg_of_nonpos (show 0 ≤ y-a by linarith only [hy,e]) e,h]
    · intro h
      rcases lt_or_ge 0 a with h'|h'
      · exact Or.inl h'
      right
      nlinarith only [mul_pos h (show 0 < y-a by linarith only [h,h'])]
  have hy : y ≤ 0 := mul_nonpos_of_nonpos_of_nonneg (le_of_not_ge hb) (Real.sqrt_nonneg _)
  simp only [hb, false_or, false_and, or_false]
  constructor
  · rintro ⟨ha,h⟩
    by_contra! e
    nlinarith only [mul_nonpos_of_nonpos_of_nonneg e (show 0 ≤ a-y by linarith only [ha,hy]),h]
  · intro h
    exact ⟨by linarith only [hy,h],
      by nlinarith only [mul_pos h (show 0 < a-y by linarith only [h,hy])]⟩

namespace Family

variable (R : Family) {u : Scalar}

def quadratic (m : R.has u) (p : ∀ z, 0 ≤ u z) : Family where
  has f := ∃ a b, R.has a ∧ R.has b ∧ ∀ z, f z = a z + b z * Real.sqrt (u z)
  analytic {f} h := ⟨f,_,R.analytic h,R.const 0,fun z => by simp⟩
  add := by
    rintro f g ⟨a,b,ha,hb,h⟩ ⟨c,d,hc,hd,k⟩
    refine ⟨_,_,R.add ha hc,R.add hb hd,fun z => ?_⟩
    simp only [h z,k z]
    ring
  sub := by
    rintro f g ⟨a,b,ha,hb,h⟩ ⟨c,d,hc,hd,k⟩
    refine ⟨_,_,R.sub ha hc,R.sub hb hd,fun z => ?_⟩
    simp only [h z,k z]
    ring
  mul := by
    rintro f g ⟨a,b,ha,hb,h⟩ ⟨c,d,hc,hd,k⟩
    refine ⟨_,_,R.add (R.mul ha hc) (R.mul (R.mul hb hd) m),
      R.add (R.mul ha hd) (R.mul hb hc),fun z => ?_⟩
    simp only [h z,k z]
    ring_nf
    rw [Real.sq_sqrt (p z)]
    ring
  pos := by
    rintro f ⟨a,b,ha,hb,h⟩
    have x := R.mul ha ha
    have y := R.mul (R.mul hb hb) m
    have g := R.le (R.const 0) hb
    apply (((R.pos ha).and (g.or (R.lt y x))).or (g.and (R.lt x y))).change
    intro z
    rw [h z]
    exact radical_sign (a z) (b z) (u z) (p z)

theorem quadratic_extends (m : R.has u) (p : ∀ z, 0 ≤ u z) :
    R.Extends (R.quadratic m p) :=
  fun {f} h => ⟨f,_,h,R.const 0,fun _ => by simp⟩

theorem adjoin_sqrt (m : R.has u) :
    ∃ S : Family, R.Extends S ∧ S.has (fun z => Real.sqrt (u z)) := by
  have splitAt := R.le (R.const 0) m
  let U := R.split splitAt
  have inc : R.Extends U := R.split_extends splitAt
  let v (z : Trials) := if 0 ≤ u z then u z else 0
  have mem : U.has v := ⟨_,_,m,R.const 0,fun _ => rfl⟩
  have p (z : Trials) : 0 ≤ v z := by
    unfold v
    split
    · assumption
    · exact le_rfl
  refine ⟨U.quadratic mem p,fun {_} h => U.quadratic_extends mem p (inc h),
    _,_,U.const 0,U.const 1,?_⟩
  intro z
  by_cases e : 0 ≤ u z
  · simp [v,e]
  · simp [v,e,Real.sqrt_eq_zero_of_nonpos (le_of_not_ge e)]

theorem adjoin_abs (m : R.has u) :
    ∃ S : Family, R.Extends S ∧ S.has (fun z => |u z|) := by
  have splitAt := R.le (R.const 0) m
  refine ⟨R.split splitAt,R.split_extends splitAt,_,_,m,R.sub (R.const 0) m,?_⟩
  intro z
  by_cases e : 0 ≤ u z
  · simp [e,abs_of_nonneg e]
  · simp [e,abs_of_nonpos (le_of_not_ge e)]

#print axioms radical_sign
#print axioms quadratic
#print axioms quadratic_extends
#print axioms adjoin_sqrt
#print axioms adjoin_abs
end Family
end Signs
end Wedge.Formula
