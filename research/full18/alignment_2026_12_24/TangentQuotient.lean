import TangentZorn

/-! Pass from analytic values and their derivatives to fractions.
The denominator has nonzero value at the generic point. -/
noncomputable section
namespace Wedge.Tangent
variable {K : Type} [Field K]
set_option maxHeartbeats 1400000

structure Rule (G : K → K → Prop) : Prop where
  zero : G 0 0
  one : G 1 0
  add : ∀ {x a y b}, G x a → G y b → G (x+y) (a+b)
  neg : ∀ {x a}, G x a → G (-x) (-a)
  mul : ∀ {x a y b}, G x a → G y b → G (x*y) (a*y+x*b)
  unique : ∀ {x a b}, G x a → G x b → a=b

def fractions (G : K → K → Prop) : Set (K × K) :=
  {u | ∃ z w, G z w ∧ z ≠ 0 ∧ G (u.1*z) (u.2*z+u.1*w)}

variable {G : K → K → Prop}

theorem Rule.include_value (g : Rule G) {x a : K} (h : G x a) :
    (x,a) ∈ fractions G := by
  refine ⟨1,0,g.one,one_ne_zero,?_⟩
  simpa only [mul_one,mul_zero,add_zero] using h

theorem Rule.partial_field (g : Rule G) : Partial (fractions G) := by
  refine ⟨g.include_value g.zero,g.include_value g.one,?_,?_,?_,?_,?_⟩
  · rintro x u y v ⟨a,b,ga,na,h⟩ ⟨c,d,gc,nc,k⟩
    refine ⟨a*c,b*c+a*d,g.mul ga gc,mul_ne_zero na nc,?_⟩
    convert g.add (g.mul h gc) (g.mul k ga) using 1 <;> dsimp only <;> ring
  · rintro x u ⟨a,b,ga,na,h⟩
    refine ⟨a,b,ga,na,?_⟩
    convert g.neg h using 1 <;> dsimp only <;> ring
  · rintro x u y v ⟨a,b,ga,na,h⟩ ⟨c,d,gc,nc,k⟩
    refine ⟨a*c,b*c+a*d,g.mul ga gc,mul_ne_zero na nc,?_⟩
    convert g.mul h k using 1 <;> dsimp only <;> ring
  · rintro x u ⟨a,b,ga,na,h⟩ nx
    refine ⟨-u/(x*x),x*a,u*a+x*b,h,mul_ne_zero nx na,?_⟩
    change G (x⁻¹*(x*a)) (-u/(x*x)*(x*a)+x⁻¹*(u*a+x*b))
    convert ga using 1 <;> field_simp
    ring
  · rintro x u v ⟨a,b,ga,na,h⟩ ⟨c,d,gc,nc,k⟩
    have e : x*c*a=x*a*c := by ring
    have f := g.mul k ga
    change G (x*c*a) ((v*c+x*d)*a+x*c*b) at f
    rw [e] at f
    have q : (u*a+x*b)*c+x*a*d = (v*c+x*d)*a+x*c*b := g.unique (g.mul h gc) f
    apply mul_right_cancel₀ (mul_ne_zero na nc)
    calc
      u*(a*c) = (u*a+x*b)*c+x*a*d-(x*b*c+x*a*d) := by ring
      _ = v*(a*c) := by rw [q]; ring

#print axioms Rule.include_value
#print axioms Rule.partial_field
end Wedge.Tangent
