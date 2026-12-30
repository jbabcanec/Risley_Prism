import PhysicalFoldTarget

/-! Scalar values, first derivatives and second derivatives,
with the necessary nonvanishing conditions for division. -/
noncomputable section
open Filter Topology
namespace Wedge.Fold.Physical
set_option maxHeartbeats 4000000
set_option maxRecDepth 7000

structure Jet where
  a : ℝ
  d : ℝ
  dd : ℝ

def Jet.fixed (u : ℝ) : Jet := ⟨u,0,0⟩
def Jet.plus (p q : Jet) : Jet := ⟨p.a+q.a,p.d+q.d,p.dd+q.dd⟩
def Jet.minus (p q : Jet) : Jet := ⟨p.a-q.a,p.d-q.d,p.dd-q.dd⟩
def Jet.times (p q : Jet) : Jet :=
  ⟨p.a*q.a,p.d*q.a+p.a*q.d,p.dd*q.a+2*p.d*q.d+p.a*q.dd⟩
def Jet.over (p q : Jet) : Jet :=
  ⟨p.a/q.a,(p.d*q.a-p.a*q.d)/q.a^2,
    ((p.dd*q.a-p.a*q.dd)*q.a-2*(p.d*q.a-p.a*q.d)*q.d)/q.a^3⟩

structure Fits (f : ℝ → ℝ) (p : Jet) : Prop where
  atzero : f 0 = p.a
  near : ∀ᶠ x in 𝓝 (0:ℝ), DifferentiableAt ℝ f x
  first : HasDerivAt f p.d 0
  second : HasDerivAt (deriv f) p.dd 0

namespace Fits
variable {f g : ℝ → ℝ} {p q : Jet}

theorem fixed (c : ℝ) : Fits (fun _ => c) (Jet.fixed c) := by
  refine ⟨rfl,Eventually.of_forall fun _ => differentiableAt_const c,hasDerivAt_const _ _,?_⟩
  simp only [deriv_const',Jet.fixed]
  exact hasDerivAt_const _ _

theorem affine (a b : ℝ) : Fits (fun r => a+r*b) ⟨a,b,0⟩ := by
  have h (x : ℝ) : HasDerivAt (fun r => a+r*b) b x := by
    simpa using ((hasDerivAt_id' x).mul_const b).const_add a
  refine ⟨by simp,Eventually.of_forall fun x => (h x).differentiableAt,h 0,?_⟩
  rw [show deriv (fun r : ℝ => a+r*b) = fun _ => b from funext fun x => (h x).deriv]
  exact hasDerivAt_const _ _

theorem plus (a : Fits f p) (b : Fits g q) :
    Fits (fun x => f x+g x) (p.plus q) := by
  refine ⟨congrArg₂ (·+·) a.atzero b.atzero,?_,a.first.fun_add b.first,?_⟩
  · filter_upwards [a.near,b.near] with x u v
    exact u.add v
  apply (a.second.fun_add b.second).congr_of_eventuallyEq
  filter_upwards [a.near,b.near] with x u v
  exact deriv_fun_add u v

theorem minus (a : Fits f p) (b : Fits g q) :
    Fits (fun x => f x-g x) (p.minus q) := by
  refine ⟨congrArg₂ (·-·) a.atzero b.atzero,?_,a.first.fun_sub b.first,?_⟩
  · filter_upwards [a.near,b.near] with x u v
    exact u.sub v
  apply (a.second.fun_sub b.second).congr_of_eventuallyEq
  filter_upwards [a.near,b.near] with x u v
  exact deriv_fun_sub u v

theorem times (a : Fits f p) (b : Fits g q) :
    Fits (fun x => f x*g x) (p.times q) := by
  refine ⟨congrArg₂ (·*·) a.atzero b.atzero,?_,?_,?_⟩
  · filter_upwards [a.near,b.near] with x u v
    exact u.mul v
  · simpa only [a.atzero,b.atzero,Jet.times] using a.first.fun_mul b.first
  have h := (a.second.fun_mul b.first).fun_add (a.first.fun_mul b.second)
  rw [a.atzero,b.atzero,a.first.deriv,b.first.deriv] at h
  have e : (p.times q).dd = p.dd*q.a + p.d*q.d + (p.d*q.d + p.a*q.dd) := by
    simp only [Jet.times]; ring
  rw [e]
  apply h.congr_of_eventuallyEq
  filter_upwards [a.near,b.near] with x u v
  exact deriv_fun_mul u v

theorem over (a : Fits f p) (b : Fits g q) (n : g 0 ≠ 0) :
    Fits (fun x => f x/g x) (p.over q) := by
  have nz := b.first.continuousAt.eventually_ne n
  refine ⟨congrArg₂ (·/·) a.atzero b.atzero,?_,?_,?_⟩
  · filter_upwards [a.near,b.near,nz] with x u v w
    exact u.div v w
  · have e := a.first.div b.first n
    rw [a.atzero,b.atzero] at e
    exact e
  have h := ((a.second.fun_mul b.first).fun_sub (a.first.fun_mul b.second)).div
    (b.first.fun_pow 2) (pow_ne_zero 2 n)
  simp only [a.atzero,b.atzero,a.first.deriv,b.first.deriv,Nat.cast_ofNat,Nat.reduceSub,pow_one] at h
  have nq : q.a ≠ 0 := b.atzero ▸ n
  have e : (p.over q).dd =
      (((p.dd*q.a+p.d*q.d)-(p.d*q.d+p.a*q.dd))*q.a^2 -
         (p.d*q.a-p.a*q.d)*(2*q.a*q.d))/(q.a^2)^2 := by
    simp only [Jet.over]
    field_simp
    ring
  rw [e]
  apply h.congr_of_eventuallyEq
  filter_upwards [a.near,b.near,nz] with x u v w
  exact (u.hasDerivAt.div v.hasDerivAt w).deriv

#print axioms fixed
#print axioms affine
#print axioms plus
#print axioms minus
#print axioms times
#print axioms over
end Fits
end Wedge.Fold.Physical
