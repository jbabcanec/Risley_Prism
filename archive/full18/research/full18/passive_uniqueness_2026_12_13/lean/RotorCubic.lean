import RotorChart
import RotorAlignment

/-! Independence of the first four powers of the rotor projection.
The proof clears denominators and evaluates at zero. No derivative,
growth assumption, or infinite Fourier expansion is needed. -/
noncomputable section
namespace Wedge.RotorRadical
open Polynomial Wedge.Terminal Wedge.Radicals Wedge.TerminalQuadratic Wedge.StageRecovery
variable {K L : Type} [Field K] [Field L]

private theorem leadingCoeff {A B : K} {m : ℕ} (hm : 0 < m) (hb : B ≠ 0)
    {a b c d : K} {x : RatFunc K} (hx : x = RatFunc.C A * RatFunc.X^m + RatFunc.C B/RatFunc.X^m)
    (eq : RatFunc.C a*x*x*x + RatFunc.C b*x*x + RatFunc.C c*x + RatFunc.C d = 0) :
    a = 0 := by
  let T : K[X] := X^m
  let P : K[X] := C A * T * T + C B
  let f := algebraMap K[X] (RatFunc K)
  have link : f P = x * f T := by
    have nz : (RatFunc.X : RatFunc K)^m ≠ 0 := pow_ne_zero _ RatFunc.X_ne_zero
    simp only [f, P, T, map_add, map_mul, map_pow, RatFunc.algebraMap_C, RatFunc.algebraMap_X,
      hx,add_mul,div_mul_cancel₀ _ nz]
  have clearedEq :
      C a*P*P*P + C b*P*P*T + C c*P*T*T + C d*T*T*T = 0 := by
    apply RatFunc.algebraMap_injective K
    change f _ = f 0
    have const (k : K) : f (C k) = RatFunc.C k := RatFunc.algebraMap_C k
    simp only [map_add,map_mul,map_zero,const,link]
    have rel := congrArg (fun w => w * f T * f T * f T) eq
    grind only
  have t0 : T.eval 0 = 0 := by simp [T,zero_pow hm.ne']
  have p0 : P.eval 0 = B := by simp [P,t0]
  have atZero := congrArg (Polynomial.eval 0) clearedEq
  simp only [eval_add,eval_mul,eval_C,eval_zero,t0,p0,mul_zero,add_zero] at atZero
  have peel {r : K} (h : r*B = 0) := (mul_eq_zero.mp h).resolve_right hb
  exact peel (peel (peel atZero))

theorem cubicLaurent {A B : K} {m : ℕ} (hm : 0 < m) (hb : B ≠ 0)
    {a b c d : K} {x : RatFunc K} (hx : x = RatFunc.C A * RatFunc.X^m + RatFunc.C B/RatFunc.X^m)
    (eq : RatFunc.C a*x*x*x + RatFunc.C b*x*x + RatFunc.C c*x + RatFunc.C d = 0) :
    a = 0 ∧ b = 0 ∧ c = 0 ∧ d = 0 := by
  have ha := leadingCoeff hm hb hx eq
  subst a
  rw [map_zero] at eq
  have h₁ : RatFunc.C b*x*x*x + RatFunc.C c*x*x + RatFunc.C d*x + RatFunc.C 0 = 0 := by
    rw [map_zero]
    grind only
  have hb' := leadingCoeff hm hb hx h₁
  subst b
  rw [map_zero] at eq
  have h₂ : RatFunc.C c*x*x*x + RatFunc.C d*x*x + RatFunc.C 0*x + RatFunc.C 0 = 0 := by
    rw [map_zero]
    grind only
  have hc := leadingCoeff hm hb hx h₂
  subst c
  simp only [map_zero,zero_mul,zero_add] at eq
  exact ⟨rfl,rfl,rfl,RatFunc.C.injective (eq.trans (map_zero _).symm)⟩

/-- The constant field embedded in the common field of germs. -/
def frozenBase (φ : RatFunc K →+* L) : Base L where
  mem x := ∃ c : K, φ (RatFunc.C c) = x
  zero := ⟨0,by rw [map_zero,map_zero]⟩
  one := ⟨1,by rw [map_one,map_one]⟩
  add := by
    rintro _ _ ⟨x,rfl⟩ ⟨y,rfl⟩
    exact ⟨x+y,by rw [map_add,map_add]⟩
  sub := by
    rintro _ _ ⟨x,rfl⟩ ⟨y,rfl⟩
    exact ⟨x-y,by rw [map_sub,map_sub]⟩
  mul := by
    rintro _ _ ⟨x,rfl⟩ ⟨y,rfl⟩
    exact ⟨x*y,by rw [map_mul,map_mul]⟩
  inv := by
    rintro _ ⟨x,rfl⟩ _
    exact ⟨x⁻¹,by rw [map_inv₀,map_inv₀]⟩

theorem frozenEmbedding (φ : RatFunc K →+* L) (x : L) :
    (frozenBase φ).mem x → (rotorBase φ).mem x := by
  rintro ⟨c,h⟩
  exact ⟨RatFunc.C c,h⟩

theorem cubicProjection (φ : RatFunc K →+* L)
    {A B : K} {m : ℕ} (hm : 0 < m) (hb : B ≠ 0) :
    CubicFree (scalars (frozenBase φ)) (φ (RatFunc.C A * RatFunc.X^m + RatFunc.C B/RatFunc.X^m)) := by
  rintro _ _ _ _ ⟨a,rfl⟩ ⟨b,rfl⟩ ⟨c,rfl⟩ ⟨d,rfl⟩ eq
  let x := RatFunc.C A * RatFunc.X^m + RatFunc.C B/RatFunc.X^m
  have h : RatFunc.C a*x*x*x + RatFunc.C b*x*x + RatFunc.C c*x + RatFunc.C d = 0 := by
    apply φ.injective
    simp only [map_add,map_mul,map_zero]
    simpa only [x,map_add,map_mul] using eq
  obtain ⟨ha,hb',hc,hd⟩ := cubicLaurent hm hb (A:=A) rfl h
  simp only [ha,hb',hc,hd,map_zero,and_self]

theorem cubicMode (φ : RatFunc K →+* L) {α β i x y : K} {m : ℕ}
    (hm : 0 < m) (hi : i*i = -1) (ha : α ≠ 0) (hb : β ≠ 0) (nz : x*x+y*y ≠ 0)
    {e h : L × L} (unit : e = (φ (realMode α β m),φ (imagMode α β i m)))
    (frozen : h = (φ (RatFunc.C x),φ (RatFunc.C y))) :
    CubicFree (scalars (frozenBase φ)) (dot e h) := by
  have coeff := (modeCoefficients hi ha hb nz).2
  have projection : dot e h = φ (RatFunc.C (α*(x-i*y))*RatFunc.X^m +
      RatFunc.C (β*(x+i*y))/RatFunc.X^m) := by
    rw [← modeProjection,unit,frozen]
    simp only [dot,map_add,map_mul]
  rw [projection]
  exact cubicProjection φ hm coeff

#print axioms cubicLaurent
#print axioms cubicMode

end Wedge.RotorRadical
