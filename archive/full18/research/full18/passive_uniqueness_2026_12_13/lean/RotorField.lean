import RotorRadical
import AngularStages

/-! Interface between the Laurent-radicand theorem and a terminal
Snell stage on the common power cover. -/
noncomputable section
namespace Wedge.RotorRadical
open Wedge.Terminal Wedge.Radicals Wedge.LastAxis Wedge.Angular

variable {K L : Type} [Field K] [Field L]

/-- The image of the rational rotor field inside the ambient field. -/
def rotorBase (φ : RatFunc K →+* L) : Base L where
  mem x := ∃ r : RatFunc K, φ r = x
  zero := ⟨0,map_zero _⟩
  one := ⟨1,map_one _⟩
  add := by
    rintro _ _ ⟨x,rfl⟩ ⟨y,rfl⟩
    exact ⟨x+y,map_add _ _ _⟩
  sub := by
    rintro _ _ ⟨x,rfl⟩ ⟨y,rfl⟩
    exact ⟨x-y,map_sub _ _ _⟩
  mul := by
    rintro _ _ ⟨x,rfl⟩ ⟨y,rfl⟩
    exact ⟨x*y,map_mul _ _ _⟩
  inv := by
    rintro _ ⟨x,rfl⟩ _
    exact ⟨x⁻¹,map_inv₀ _ _⟩

variable [CharZero K] [IsAlgClosed K]

/-- N denotes squared glass index, J the constant D(N−1). The two
nonzero Laurent coefficients can always be interchanged if the rotor
power is negative, so m is its positive magnitude. -/
theorem exitOutside {a : Stage L} {N E : L} (roots : SnellRoots a N E)
    (φ : RatFunc K →+* L) {m : ℕ} {A B H J : K} (hm : 0 < m)
    (ha : A ≠ 0) (hb : B ≠ 0) (hh : H ≠ 0) (hj : J ≠ 0)
    (axial : a.H = φ (RatFunc.C H)) (contrast : a.D*(N-1) = φ (RatFunc.C J))
    (projection : dot a.u a.q = φ (RatFunc.C A*RatFunc.X^m +
      RatFunc.C B/RatFunc.X^m)) :
    ¬ (rotorBase φ).mem E := by
  rintro ⟨r,hr⟩
  obtain ⟨d,hd⟩ := IsAlgClosed.exists_pow_nat_eq J (n:=2) (by decide)
  rw [pow_two] at hd
  have nd : d ≠ 0 := by
    intro e
    rw [e,zero_mul] at hd
    exact hj hd.symm
  apply nonsquare (A:=A) (B:=B) (H:=H) hm ha hb hh nd r
  apply φ.injective
  rw [map_mul, hr, roots.exitRoot, Stage.P, axial,projection,contrast]
  rw [radicand, ← map_mul (RatFunc.C : K →+* RatFunc K) d d, hd]
  simp only [map_sub,map_add,map_mul,pow_two]
  ring

/-- Discharges the irrationality field of ExitSlice directly, without
any hypothesis about a valuation, order, or automorphism. -/
theorem exitSlice {a : Stage L} {N E : L} (roots : SnellRoots a N E)
    (φ : RatFunc K →+* L) {m : ℕ} {A B H J : K} (hm : 0 < m)
    (ha : A ≠ 0) (hb : B ≠ 0) (hh : H ≠ 0) (hj : J ≠ 0)
    (axial : a.H = φ (RatFunc.C H)) (contrast : a.D*(N-1) = φ (RatFunc.C J))
    (projection : dot a.u a.q = φ (RatFunc.C A*RatFunc.X^m +
      RatFunc.C B/RatFunc.X^m))
    (hq : (rotorBase φ).vec a.q) (hu : (rotorBase φ).vec a.u) (dn : a.D ≠ 0) :
    ExitSlice a (rotorBase φ) := by
  have h : a.P - a.D*(a.H-a.Z) = E := by
    rw [roots.axial]
    have h := div_mul_cancel₀ (a.P-E) dn
    grind only
  refine ⟨hq,hu,⟨RatFunc.C H,axial.symm⟩,?_⟩
  rw [h]
  exact exitOutside roots φ hm ha hb hh hj axial contrast projection

#print axioms exitOutside
#print axioms exitSlice

end Wedge.RotorRadical
