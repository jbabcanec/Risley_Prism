import Mathlib.Algebra.Polynomial.Derivative
import Mathlib.FieldTheory.IsAlgClosed.Basic
import Mathlib.FieldTheory.RatFunc.AsPolynomial
import Mathlib.Tactic.Ring
open Polynomial

/-! A moving terminal rotor over a fixed incident state.
Let z be the common power-cover parameter and m > 0. Write the projection
of the rotating slope on the incoming momentum as A z^m + B z^(-m).
The two levels H ± d correspond to d² = D(n²−1). Multiplication by
z^(2m) clears the Laurent denominator without changing square class. -/
noncomputable section
namespace Wedge.RotorRadical

variable {K : Type} [Field K]

/-- The cleared equation for one of the two levels. -/
def level (A B L : K) (m : ℕ) : K[X] :=
  C A * X^m * X^m - C L * X^m + C B

theorem evalLevel (A B L z : K) (m : ℕ) :
    (level A B L m).eval z = A*z^m*z^m - L*z^m + B := by
  simp [level]

theorem evalDerivative (A B L z : K) (m : ℕ) :
    (derivative (level A B L m)).eval z =
      (2*A*z^m-L) * ((m:K) * z^(m-1)) := by
  simp only [level, map_add, map_sub, derivative_mul, derivative_C, derivative_X_pow,
    eval_mul, eval_C, eval_pow, eval_X, eval_add, eval_sub, eval_zero]
  ring

theorem simpleNotSquare {P : K[X]} {z : K} (root : P.eval z = 0)
    (simple : (derivative P).eval z ≠ 0) {p q : K[X]} (nq : q ≠ 0) :
    p*p ≠ P*(q*q) := by
  have np : P ≠ 0 := by
    intro h
    apply simple
    rw [h, map_zero, eval_zero]
  have mult : rootMultiplicity z P = 1 := by
    have pos : 0 < rootMultiplicity z P := (rootMultiplicity_pos np).mpr root
    have upper : ¬ 1 < rootMultiplicity z P := by
      intro h
      exact simple ((one_lt_rootMultiplicity_iff_isRoot np).mp h).2
    omega
  intro eq
  have qq := mul_ne_zero nq nq
  have total := mul_ne_zero np qq
  have pp : p*p ≠ 0 := eq ▸ total
  have ord := congrArg (rootMultiplicity z) eq
  rw [rootMultiplicity_mul pp,rootMultiplicity_mul total,rootMultiplicity_mul qq,mult] at ord
  omega

variable [CharZero K] [IsAlgClosed K]

/-- Construct a nonzero simple root of the level polynomial after an
arbitrary nonconstant power cover. -/
theorem simpleLevel {A B L : K} {m : ℕ} (hm : 0 < m) (ha : A ≠ 0) (hb : B ≠ 0)
    (disc : L*L - 4*A*B ≠ 0) :
    ∃ z : K, z ≠ 0 ∧ (level A B L m).eval z = 0 ∧
      (derivative (level A B L m)).eval z ≠ 0 := by
  obtain ⟨y,hy⟩ := IsAlgClosed.exists_pow_nat_eq (L*L-4*A*B) (n:=2) (by decide)
  rw [pow_two] at hy
  let x := (L+y)/(2*A)
  have hx : x*(2*A) = L+y := div_mul_cancel₀ _ (mul_ne_zero two_ne_zero ha)
  have eq : A*x*x-L*x+B=0 := by
    have h : 4*A*(A*x*x-L*x+B)=0 := by grind only
    exact (mul_eq_zero.mp h).resolve_left (mul_ne_zero (by norm_num) ha)
  have nx : x ≠ 0 := by intro h; apply hb; grind only
  have nl : 2*A*x-L ≠ 0 := by intro h; apply disc; grind only
  obtain ⟨z,hz⟩ := IsAlgClosed.exists_pow_nat_eq x hm
  have nz : z ≠ 0 := by
    intro h
    exact nx (hz.symm.trans (by rw [h,zero_pow hm.ne']))
  refine ⟨z,nz,by rw [evalLevel,hz]; exact eq,?_⟩
  rw [evalDerivative,hz]
  exact mul_ne_zero nl (mul_ne_zero (Nat.cast_ne_zero.mpr hm.ne') (pow_ne_zero _ nz))

/-- Cleared terminal radicand. -/
def cleared (A B H d : K) (m : ℕ) : K[X] :=
  level A B (H-d) m * level A B (H+d) m

/-- A simple root from the minus branch cannot belong to the plus
branch. Only one nondegenerate discriminant is necessary. -/
theorem simpleCleared {A B H d : K} {m : ℕ} (hm : 0 < m)
    (ha : A ≠ 0) (hb : B ≠ 0) (hd : d ≠ 0)
    (disc : (H-d)*(H-d)-4*A*B ≠ 0) :
    ∃ z : K, z ≠ 0 ∧ (cleared A B H d m).eval z = 0 ∧
      (derivative (cleared A B H d m)).eval z ≠ 0 := by
  obtain ⟨z,nz,hz,dz⟩ := simpleLevel hm ha hb disc
  have plus : (level A B (H+d) m).eval z ≠ 0 := by
    intro hp
    rw [evalLevel] at hp hz
    have t : 2*d*z^m = 0 := by grind only
    exact (mul_ne_zero (mul_ne_zero two_ne_zero hd) (pow_ne_zero m nz)) t
  refine ⟨z,nz,by rw [cleared, eval_mul,hz,zero_mul],?_⟩
  rw [cleared, derivative_mul, eval_add, eval_mul, eval_mul, hz, zero_mul, add_zero]
  exact mul_ne_zero dz plus

/-- The exact Laurent expression after undoing the denominator. -/
def radicand (A B H d : K) (m : ℕ) : RatFunc K :=
  (RatFunc.C H - RatFunc.C A*RatFunc.X^m - RatFunc.C B / RatFunc.X^m)^2 -
    RatFunc.C d * RatFunc.C d

omit [IsAlgClosed K] in
theorem clearFormula (A B H d : K) (m : ℕ) :
    algebraMap K[X] (RatFunc K) (cleared A B H d m) =
      radicand A B H d m * (RatFunc.X^m*RatFunc.X^m) := by
  simp only [cleared,level,radicand,map_mul,map_add,map_sub,map_pow,
    RatFunc.algebraMap_C,RatFunc.algebraMap_X]
  have hx : (RatFunc.X : RatFunc K)^m ≠ 0 := pow_ne_zero _ RatFunc.X_ne_zero
  have b : (RatFunc.C B / RatFunc.X^m)*RatFunc.X^m = RatFunc.C B := div_mul_cancel₀ _ hx
  generalize (RatFunc.X : RatFunc K)^m = x at *
  rw [pow_two]
  grind only

theorem noRationalSquare {A B H d : K} {m : ℕ} (hm : 0 < m)
    (ha : A ≠ 0) (hb : B ≠ 0) (hd : d ≠ 0)
    (disc : (H-d)*(H-d)-4*A*B ≠ 0) :
    ∀ r : RatFunc K, r*r ≠ radicand A B H d m := by
  intro r hr
  obtain ⟨z,_,zero,simple⟩ := simpleCleared hm ha hb hd disc
  let y := r * RatFunc.X^m
  have sq : y*y = algebraMap K[X] (RatFunc K) (cleared A B H d m) := by
    rw [clearFormula,← hr]
    unfold y
    ring
  have den : algebraMap K[X] (RatFunc K) y.denom ≠ 0 :=
    fun eq => y.denom_ne_zero (RatFunc.algebraMap_injective K (eq.trans (map_zero _).symm))
  have num : algebraMap K[X] (RatFunc K) y.num =
      y * algebraMap K[X] (RatFunc K) y.denom :=
    (div_eq_iff den).mp y.num_div_denom
  apply simpleNotSquare zero simple (p := y.num) y.denom_ne_zero
  apply RatFunc.algebraMap_injective K
  rw [map_mul,map_mul,map_mul,num,← sq]
  ring

#print axioms simpleLevel
#print axioms simpleCleared
#print axioms noRationalSquare

/-- At least one of the two branch discriminants is nonzero when H and
d are nonzero. Hence a single simple zero always survives the power
cover, even when one branch has a double zero. -/
theorem nonsquare {A B H d : K} {m : ℕ} (hm : 0 < m)
    (ha : A ≠ 0) (hb : B ≠ 0) (hh : H ≠ 0) (hd : d ≠ 0) :
    ∀ r : RatFunc K, r*r ≠ radicand A B H d m := by
  by_cases hp : (H-d)*(H-d)-4*A*B ≠ 0
  · exact noRationalSquare hm ha hb hd hp
  have hn : (H-(-d))*(H-(-d))-4*A*B ≠ 0 := by
    intro h
    have z : 4*H*d=0 := by grind only
    exact (mul_ne_zero (mul_ne_zero (by norm_num) hh) hd) z
  have eq : radicand A B H d m = radicand A B H (-d) m := by
    simp [radicand]
  rw [eq]
  exact noRationalSquare hm ha hb (neg_ne_zero.mpr hd) hn

#print axioms nonsquare

end Wedge.RotorRadical
