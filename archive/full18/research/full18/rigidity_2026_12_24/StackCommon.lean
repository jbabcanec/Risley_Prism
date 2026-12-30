import StackTerminal

/-! A common rational parameter can be constructed rather than postulated.
A nonconstant phase and a monomial relation up to a constant suffice
once the upstream data and the two face norms are constant. -/
noncomputable section
namespace Wedge.Cover
open Wedge.Terminal Wedge.RotorAlignment Wedge.RotorRadical Wedge.Radicals
open Wedge.LastAxis Wedge.Angular Wedge.Spatial Wedge.Ordered Wedge.Graph
variable {K L : Type} [Field K] [Field L]
set_option maxHeartbeats 3000000
set_option maxRecDepth 4500

def constants (ι : K →+* L) : Base L where
  mem x := ∃ c : K, ι c = x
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

theorem frozen_eq (φ : RatFunc K →+* L) : frozenBase φ = constants (emb φ) := rfl

def phase (I : L) (u : L × L) := u.1 + I*u.2

structure PhasePair (ι : K →+* L) (a b : Stage L) : Prop where
  first : Fixed (constants ι) a
  second : Fixed (constants ι) b
  ua : (constants ι).mem (dot a.u a.u)
  ub : (constants ι).mem (dot b.u b.u)
  relation : ∃ (i : K) (m : ℕ) (n : ℤ) (c : K),
    i*i = -1 ∧ 0 < m ∧ n ≠ 0 ∧ ¬ (constants ι).mem (phase (ι i) a.u) ∧
    (phase (ι i) b.u)^m = ι c * (phase (ι i) a.u)^n

variable [IsAlgClosed K]

theorem constant_of_algebraic [Algebra K L] {x : L} (hx : IsAlgebraic K x) :
    ∃ y : K, algebraMap K L y = x := by
  have h := isAlgebraic_iff_isIntegral.mp hx
  obtain ⟨y,hy⟩ := IsAlgClosed.exists_root _ (minpoly.degree_pos h).ne'
  have assoc := ((Polynomial.irreducible_X_sub_C y).dvd_irreducible_iff_associated
    (minpoly.irreducible h)).mp (Polynomial.dvd_iff_isRoot.mpr hy)
  have eq : Polynomial.aeval x (Polynomial.X - Polynomial.C y) = 0 := by
    apply zero_dvd_iff.mp
    rw [← minpoly.aeval K x]
    exact map_dvd (Polynomial.aeval x) assoc.dvd_dvd.2
  rw [map_sub,Polynomial.aeval_X,Polynomial.aeval_C] at eq
  exact ⟨y,(sub_eq_zero.mp eq).symm⟩

theorem radical_constant {ι : K →+* L} {x : L} {m : ℕ} (hm : 0 < m)
    (h : (constants ι).mem (x^m)) : (constants ι).mem x := by
  let : Algebra K L := ι.toAlgebra
  apply constant_of_algebraic (K:=K)
  refine IsAlgebraic.of_pow hm ?_
  obtain ⟨y,hy⟩ := h
  rw [← hy]
  exact isAlgebraic_algebraMap y

theorem make_parameter (ι : K →+* L) (z : L) (hz : ¬ (constants ι).mem z) :
    ∃ φ : RatFunc K →+* L, emb φ = ι ∧ φ RatFunc.X = z := by
  let : Algebra K L := ι.toAlgebra
  have ht : Transcendental K z := fun h => hz (constant_of_algebraic h)
  let g : Polynomial K →+* L := (Polynomial.aeval z).toRingHom
  have hg : Function.Injective g := transcendental_iff_injective.mp ht
  let φ : RatFunc K →+* L := IsFractionRing.lift hg
  have e (p : Polynomial K) :
      φ (algebraMap (Polynomial K) (RatFunc K) p) = Polynomial.aeval z p :=
    IsFractionRing.lift_algebraMap hg p
  refine ⟨φ,?_,?_⟩
  · apply RingHom.ext
    intro c
    change φ (RatFunc.C c) = ι c
    rw [← RatFunc.algebraMap_C,e,Polynomial.aeval_C]
    rfl
  · rw [← RatFunc.algebraMap_X,e,Polynomial.aeval_X]

theorem phase_ne {I : L} (h : I*I = -1) {u : L × L} (hu : dot u u ≠ 0) :
    phase I u ≠ 0 := by
  intro h0
  apply hu
  unfold phase at h0
  unfold dot
  linear_combination (u.1-I*u.2) * h0 + (u.2*u.2) * h

variable [CharZero L]

def coord (I z : L) : L × L := ((z+z⁻¹)/2,I*(z⁻¹-z)/2)

theorem coord_unit {I z : L} (hi : I*I = -1) (nz : z ≠ 0) :
    dot (coord I z) (coord I z) = 1 := by
  simp only [coord,dot]
  field_simp
  grind

theorem coord_mul {I : L} (hi : I*I = -1) (v w : L) :
    coord I (v*w) = rot (coord I v) (coord I w) := by
  apply Prod.ext <;> simp only [coord,rot,mul_inv_rev] <;> field_simp <;> grind

theorem coord_face {I z s : L} {u : L × L} (hi : I*I = -1)
    (nz : z ≠ 0) (ns : s ≠ 0) (hs : s*s = dot u u) (eq : phase I u = s*z) :
    u = scale s (coord I z) := by
  have b : u.1 - I*u.2 = s*z⁻¹ := by
    apply mul_left_cancel₀ (mul_ne_zero ns nz)
    calc
      _ = s*s := by
        rw [← eq,hs]
        unfold dot phase
        linear_combination -(u.2*u.2)*hi
      _ = _ := by field_simp
  unfold phase at eq
  apply Prod.ext <;> simp only [scale,coord]
  · linear_combination (eq + b)/2
  · linear_combination (I/2)*(b - eq) + u.2*hi

#print axioms frozen_eq
#print axioms constant_of_algebraic
#print axioms radical_constant
#print axioms make_parameter
#print axioms phase_ne
#print axioms coord_unit
#print axioms coord_mul
#print axioms coord_face
end Wedge.Cover



noncomputable section
namespace Wedge.Cover
open Wedge.Terminal Wedge.RotorAlignment Wedge.RotorRadical Wedge.Radicals
open Wedge.LastAxis Wedge.Angular Wedge.Spatial Wedge.Ordered Wedge.Graph
variable {K L : Type} [Field K] [Field L] [IsAlgClosed K]
variable {ι : K →+* L} {a b : Stage L}
set_option maxHeartbeats 2500000
set_option maxRecDepth 4000

theorem radius {u : L × L} (h : (constants ι).mem (dot u u)) (nz : dot u u ≠ 0) :
    ∃ s : K, s ≠ 0 ∧ ι s * ι s = dot u u := by
  obtain ⟨t,ht⟩ := h
  obtain ⟨s,hs⟩ := IsAlgClosed.exists_pow_nat_eq t (n:=2) (by decide)
  rw [pow_two] at hs
  have eq : ι s * ι s = dot u u := by rw [← map_mul,hs,ht]
  exact ⟨s,fun e => nz (by rw [← eq,e,map_zero,zero_mul]),eq⟩

theorem phase_parameter [IsAlgClosed L] {x y : L} (nx : x ≠ 0) (ny : y ≠ 0)
    (nc : ¬ (constants ι).mem x) {s t : K} (ns : s ≠ 0) (nt : t ≠ 0)
    {m : ℕ} {n : ℤ} {c : K} (hm : 0 < m) (eq : y^m = ι c * x^n) :
    ∃ (z d : L), z ≠ 0 ∧ ¬ (constants ι).mem z ∧ d ≠ 0 ∧
      (constants ι).mem d ∧ x = ι s * z^m ∧ y = ι t * (d*z^n) := by
  obtain ⟨z,hz⟩ := IsAlgClosed.exists_pow_nat_eq (x / ι s) hm
  have us := (map_ne_zero ι).mpr ns
  have ut := (map_ne_zero ι).mpr nt
  have ex : x = ι s * z^m := by rw [hz,mul_div_cancel₀ _ us]
  have zn : z ≠ 0 := fun h => nx (by rw [ex,h,zero_pow hm.ne',mul_zero])
  have non : ¬ (constants ι).mem z := by
    rintro ⟨k,rfl⟩
    exact nc ⟨s*k^m,by rw [map_mul,map_pow,← ex]⟩
  let d := y / (ι t * z^n)
  have en := zpow_ne_zero n zn
  have dn : d ≠ 0 := div_ne_zero ny (mul_ne_zero ut en)
  have ed : y = ι t * (d*z^n) := by unfold d; field_simp
  have cd : (constants ι).mem (d^m) := by
    refine ⟨c * s^n / t^m,?_⟩
    have swap : (z^m)^n = (z^n)^m := by
      rw [← zpow_natCast,← zpow_natCast (z^n),← zpow_mul,← zpow_mul,mul_comm (m:ℤ)]
    unfold d
    rw [div_pow,eq,ex,mul_zpow,swap,mul_pow,map_div₀,map_mul,map_zpow₀,map_pow]
    field_simp
  exact ⟨z,d,zn,non,dn,radical_constant hm cd,ex,ed⟩

#print axioms radius
#print axioms phase_parameter
end Wedge.Cover
