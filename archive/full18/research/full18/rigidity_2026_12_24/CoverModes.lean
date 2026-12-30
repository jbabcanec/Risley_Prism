import Mathlib.Tactic.LinearCombination
import RotorCubic
import OrderedOptics

/-! Construct the harmonic system directly on the common power cover.
Coefficient comparison uses ordinary polynomials after one common shift. -/
noncomputable section
namespace Wedge.Cover
open Wedge.Terminal Wedge.RotorAlignment Wedge.RotorRadical
variable {K L : Type} [Field K] [Field L]
set_option maxHeartbeats 1700000
set_option maxRecDepth 3000

theorem isolatedCoeff (i j k : ℤ) (iso : Isolated i j k) (a b c d e f g : K)
    (rel : RatFunc.C a * RatFunc.X^i + RatFunc.C b * RatFunc.X^(-i) +
      RatFunc.C c * RatFunc.X^j + RatFunc.C d * RatFunc.X^(-j) +
      RatFunc.C e * RatFunc.X^k + RatFunc.C f * RatFunc.X^(-k) + RatFunc.C g = 0) :
    a = 0 ∧ b = 0 := by
  obtain ⟨i0,ij,ij',ik,ik'⟩ := iso
  let N : ℤ := ↑i.natAbs + ↑j.natAbs + ↑k.natAbs
  let M (q : K) (u : ℤ) := Polynomial.C q * Polynomial.X ^ (N+u).toNat
  have val (q : K) (u : ℤ) (pos : 0 ≤ N+u) :
      algebraMap (Polynomial K) (RatFunc K) (M q u) =
        RatFunc.C q * RatFunc.X^u * RatFunc.X^N := by
    simp only [M,map_mul,map_pow,RatFunc.algebraMap_C,RatFunc.algebraMap_X]
    rw [← zpow_natCast,Int.toNat_of_nonneg pos,add_comm N,
      zpow_add₀ RatFunc.X_ne_zero,mul_assoc]
  have h : M a i + M b (-i) + M c j + M d (-j) + M e k + M f (-k) + M g 0 = 0 := by
    apply RatFunc.algebraMap_injective K
    simp only [map_add,map_zero]
    rw [val a i (by unfold N;omega),val b (-i) (by unfold N;omega),
        val c j (by unfold N;omega),val d (-j) (by unfold N;omega),
        val e k (by unfold N;omega),val f (-k) (by unfold N;omega),
        val g 0 (by unfold N;omega),zpow_zero,mul_one]
    rw [← add_mul,← add_mul,← add_mul,← add_mul,← add_mul,← add_mul,rel,zero_mul]
  constructor
  · have hh := congrArg (fun p : Polynomial K => p.coeff (N+i).toNat) h
    simp only [M,Polynomial.coeff_add,Polynomial.coeff_C_mul_X_pow,Polynomial.coeff_zero,
      if_true,if_neg (show (N+i).toNat ≠ (N + -i).toNat by unfold N; omega),
      if_neg (show (N+i).toNat ≠ (N+j).toNat by unfold N; omega),
      if_neg (show (N+i).toNat ≠ (N + -j).toNat by unfold N; omega),
      if_neg (show (N+i).toNat ≠ (N+k).toNat by unfold N; omega),
      if_neg (show (N+i).toNat ≠ (N + -k).toNat by unfold N; omega),
      if_neg (show (N+i).toNat ≠ N.toNat by unfold N; omega), add_zero] at hh
    exact hh
  · have hh := congrArg (fun p : Polynomial K => p.coeff (N + -i).toNat) h
    simp only [M,Polynomial.coeff_add,Polynomial.coeff_C_mul_X_pow,Polynomial.coeff_zero,
      if_true,if_neg (show (N + -i).toNat ≠ (N+i).toNat by unfold N; omega),
      if_neg (show (N + -i).toNat ≠ (N+j).toNat by unfold N; omega),
      if_neg (show (N + -i).toNat ≠ (N + -j).toNat by unfold N; omega),
      if_neg (show (N + -i).toNat ≠ (N+k).toNat by unfold N; omega),
      if_neg (show (N + -i).toNat ≠ (N + -k).toNat by unfold N; omega),
      if_neg (show (N + -i).toNat ≠ N.toNat by unfold N; omega), zero_add, add_zero] at hh
    exact hh

def wave (x u : L) (m : ℤ) : L × L := ((x^m + x^(-m))/2, u*(x^(-m) - x^m)/2)

variable [CharZero L]

theorem wave_laws {x u : L} (hx : x ≠ 0) (hu : u*u = -1) (i j : ℤ) :
    dot (wave x u i) (wave x u j) = (wave x u (j-i)).1 ∧
    det (wave x u i) (wave x u j) = (wave x u (j-i)).2 := by
  have a : x^(j-i) = x^j*x^(-i) := by rw [sub_eq_add_neg,zpow_add₀ hx]
  have b : x^(-(j-i)) = x^(-j)*x^i := by rw [neg_sub,sub_eq_neg_add,zpow_add₀ hx]
  simp only [wave,dot,det,a,b]
  constructor <;> field_simp <;> grind

#print axioms isolatedCoeff
#print axioms wave_laws
end Wedge.Cover
end


noncomputable section
namespace Wedge.Cover
open Wedge.Terminal Wedge.RotorAlignment Wedge.RotorRadical Wedge.Radicals
variable {K L : Type} [Field K] [Field L] [CharZero L]
set_option maxHeartbeats 1800000
set_option maxRecDepth 3000

def emb (φ : RatFunc K →+* L) : K →+* L := φ.comp RatFunc.C

theorem dots (φ : RatFunc K →+* L) (i a b : K) (m : ℤ) :
    φ (RatFunc.C (a-i*b) * RatFunc.X^m + RatFunc.C (a+i*b) * RatFunc.X^(-m)) =
    2 * dot (emb φ a,emb φ b) (wave (φ RatFunc.X) (emb φ i) m) := by
  simp only [dot,wave,emb,RingHom.comp_apply,map_add,map_mul,map_zpow₀,map_sub]
  ring

def system (φ : RatFunc K →+* L) (u : K) (hu : u*u = -1) :
    Harmonics (frozenBase φ) where
  f := wave (φ RatFunc.X) (emb φ u)
  origin := by simp [wave]
  cosDiff := fun i j => (wave_laws (show φ RatFunc.X ≠ 0 from (map_ne_zero φ).mpr RatFunc.X_ne_zero)
    (show emb φ u * emb φ u = -1 by rw [← map_mul,hu,map_neg,map_one]) i j).1
  sinDiff := fun i j => (wave_laws (show φ RatFunc.X ≠ 0 from (map_ne_zero φ).mpr RatFunc.X_ne_zero)
    (show emb φ u * emb φ u = -1 by rw [← map_mul,hu,map_neg,map_one]) i j).2
  sparse := by
    rintro i j k iso ⟨a,b⟩ ⟨c,d⟩ ⟨e,f⟩ g
      ⟨⟨a',ha⟩,⟨b',hb⟩⟩ ⟨⟨c',hc⟩,⟨d',hd⟩⟩ ⟨⟨e',he⟩,⟨f',hf⟩⟩ ⟨g',hg⟩ rel
    change emb φ a' = a at ha
    change emb φ b' = b at hb
    change emb φ c' = c at hc
    change emb φ d' = d at hd
    change emb φ e' = e at he
    change emb φ f' = f at hf
    change emb φ g' = g at hg
    subst a b c d e f g
    have val := isolatedCoeff i j k iso (a'-u*b') (a'+u*b') (c'-u*d') (c'+u*d')
      (e'-u*f') (e'+u*f') (g'+g')
    have R := val (by
      apply φ.injective
      rw [add_assoc _ (RatFunc.C (e'-u*f') * RatFunc.X^k)
        (RatFunc.C (e'+u*f') * RatFunc.X^(-k)),
        add_assoc _ (RatFunc.C (c'-u*d') * RatFunc.X^j) (RatFunc.C (c'+u*d') * RatFunc.X^(-j)),
        map_add,map_add,map_add,dots,dots,dots,map_add RatFunc.C,map_add φ,map_zero]
      change _ + (emb φ g'+emb φ g') = _
      linear_combination 2 * rel)
    have x := congrArg (emb φ) R.1
    have y := congrArg (emb φ) R.2
    have h := congrArg (emb φ) hu
    simp only [map_add,map_sub,map_mul,map_zero,map_neg,map_one] at x y h
    exact Prod.ext (by linear_combination (x + y) / 2)
      (by linear_combination (emb φ u / 2) * (x - y) + emb φ b' * h)

theorem wave_rat (φ : RatFunc K →+* L) (u : K) (hu : u*u = -1) (m : ℤ) :
    (rotorBase φ).vec ((system φ u hu).f m) := by
  refine ⟨⟨(RatFunc.X^m + RatFunc.X^(-m))/2, ?_⟩,
    ⟨RatFunc.C u * (RatFunc.X^(-m)-RatFunc.X^m)/2,?_⟩⟩ <;>
    simp [system,wave,emb,map_zpow₀,map_ofNat]

#print axioms dots
#print axioms system
#print axioms wave_rat
end Wedge.Cover
