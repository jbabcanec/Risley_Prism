import Mathlib.Analysis.Real.Sqrt
import Mathlib.Data.Nat.Sqrt
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.NormNum

/- Closed real intervals on a common integer lattice. Division requires
   a positive denominator. The square root agrees with Real.sqrt on the
   entire line, including nonpositive arguments. -/
namespace PhaseScan

def iScale : ℤ := 1000000000000000

structure IBox where
  lo : ℤ
  hi : ℤ
  deriving Repr, DecidableEq

def InBox (x : ℝ) (a : IBox) : Prop :=
  (a.lo:ℝ) ≤ x*(iScale:ℝ) ∧ x*(iScale:ℝ) ≤ (a.hi:ℝ)

def IBox.point (k : ℤ) : IBox := ⟨k,k⟩
def IBox.num (k : ℤ) : IBox := IBox.point (k*iScale)
def IBox.add (a b : IBox) : IBox := ⟨a.lo+b.lo,a.hi+b.hi⟩
def IBox.neg (a : IBox) : IBox := ⟨-a.hi,-a.lo⟩
def IBox.sub (a b : IBox) : IBox := a.add b.neg
def IBox.mul (a b : IBox) : IBox :=
  let p := a.lo*b.lo
  let q := a.lo*b.hi
  let r := a.hi*b.lo
  let s := a.hi*b.hi
  ⟨min (min p q) (min r s) / iScale,
    -((-max (max p q) (max r s)) / iScale)⟩
def IBox.sq (a : IBox) : IBox := a.mul a
def IBox.inv (a : IBox) : IBox :=
  ⟨(iScale*iScale)/a.hi, -((-(iScale*iScale))/a.lo)⟩
def IBox.div (a b : IBox) : IBox := a.mul b.inv
def IBox.sqrt (a : IBox) : IBox :=
  ⟨Nat.sqrt (a.lo*iScale).toNat, (Nat.sqrt (a.hi*iScale).toNat : ℤ)+1⟩

theorem scale_pos_int : 0 < iScale := by norm_num [iScale]
theorem scale_pos_real : 0 < (iScale : ℝ) := by exact_mod_cast scale_pos_int

variable {a b : IBox} {x y : ℝ}

theorem InBox.point {i : ℤ} (h : x*(iScale:ℝ) = (i:ℝ)) : InBox x (IBox.point i) :=
  ⟨h.ge,h.le⟩

theorem InBox.num (i : ℤ) : InBox (i:ℝ) (IBox.num i) :=
  InBox.point (by rw [Int.cast_mul])

theorem InBox.add (hx : InBox x a) (hy : InBox y b) : InBox (x+y) (a.add b) := by
  simp only [InBox,IBox.add,Int.cast_add,add_mul]
  exact ⟨add_le_add hx.1 hy.1,add_le_add hx.2 hy.2⟩

theorem InBox.neg (hx : InBox x a) : InBox (-x) a.neg := by
  simp only [InBox,IBox.neg,Int.cast_neg,neg_mul]
  exact ⟨neg_le_neg hx.2,neg_le_neg hx.1⟩

theorem InBox.sub (hx : InBox x a) (hy : InBox y b) : InBox (x-y) (a.sub b) :=
  hx.add hy.neg

theorem InBox.pos (hx : InBox x a) (hp : 0 < a.lo) : 0 < x := by
  have hh : 0 < (a.lo:ℝ) := by exact_mod_cast hp
  exact pos_of_mul_pos_left (hh.trans_le hx.1) scale_pos_real.le

private theorem ediv_lower (i : ℤ) {j : ℤ} (hj : 0 < j) :
    (((i / j : ℤ) : ℝ)) * j ≤ (i:ℝ) := by
  exact_mod_cast Int.ediv_mul_le i hj.ne'

private theorem ediv_upper (i : ℤ) {j : ℤ} (hj : 0 < j) :
    (i:ℝ) ≤ ((-((-i)/j) : ℤ) : ℝ)*j := by
  have h := ediv_lower (-i) hj
  rw [Int.cast_neg] at h
  rw [Int.cast_neg,neg_mul]
  linarith only [h]

private theorem lower_row {l m y r t : ℝ} (hm : m ≤ y) (hr : y ≤ r)
    (h₁ : t ≤ l*m) (h₂ : t ≤ l*r) : t ≤ l*y := by
  rcases le_total 0 l with h|h
  · exact h₁.trans (mul_le_mul_of_nonneg_left hm h)
  · exact h₂.trans (mul_le_mul_of_nonpos_left hr h)

private theorem upper_row {l m y r t : ℝ} (hm : m ≤ y) (hr : y ≤ r)
    (h₁ : l*m ≤ t) (h₂ : l*r ≤ t) : l*y ≤ t := by
  rcases le_total 0 l with h|h
  · exact (mul_le_mul_of_nonneg_left hr h).trans h₂
  · exact (mul_le_mul_of_nonpos_left hm h).trans h₁

private theorem mul_hull {l r m n x y : ℝ}
    (hx : l ≤ x ∧ x ≤ r) (hy : m ≤ y ∧ y ≤ n) :
    min (min (l*m) (l*n)) (min (r*m) (r*n)) ≤ x*y ∧
    x*y ≤ max (max (l*m) (l*n)) (max (r*m) (r*n)) := by
  rw [mul_comm x]
  constructor
  · apply lower_row hx.1 hx.2
    · rw [mul_comm y]
      exact lower_row hy.1 hy.2 ((min_le_left _ _).trans (min_le_left _ _))
        ((min_le_left _ _).trans (min_le_right _ _))
    · rw [mul_comm y]
      exact lower_row hy.1 hy.2 ((min_le_right _ _).trans (min_le_left _ _))
        ((min_le_right _ _).trans (min_le_right _ _))
  · apply upper_row hx.1 hx.2
    · rw [mul_comm y]
      exact upper_row hy.1 hy.2 ((le_max_left _ _).trans (le_max_left _ _))
        ((le_max_right _ _).trans (le_max_left _ _))
    · rw [mul_comm y]
      exact upper_row hy.1 hy.2 ((le_max_left _ _).trans (le_max_right _ _))
        ((le_max_right _ _).trans (le_max_right _ _))

theorem InBox.mul (hx : InBox x a) (hy : InBox y b) : InBox (x*y) (a.mul b) := by
  have h := mul_hull hx hy
  have eq : x*y*(iScale:ℝ)*iScale = (x*iScale)*(y*iScale) := by ring
  unfold InBox
  constructor
  · apply (mul_le_mul_iff_left₀ scale_pos_real).mp
    rw [eq]
    refine le_trans (ediv_lower _ scale_pos_int) ?_
    simpa only [Int.cast_min,Int.cast_mul] using h.1
  · apply (mul_le_mul_iff_left₀ scale_pos_real).mp
    rw [eq]
    refine le_trans ?_ (ediv_upper _ scale_pos_int)
    simpa only [Int.cast_max,Int.cast_mul] using h.2

theorem InBox.sq (hx : InBox x a) : InBox (x^2) a.sq := by
  rw [pow_two]
  exact hx.mul hx

theorem InBox.inv (hx : InBox x a) (hp : 0 < a.lo) : InBox (x⁻¹) a.inv := by
  have hl : 0 < (a.lo:ℝ) := by exact_mod_cast hp
  have hn := hl.trans_le hx.1
  have hh := hn.trans_le hx.2
  have hm : 0 < a.hi := by exact_mod_cast hh
  have hu := (hx.pos hp).ne'
  have hs := scale_pos_real.ne'
  have hq : x⁻¹*(iScale:ℝ) = ((iScale*iScale:ℤ):ℝ)/(x*(iScale:ℝ)) := by
    rw [Int.cast_mul]
    field_simp
  have hnn : (0:ℝ) ≤ ((iScale*iScale:ℤ):ℝ) := by rw [Int.cast_mul]; exact mul_self_nonneg _
  rw [InBox,hq]
  exact ⟨le_trans ((le_div_iff₀ hh).mpr (ediv_lower _ hm))
        (div_le_div₀ hnn le_rfl hn hx.2),
    le_trans (div_le_div₀ hnn le_rfl hl hx.1) ((div_le_iff₀ hl).mpr (ediv_upper _ hp))⟩

theorem InBox.div (hx : InBox x a) (hy : InBox y b) (hp : 0 < b.lo) :
    InBox (x/y) (a.div b) := by
  rw [div_eq_mul_inv]
  exact hx.mul (hy.inv hp)

private theorem isqrt_lo {j : ℤ} {z : ℝ} (h : (j:ℝ) ≤ z) :
    ((↑(Nat.sqrt j.toNat) : ℤ) : ℝ) ≤ √z := by
  rcases le_total 0 j with hj|hj
  · apply Real.le_sqrt_of_sq_le
    refine le_trans ?_ h
    have hu : (↑(Nat.sqrt j.toNat) : ℤ)^2 ≤ j := by
      have hn : (Nat.sqrt j.toNat)^2 ≤ j.toNat := by rw [pow_two]; exact Nat.sqrt_le _
      exact le_trans (by exact_mod_cast hn : (↑(Nat.sqrt j.toNat) : ℤ)^2 ≤ (j.toNat:ℤ))
        (Int.toNat_of_nonneg hj).le
    exact_mod_cast hu
  · simpa only [Int.toNat_of_nonpos hj,Nat.sqrt_zero,Nat.cast_zero,Int.cast_zero]
      using (Real.sqrt_nonneg z)

private theorem isqrt_hi {j : ℤ} {z : ℝ} (h : z ≤ (j:ℝ)) :
    √z ≤ ((↑(Nat.sqrt j.toNat) + 1 : ℤ) : ℝ) := by
  apply Real.sqrt_le_iff.mpr
  refine ⟨by positivity, h.trans ?_⟩
  have hu : j ≤ (↑(Nat.sqrt j.toNat)+1:ℤ)^2 := by
    have hi : j ≤ (j.toNat:ℤ) := by omega
    exact hi.trans (by exact_mod_cast (Nat.lt_succ_sqrt' j.toNat).le)
  exact_mod_cast hu

theorem InBox.sqrt (hx : InBox x a) : InBox (√x) a.sqrt := by
  have eq : √x*(iScale:ℝ) = √((iScale:ℝ)^2*x) := by
    rw [Real.sqrt_mul (sq_nonneg _),Real.sqrt_sq scale_pos_real.le,mul_comm]
  rw [InBox,eq]
  constructor
  · apply isqrt_lo
    rw [Int.cast_mul]
    linarith only [mul_le_mul_of_nonneg_right hx.1 scale_pos_real.le]
  · apply isqrt_hi
    rw [Int.cast_mul]
    linarith only [mul_le_mul_of_nonneg_right hx.2 scale_pos_real.le]

end PhaseScan

#print axioms PhaseScan.scale_pos_int
#print axioms PhaseScan.scale_pos_real
#print axioms PhaseScan.InBox.point
#print axioms PhaseScan.InBox.num
#print axioms PhaseScan.InBox.add
#print axioms PhaseScan.InBox.neg
#print axioms PhaseScan.InBox.sub
#print axioms PhaseScan.InBox.pos
#print axioms PhaseScan.InBox.mul
#print axioms PhaseScan.InBox.sq
#print axioms PhaseScan.InBox.inv
#print axioms PhaseScan.InBox.div
#print axioms PhaseScan.InBox.sqrt
