import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
The inputs x and y are measured from their weighted centroid.
The scalar projection t uses a unit direction. The weight vector is a probability.
R is a nonnegative upper enclosure for the discriminant square root, so the
result applies to directed rounding as well as exact algebraic values.
-/

namespace PhaseScan

variable {ι : Type*} [Fintype ι]
variable (w : ι → ℝ) (hw : ∀ i, 0 ≤ w i) (hw1 : ∑ i, w i = 1)
include hw hw1 in
theorem weighted_variance (t : ι → ℝ) {L h : ℝ}
    (ht : ∑ i, w i * t i = 0) (lo : ∀ i, -L ≤ t i) (hi : ∀ i, t i ≤ h) :
    ∑ i, w i * (t i)^2 ≤ L * h := by
  calc
    ∑ i, w i * (t i)^2 ≤ ∑ i, (w i * (L*h) + (w i * t i) * (h-L)) := by
      apply Finset.sum_le_sum
      intro i _
      have hp := mul_nonneg (hw i)
        (mul_nonneg (sub_nonneg.mpr (hi i)) (sub_nonneg.mpr (lo i)))
      linarith only [hp]
    _ = L * h := by rw [Finset.sum_add_distrib, ← Finset.sum_mul, ← Finset.sum_mul,
        hw1, ht, one_mul, zero_mul, add_zero]

theorem rayleigh_lower {a b c u v R : ℝ} (unit : u^2+v^2=1)
    (pos : 0 ≤ R) (encl : (a-c)^2+4*b^2 ≤ R^2) :
    (a+c-R)/2 ≤ a*u^2+2*b*u*v+c*v^2 := by
  let q := (a-c)*(u^2-v^2)+4*b*u*v
  have hid : q^2 + (2*b*(u^2-v^2)-2*(a-c)*u*v)^2 =
      ((a-c)^2+4*b^2)*(u^2+v^2)^2 := by dsimp [q]; ring
  rw [unit, one_pow, mul_one] at hid
  have hlower : -R ≤ q := by
    by_contra! h
    have strict : R^2 < q^2 := by
      nlinarith only [h, pos, mul_pos (show 0 < -q-R by linarith) (show 0 < -q+R by linarith)]
    linarith only [strict, encl, hid, sq_nonneg (2*b*(u^2-v^2)-2*(a-c)*u*v)]
  dsimp [q] at hlower
  linarith only [hlower, congrArg (fun z : ℝ => (a+c)*z) unit]

variable (x y : ι → ℝ) (hx : ∑ i, w i * x i = 0) (hy : ∑ i, w i * y i = 0)

include hw hw1 hx hy in
theorem svd_strip_exclusion {a b c u v L d e R : ℝ}
    (ha : ∑ i, w i * (x i)^2 = a) (hb : ∑ i, w i * (x i * y i) = b)
    (hc : ∑ i, w i * (y i)^2 = c) (unit : u^2+v^2=1) (pos : 0 ≤ R)
    (encl : (a-c)^2+4*b^2 ≤ R^2) (test : L*(d+2*e) < (a+c-R)/2)
    (lo : ∀ i, -L ≤ x i*u+y i*v) : ¬ ∀ i, x i*u+y i*v ≤ d+2*e := by
  intro hi
  have ht : ∑ i, w i * (x i*u+y i*v) = 0 := by
    simp only [mul_add, ← mul_assoc, Finset.sum_add_distrib, ← Finset.sum_mul, hx, hy, zero_mul, add_zero]
  have top := weighted_variance w hw hw1 (fun i => x i*u+y i*v) ht lo hi
  have eq : ∑ i, w i * (x i*u+y i*v)^2 = a*u^2 + 2*b*u*v + c*v^2 := by
    calc
      _ = ∑ i, (w i * (x i)^2 * u^2 + w i * (x i*y i) * (2*u*v) + w i * (y i)^2 * v^2) := by
        apply Finset.sum_congr rfl
        intro i _
        ring
      _ = _ := by
        rw [Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.sum_mul,
            ← Finset.sum_mul, ← Finset.sum_mul, ha, hb, hc]
        ring
  rw [eq] at top
  exact (not_lt_of_ge ((rayleigh_lower unit pos encl).trans top)) test

theorem dot_upper {u v a b r : ℝ} (unit : u^2+v^2=1)
    (nonneg : 0 ≤ r) (dist : a^2+b^2 ≤ r^2) : a*u+b*v ≤ r := by
  have hid : (a*u+b*v)^2+(a*v-b*u)^2 = (a^2+b^2)*(u^2+v^2) := by ring
  rw [unit,mul_one] at hid
  by_contra! h
  have positive : 0 < (a*u+b*v-r)*(a*u+b*v+r) :=
    mul_pos (sub_pos.mpr h) (by linarith)
  linarith only [positive, hid, dist, sq_nonneg (a*v-b*u)]

/- If every spot of a proposed trace has a supporting line, its directed
coverage of the cloud implies the singular bound cannot be violated.
The trace may be a strict subset of the boundary of a convex body. -/
include hw hw1 hx hy in
theorem svd_support_exclusion {a b c L d e R : ℝ}
    (ha : ∑ i, w i * (x i)^2 = a) (hb : ∑ i, w i * (x i * y i) = b)
    (hc : ∑ i, w i * (y i)^2 = c) (pos : 0 ≤ R)
    (encl : (a-c)^2+4*b^2 ≤ R^2) (test : L*(d+2*e) < (a+c-R)/2)
    (hL : 0 ≤ L) (hd : 0 ≤ d) (he : 0 ≤ e)
    (outer : ∀ i, (x i)^2+(y i)^2 ≤ L^2) (inner : ∃ i, (x i)^2+(y i)^2 ≤ d^2)
    (trace : ℝ → ℝ → Prop)
    (support : ∀ p q, trace p q → ∃ u v : ℝ, u^2+v^2=1 ∧
        ∀ s t, trace s t → s*u+t*v ≤ p*u+q*v) :
    ¬ ∀ i, ∃ p q, trace p q ∧ (x i-p)^2+(y i-q)^2 ≤ e^2 := by
  intro covers
  obtain ⟨i,near⟩ := inner
  obtain ⟨p,q,hpq,err⟩ := covers i
  obtain ⟨u,v,unit,high⟩ := support p q hpq
  have lo : ∀ j, -L ≤ x j*u+y j*v := by
    intro j
    have t := dot_upper (u := -u) (v := -v) (by simpa only [neg_sq] using unit) hL (outer j)
    linarith only [t]
  apply svd_strip_exclusion w hw hw1 x y hx hy ha hb hc unit pos encl test lo
  intro j
  obtain ⟨s,t,hst,r⟩ := covers j
  have nearproj := dot_upper unit hd near
  have left := dot_upper (u := -u) (v := -v) (by simpa only [neg_sq] using unit) he err
  have right := dot_upper unit he r
  linarith only [high s t hst, nearproj, left, right]

include hw hw1 hx hy in
theorem weighted_radius_bound {r s M : ℝ}
    (inside : ∀ i, (x i-r)^2+(y i-s)^2 ≤ M) :
    (∑ i, w i * ((x i)^2 + (y i)^2)) + r^2+s^2 ≤ M := by
  calc
    _ = ∑ i, w i * ((x i-r)^2+(y i-s)^2) := by
      symm
      calc
        _ = ∑ i, (w i * ((x i)^2 + (y i)^2) + w i * (r^2+s^2)
            - w i*x i*(2*r) - w i*y i*(2*s)) := by
          apply Finset.sum_congr rfl
          intro i _
          ring
        _ = _ := by
          rw [Finset.sum_sub_distrib, Finset.sum_sub_distrib, Finset.sum_add_distrib,
              ← Finset.sum_mul, ← Finset.sum_mul, ← Finset.sum_mul, hw1, hx, hy]
          ring
    _ ≤ ∑ i, w i*M := Finset.sum_le_sum (fun i _ => mul_le_mul_of_nonneg_left (inside i) (hw i))
    _ = M := by rw [← Finset.sum_mul, hw1, one_mul]

include hw1 in
theorem weighted_radius_attained {M : ℝ}
    (boundary : ∀ i, w i ≠ 0 → (x i)^2+(y i)^2 = M) :
    ∑ i, w i * ((x i)^2 + (y i)^2) = M := by
  calc
    _ = ∑ i, w i * M := by
      apply Finset.sum_congr rfl
      intro i _
      by_cases h : w i = 0
      · rw [h,zero_mul,zero_mul]
      · rw [boundary i h]
    _ = M := by rw [← Finset.sum_mul, hw1, one_mul]

end PhaseScan

#print axioms PhaseScan.weighted_variance
#print axioms PhaseScan.rayleigh_lower
#print axioms PhaseScan.svd_strip_exclusion
#print axioms PhaseScan.dot_upper
#print axioms PhaseScan.svd_support_exclusion
#print axioms PhaseScan.weighted_radius_bound
#print axioms PhaseScan.weighted_radius_attained
