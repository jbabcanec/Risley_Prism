import PhysicalFoldTarget
/-! Evaluation of the integer-pair formulas on one real branch of
the discriminant. Nonzero denominators are checked on every sum. -/
noncomputable section
open Filter Topology
namespace Wedge.Fold.Physical
set_option maxHeartbeats 4000000
set_option maxRecDepth 7000

open Wedge.Minor

theorem v_lift (t : ℝ) (p : Fr) : value t (lift p) = (p.num:ℝ) / p.den := by
  change val t (ic p.num) / p.den = _
  rw [vi]

theorem v_const (t : ℝ) (p : Co) : value t (const p) = val t p := by
  simp [value,const]

theorem v_mul {t : ℝ} (ht : t*t=(disc:ℝ)) (p q : Q) :
    value t (p*q) = value t p * value t q := by
  change val t (p.num*q.num) / ((p.den*q.den:Int):ℝ) = _
  rw [vm _ ht,Int.cast_mul]
  exact (div_mul_div_comm _ _ _ _).symm

theorem v_plus {t : ℝ} (ht : t*t=(disc:ℝ)) (p q : Q)
    (np : p.den ≠ 0) (nq : q.den ≠ 0) :
    value t (p+q) = value t p + value t q := by
  change val t (p.num*ic q.den+q.num*ic p.den) / ((p.den*q.den:Int):ℝ) = _
  have a : (p.den:ℝ) ≠ 0 := by exact_mod_cast np
  have b : (q.den:ℝ) ≠ 0 := by exact_mod_cast nq
  rw [va,vm _ ht,vm _ ht,vi,vi,Int.cast_mul]
  unfold value
  field_simp

theorem v_minus {t : ℝ} (ht : t*t=(disc:ℝ)) (p q : Q)
    (np : p.den ≠ 0) (nq : q.den ≠ 0) :
    value t (p-q) = value t p - value t q := by
  change value t (p + -q) = _
  rw [v_plus ht p (-q) np nq,sub_eq_add_neg]
  have h : value t (-q) = -value t q := by
    change (((-q.num.a : Int) : ℝ) + ((-q.num.b:Int):ℝ)*t) / q.den = _
    simp only [Int.cast_neg,value,val]
    ring
  rw [h]

theorem fadd_n (a b : Fr) : (a+b).num = a.num*b.den+b.num*a.den := rfl
theorem fadd_d (a b : Fr) : (a+b).den = a.den*b.den := rfl
theorem fsub_n (a b : Fr) : (a-b).num = a.num*b.den+(-b.num)*a.den := rfl
theorem fsub_d (a b : Fr) : (a-b).den = a.den*b.den := rfl
theorem fmul_n (a b : Fr) : (a*b).num = a.num*b.num := rfl
theorem fmul_d (a b : Fr) : (a*b).den = a.den*b.den := rfl
theorem fdiv_n (a b : Fr) : (a/b).num = a.num*b.den*b.den := rfl
theorem fdiv_d (a b : Fr) : (a/b).den = a.den*b.num*b.den := rfl
theorem fneg_n (a : Fr) : (-a).num = -a.num := rfl
theorem fneg_d (a : Fr) : (-a).den = a.den := rfl

#print axioms v_lift
#print axioms v_const
#print axioms v_mul
#print axioms v_plus
#print axioms v_minus
#print axioms fadd_n
#print axioms fadd_d
#print axioms fsub_n
#print axioms fsub_d
#print axioms fmul_n
#print axioms fmul_d
#print axioms fdiv_n
#print axioms fdiv_d
#print axioms fneg_n
#print axioms fneg_d
end Wedge.Fold.Physical
