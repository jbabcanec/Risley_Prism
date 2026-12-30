import Enclose
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds
import Mathlib.Analysis.Real.Pi.Bounds

namespace PhaseScan
open Real

def piCell : IBox := ⟨3141592653589793,3141592653589794⟩

def seedTrig (a : IBox) : IBox × IBox :=
  let err : IBox := ⟨-20000,20000⟩
  ((a.sub ((a.sq.mul a).div (IBox.num 6))).add err,
   ((IBox.num 1).sub (a.sq.div (IBox.num 2))).add err)

def twiceTrig (q : IBox × IBox) : IBox × IBox :=
  let t := q.1.mul q.2
  (t.add t,q.2.sq.sub q.1.sq)

def raiseTrig : ℕ → IBox × IBox → IBox × IBox
  | 0, q => q
  | n+1,q => twiceTrig (raiseTrig n q)

def centreTrig (k m : ℤ) :=
  raiseTrig 11 (seedTrig ((piCell.mul (IBox.num k)).div (IBox.num (1024*m))))

def spread (m : ℤ) : IBox :=
  let h := ((piCell.mul (IBox.num 33)).div (IBox.num (32*m))).hi
  ⟨-h,h⟩

def cone (k m : ℤ) : IBox × IBox :=
  let b := centreTrig k m
  (b.1.add (spread m),b.2.add (spread m))

def TrigOK (x : ℝ) (q : IBox × IBox) : Prop :=
  InBox (sin x) q.1 ∧ InBox (cos x) q.2

private theorem piIn : InBox π piCell := by
  norm_num [InBox,piCell,iScale]
  constructor <;> linarith only [pi_gt_d20,pi_lt_d20]

private theorem seed_ok {x : ℝ} {a : IBox} (ha : InBox x a)
    (hx : |x| ≤ 0.004) : TrigOK x (seedTrig a) := by
  have hx1 : |x| ≤ 1 := by linarith
  have hsin := abs_le.mp (sin_bound hx1)
  have hcos := abs_le.mp (cos_bound hx1)
  have b4 := pow_le_pow_left₀ (abs_nonneg _) hx 4
  have b5 := pow_le_pow_left₀ (abs_nonneg _) hx 5
  have es : InBox (sin x - (x - x^2*x/6)) ⟨-20000,20000⟩ := by
    norm_num [InBox,iScale]
    constructor <;> linarith only [hsin.1,hsin.2,b5]
  have ec : InBox (cos x - (1-x^2/2)) ⟨-20000,20000⟩ := by
    norm_num [InBox,iScale]
    constructor <;> linarith only [hcos.1,hcos.2,b4]
  have s := (ha.sub ((ha.sq.mul ha).div (InBox.num 6)
    (by norm_num [IBox.num,IBox.point,iScale])))
  have c := (InBox.num 1).sub (ha.sq.div (InBox.num 2)
    (by norm_num [IBox.num,IBox.point,iScale]))
  norm_num only [Int.cast_ofNat,Int.cast_one] at s c
  exact ⟨by simpa only [add_sub_cancel] using! s.add es,
         by simpa only [add_sub_cancel] using! c.add ec⟩

private theorem raise_ok {x : ℝ} {q : IBox × IBox} (h : TrigOK x q) (n : ℕ) :
    TrigOK ((2:ℝ)^n*x) (raiseTrig n q) := by
  induction n with
  | zero => simpa [raiseTrig] using h
  | succ n ih =>
    rw [pow_succ',mul_assoc]
    constructor
    · rw [sin_two_mul,mul_assoc,two_mul]
      exact (ih.1.mul ih.2).add (ih.1.mul ih.2)
    · rw [cos_two_mul']
      exact ih.2.sq.sub ih.1.sq

private theorem num_pos {b : ℤ} (hb : 0 < b) : 0 < (IBox.num b).lo :=
  mul_pos hb scale_pos_int

theorem trig_centre {k m : ℤ} (hm : 0 < m) (hk : |k| ≤ m) :
    TrigOK (2*π*k/m) (centreTrig k m) := by
  have hm' : (0:ℝ) < m := by exact_mod_cast hm
  have hk' : |(k:ℝ)| ≤ m := by exact_mod_cast hk
  have a := (piIn.mul (InBox.num k)).div (InBox.num (1024*m)) (num_pos (by omega))
  push_cast at a
  have b : |π*(k:ℝ)/(1024*m)| ≤ 0.004 := by
    rw [abs_div,abs_mul,abs_of_pos pi_pos,abs_of_pos (by positivity : (0:ℝ)<1024*m)]
    apply (div_le_iff₀ (by positivity)).mpr
    calc
      _ ≤ π*m := mul_le_mul_of_nonneg_left hk' pi_pos.le
      _ ≤ 4*m := mul_le_mul_of_nonneg_right (by linarith [pi_lt_d20]) hm'.le
      _ ≤ _ := by linarith
  have h := raise_ok (seed_ok a b) 11
  rw [show (2:ℝ)^11*(π*k/(1024*m))=2*π*k/m by ring] at h
  exact h

private theorem spread_ok {m : ℤ} {x : ℝ} (hm : 0 < m)
    (hx : |x| ≤ π*33/(32*m)) : InBox x (spread m) := by
  have h := (piIn.mul (InBox.num 33)).div (InBox.num (32*m)) (num_pos (by omega))
  push_cast at h
  have b := (mul_le_mul_of_nonneg_right hx scale_pos_real.le).trans h.2
  rw [← abs_of_pos scale_pos_real,← abs_mul] at b
  simpa only [InBox,spread,Int.cast_neg] using abs_le.mp b

theorem trig_cone {x : ℝ} {k m : ℤ} (hm : 0 < m) (hk : |k| ≤ m)
    (hx : |x-2*π*k/m| ≤ π*33/(32*m)) : TrigOK x (cone k m) := by
  have t := trig_centre hm hk
  have a := spread_ok hm ((abs_sin_sub_sin_le _ _).trans hx)
  have b := spread_ok hm ((abs_cos_sub_cos_le _ _).trans hx)
  exact ⟨by simpa only [add_sub_cancel] using! t.1.add a,
         by simpa only [add_sub_cancel] using! t.2.add b⟩

end PhaseScan

#print axioms PhaseScan.trig_centre
#print axioms PhaseScan.trig_cone
