import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-! Signed-travel Snell model. Norm bounds are Euclidean despite the pair type.
    Coordinates are millimetres, and the three angular arguments are in radians. -/
namespace PhaseScan
open Real
noncomputable section

abbrev XY := ℝ × ℝ

def dp (x y : XY) := x.1*y.1+x.2*y.2
def len (v : XY) := √(dp v v)
def stepVec (x : XY) (k : ℝ) (u : XY) : XY := (x.1+k*u.1,x.2+k*u.2)
def face (r t : ℝ) : XY := (r*cos t,r*sin t)

theorem len_sq (v : XY) : (len v)^2 = dp v v := by
  unfold len
  apply Real.sq_sqrt
  unfold dp
  nlinarith [sq_nonneg v.1,sq_nonneg v.2]

theorem len_nonneg (v : XY) : 0 ≤ len v := Real.sqrt_nonneg _

theorem face_len {r : ℝ} (hr : 0 ≤ r) (t : ℝ) : len (face r t) = r := by
  rw [← sq_eq_sq₀ (len_nonneg _) hr, len_sq]
  simp only [dp,face]
  linear_combination r^2 * (Real.sin_sq_add_cos_sq t)

theorem dp_bound (v u : XY) : dp v u ≤ len v*len u := by
  have h : (dp v u)^2 ≤ (len v*len u)^2 := by
    rw [mul_pow,len_sq,len_sq]
    unfold dp
    nlinarith only [sq_nonneg (v.1*u.2-v.2*u.1)]
  nlinarith only [h,mul_nonneg (len_nonneg v) (len_nonneg u)]

theorem step_bound (v u : XY) {k : ℝ} (hk : 0 ≤ k) :
    len (stepVec v k u) ≤ len v+k*len u := by
  rw [← sq_le_sq₀ (len_nonneg _) (add_nonneg (len_nonneg _) (mul_nonneg hk (len_nonneg _))),
    len_sq,add_sq,mul_pow,len_sq,len_sq]
  have h := mul_le_mul_of_nonneg_left (dp_bound v u) hk
  simp only [stepVec,dp] at h ⊢
  linarith only [h]

structure Glass where
  n : ℝ
  r : ℝ
  G : ℝ

structure BeamState where
  p : XY
  q : XY

def Glass.admissible (a : Glass) : Prop :=
  1 ≤ a.n ∧ a.n ≤ 1.55 ∧ 0 ≤ a.r ∧ a.r ≤ 0.325

def Glass.h (a : Glass) (q : XY) := √(a.n^2-dp q q)
def Glass.inc (a : Glass) (q : XY) (t : ℝ) := a.h q-dp (face a.r t) q
def Glass.disc (a : Glass) (q : XY) (t : ℝ) :=
  (a.inc q t)^2-(1+a.r^2)*(a.n^2-1)
def Glass.k (a : Glass) (q : XY) (t : ℝ) :=
  (a.inc q t-√(a.disc q t))/(1+a.r^2)
def Glass.z (a : Glass) (q : XY) (t : ℝ) := a.h q-a.k q t
def Glass.out (a : Glass) (q : XY) (t : ℝ) := stepVec q (a.k q t) (face a.r t)
def Glass.travel (a : Glass) (b : BeamState) (t : ℝ) :=
  (3+dp (face a.r t) b.p)*a.h b.q/a.inc b.q t
def Glass.trace (a : Glass) (b : BeamState) (t : ℝ) : BeamState :=
  let L := a.travel b t
  let Q := a.out b.q t
  ⟨stepVec (stepVec b.p (L/a.h b.q) b.q) ((3+a.G-L)/a.z b.q t) Q, Q⟩

def rayScreen (a b c : Glass) (x : BeamState) (t : ℝ × ℝ × ℝ) :=
  (c.trace (b.trace (a.trace x t.1) t.2.1) t.2.2).p

def Guarded (a : Glass) (q : XY) (t : ℝ) : Prop :=
  dp q q < a.n^2 ∧ 0 < a.inc q t ∧ 0 < a.disc q t ∧ 0 < a.z q t ∧
  0 ≤ a.k q t ∧ dp (a.out q t) (a.out q t) + (a.z q t)^2 = 1 ∧
  a.z q t - dp (face a.r t) (a.out q t) = √(a.disc q t)

private theorem snell_law {a : Glass} (ha : a.admissible) (q : XY) (t : ℝ)
    (hg : dp q q < a.n^2) (hd : 0 < a.disc q t) :
    dp (a.out q t) (a.out q t) + (a.z q t)^2 = 1 ∧
    a.z q t - dp (face a.r t) (a.out q t) = √(a.disc q t) := by
  have hh : (a.h q)^2 = a.n^2 - dp q q := Real.sq_sqrt (sub_nonneg.mpr hg.le)
  have hs : (√(a.disc q t))^2 = (a.inc q t)^2-(1+a.r^2)*(a.n^2-1) :=
    Real.sq_sqrt hd.le
  have hr : dp (face a.r t) (face a.r t) = a.r^2 := by
    rw [← len_sq,face_len ha.2.2.1]
  have e : a.k q t*(1+a.r^2) = a.inc q t - √(a.disc q t) :=
    div_mul_cancel₀ _ (by positivity)
  have ep : (1+a.r^2)*(a.k q t)^2 - 2*a.inc q t*a.k q t+(a.n^2-1)=0 := by
    apply mul_left_cancel₀ (show 1+a.r^2 ≠ 0 by positivity)
    have e2 := congrArg (fun x : ℝ => x^2) e
    change (a.k q t*(1+a.r^2))^2 = _ at e2
    linear_combination e2 + hs - 2*a.inc q t * e
  have hof : dp (a.out q t) (a.out q t) =
      dp q q + 2*a.k q t*dp (face a.r t) q + (a.k q t)^2 * a.r^2 := by
    rw [← hr]
    simp only [Glass.out,stepVec,dp]
    ring
  have hof' : dp (face a.r t) (a.out q t) = dp (face a.r t) q + a.k q t*a.r^2 := by
    rw [← hr]
    simp only [Glass.out,stepVec,dp]
    ring
  unfold Glass.inc at ep e
  rw [hof,hof',Glass.z]
  constructor
  · linear_combination ep + hh
  · linear_combination -e

/-- Bound on the incoming normal required for a certified kick of at most C(n-1). -/
def threshold (C n : ℝ) := (n+1)/(2*C) + (1+0.325^2)*C*(n-1)/2

private theorem comparison {C M n : ℝ} (hc : 0 < C) (hn : 1 ≤ n) (hn' : n ≤ 1.55)
    (l : (threshold C 1 + 0.325*M)^2 + M^2 < 1)
    (r : (threshold C 1.55 + 0.325*M)^2 + M^2 < 1.55^2) :
    (threshold C n+0.325*M)^2+M^2 < n^2 := by
  let m := (1/(2*C)+(1+0.325^2)*C/2)
  have hm : 1 ≤ m := by
    unfold m
    field_simp
    nlinarith [sq_nonneg (C-1)]
  have h := mul_nonneg (mul_nonneg (sub_nonneg.mpr hn) (sub_nonneg.mpr hn'))
    (sub_nonneg.mpr (show 1 ≤ m^2 by nlinarith))
  have el : (1.55-n)*((threshold C 1+0.325*M)^2+M^2-1) ≤ 0 :=
    mul_nonpos_of_nonneg_of_nonpos (by linarith) (by linarith)
  have er : (n-1)*((threshold C 1.55+0.325*M)^2+M^2-1.55^2) ≤ 0 :=
    mul_nonpos_of_nonneg_of_nonpos (by linarith) (by linarith)
  have sum : (1.55-n)*((threshold C 1+0.325*M)^2+M^2-1) +
      (n-1)*((threshold C 1.55+0.325*M)^2+M^2-1.55^2) < 0 := by
    rcases hn.eq_or_lt with he | ht
    · exact add_neg_of_neg_of_nonpos (mul_neg_of_pos_of_neg (by linarith) (by linarith)) er
    · exact add_neg_of_nonpos_of_neg el (mul_neg_of_pos_of_neg (by linarith) (by linarith))
  have ident :
      (1.55-n)*((threshold C 1+0.325*M)^2+M^2-1) +
      (n-1)*((threshold C 1.55+0.325*M)^2+M^2-1.55^2) =
      0.55*((threshold C n+0.325*M)^2 + M^2 - n^2 + (n-1)*(1.55-n)*(m^2-1)) := by
    unfold threshold m
    ring
  linarith only [h,ident,sum]

private theorem kickBound {a : Glass} (ha : a.admissible) {C : ℝ} (hc : 0 < C)
    (q : XY) (t : ℝ) (hi : threshold C a.n < a.inc q t) :
    0 < a.inc q t ∧ 0 < a.disc q t ∧ 0 ≤ a.k q t ∧ a.k q t ≤ C*(a.n-1) := by
  obtain ⟨hn,_,hr,hr'⟩ := ha
  have hn1 : 0 ≤ a.n-1 := by linarith
  have hn2 : 0 ≤ a.n^2-1 := by nlinarith
  have hC : 0 < 1+a.r^2 := by positivity
  have h0 : 0 < threshold C a.n := by
    unfold threshold
    exact add_pos_of_pos_of_nonneg (div_pos (by linarith) (by positivity)) (by positivity)
  have ip := lt_trans h0 hi
  have hi' : (a.n+1)/(2*C) + (1+a.r^2)*C*(a.n-1)/2 < a.inc q t := by
    refine lt_of_le_of_lt ?_ hi
    unfold threshold
    exact add_le_add le_rfl (div_le_div_of_nonneg_right
      (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right (by nlinarith) hc.le) hn1)
      (by norm_num))
  have hb : (1+a.r^2)*(C*(a.n-1))^2 + (a.n^2-1) ≤ 2*a.inc q t*(C*(a.n-1)) ∧
      (a.n > 1 → (1+a.r^2)*(C*(a.n-1))^2 + (a.n^2-1) < 2*a.inc q t*(C*(a.n-1))) := by
    have hm : a.n+1 + (1+a.r^2)*C^2*(a.n-1) < 2*C*a.inc q t := by
      field_simp at hi'
      linarith only [hi']
    constructor
    · linarith only [mul_le_mul_of_nonneg_right hm.le hn1]
    · intro h
      linarith only [mul_lt_mul_of_pos_right hm (sub_pos.mpr h)]
  have hsq : (a.inc q t-(1+a.r^2)*(C*(a.n-1)))^2 ≤ a.disc q t := by
    unfold Glass.disc
    linarith only [mul_le_mul_of_nonneg_left hb.1 hC.le]
  have hd : 0 < a.disc q t := by
    rcases hn.eq_or_lt with he | ht
    · unfold Glass.disc
      rw [← he]
      nlinarith [sq_pos_of_pos ip]
    · unfold Glass.disc
      linarith only [mul_lt_mul_of_pos_left (hb.2 ht) hC,
        sq_nonneg (a.inc q t-(1+a.r^2)*(C*(a.n-1)))]
  have hs := Real.sq_sqrt hd.le
  have up : √(a.disc q t) ≤ a.inc q t := by
    rw [← sq_le_sq₀ (Real.sqrt_nonneg _) ip.le,hs,Glass.disc]
    exact sub_le_self _ (mul_nonneg hC.le hn2)
  have lo : a.inc q t-(1+a.r^2)*(C*(a.n-1)) ≤ √(a.disc q t) := by
    nlinarith only [hsq,hs,Real.sqrt_nonneg (a.disc q t)]
  exact ⟨ip,hd,div_nonneg (sub_nonneg.mpr up) hC.le,
    (div_le_iff₀ hC).mpr (by linarith only [lo])⟩

private theorem one_step {a : Glass} (ha : a.admissible) {M C M' : ℝ} {q : XY}
    (hq : len q ≤ M) (t : ℝ) (hc : 0 < C) (_hm : 0 ≤ M)
    (l : (threshold C 1 + 0.325*M)^2 + M^2 < 1)
    (r : (threshold C 1.55 + 0.325*M)^2 + M^2 < 1.55^2)
    (hk : M+0.325*C*0.55 < M') (hz : (C*0.55)^2+M^2 < 1) :
    Guarded a q t ∧ len (a.out q t) ≤ M' := by
  have hn := ha.1
  have hn' := ha.2.1
  have hr := ha.2.2.1
  have hr' := ha.2.2.2
  have hq2 : dp q q ≤ M^2 := by rw [← len_sq]; exact pow_le_pow_left₀ (len_nonneg _) hq 2
  have hh0 : dp q q < a.n^2 := by nlinarith only [hq2,hn,hz,sq_nonneg (C*0.55)]
  have hh : (a.h q)^2 = a.n^2-dp q q := Real.sq_sqrt (sub_nonneg.mpr hh0.le)
  have hhpos : 0 < a.h q := Real.sqrt_pos.mpr (by linarith only [hh0])
  have hi : threshold C a.n < a.inc q t := by
    have dh := dp_bound (face a.r t) q
    rw [face_len hr] at dh
    have d := dh.trans (mul_le_mul hr' hq (len_nonneg _) (by norm_num))
    have h := comparison hc hn hn' l r
    have t0 : threshold C a.n + 0.325*M < a.h q := by
      nlinarith only [hh,hhpos,hq2,h]
    unfold Glass.inc
    linarith only [t0,d]
  obtain ⟨hip,hd,k0,k1⟩ := kickBound ha hc q t hi
  have ku := k1.trans (mul_le_mul_of_nonneg_left (show a.n-1 ≤ 0.55 by linarith) hc.le)
  have positive : C*0.55 < a.h q := by nlinarith only [hh,hhpos,hq2,hz,hn]
  refine ⟨⟨hh0,hip,hd,sub_pos.mpr (lt_of_le_of_lt ku positive),k0,
    snell_law ha q t hh0 hd⟩,?_⟩
  have inc := step_bound q (face a.r t) k0
  rw [face_len hr] at inc
  unfold Glass.out
  linarith only [inc,hk,hq,mul_le_mul ku hr' hr (by positivity)]

theorem snell_prior {a b c : Glass} (ha : a.admissible) (hb : b.admissible)
    (hc : c.admissible) {q : XY} (hq : len q ≤ 0.05) (t : ℝ × ℝ × ℝ) :
    let q₁ := a.out q t.1
    let q₂ := b.out q₁ t.2.1
    Guarded a q t.1 ∧ len q₁ ≤ 0.238 ∧ Guarded b q₁ t.2.1 ∧ len q₂ ≤ 0.445 ∧
    Guarded c q₂ t.2.2 ∧ len (c.out q₂ t.2.2) ≤ 0.6935 := by
  obtain ⟨h₁,m₁⟩ := one_step ha hq t.1 (show (0:ℝ) < 1.051 by norm_num)
    (M' := 0.238) (by norm_num) (by norm_num [threshold]) (by norm_num [threshold])
    (by norm_num) (by norm_num)
  obtain ⟨h₂,m₂⟩ := one_step hb m₁ t.2.1 (show (0:ℝ) < 1.157 by norm_num)
    (M' := 0.445) (by norm_num) (by norm_num [threshold]) (by norm_num [threshold])
    (by norm_num) (by norm_num)
  obtain ⟨h₃,m₃⟩ := one_step hc m₂ t.2.2 (show (0:ℝ) < 1.390 by norm_num)
    (M' := 0.6935) (by norm_num) (by norm_num [threshold]) (by norm_num [threshold])
    (by norm_num) (by norm_num)
  exact ⟨h₁,m₁,h₂,m₂,h₃,m₃⟩

theorem kick_formula {a : Glass} {q : XY} {t : ℝ} (h : Guarded a q t) :
    a.k q t = (a.n^2-1)/(a.inc q t+√(a.disc q t)) := by
  have hd := h.2.2.1
  have hi := h.2.1
  have hs : (√(a.disc q t))^2 = (a.inc q t)^2-(1+a.r^2)*(a.n^2-1) :=
    Real.sq_sqrt hd.le
  rw [Glass.k,div_eq_div_iff (by positivity) (by positivity)]
  linarith only [hs]

def Glass.active (a : Glass) : Prop := 0 < a.r ∧ 1 < a.n

theorem active_kick {a : Glass} {q : XY} {t : ℝ} (h : Guarded a q t)
    (ha : a.active) : 0 < a.r * a.k q t := by
  rw [kick_formula h]
  have hn := ha.2
  have hi := h.2.1
  exact mul_pos ha.1 (div_pos (by nlinarith) (by positivity))

private theorem null_slot {a : Glass} {b : BeamState} {t : ℝ}
    (h : Guarded a b.q t) (hn : a.n = 1) :
    a.trace b t = ⟨stepVec b.p ((3+a.G)/a.h b.q) b.q,b.q⟩ := by
  have hk : a.k b.q t = 0 := by rw [kick_formula h,hn]; norm_num
  have hq : a.out b.q t = b.q := by simp [Glass.out,hk,stepVec]
  have hz : a.z b.q t = a.h b.q := by rw [Glass.z,hk,sub_zero]
  simp only [Glass.trace,hq,hz,stepVec]
  congr 2 <;> ring

theorem passive_invariant {a : Glass} (ha : a.admissible) {b : BeamState} {s t : ℝ}
    (hs : Guarded a b.q s) (ht : Guarded a b.q t)
    (h : a.active → s=t) : a.trace b s = a.trace b t := by
  by_cases n : a.n = 1
  · exact (null_slot hs n).trans (null_slot ht n).symm
  by_cases r : a.r = 0
  · have e : face a.r s = face a.r t := by simp [face,r]
    simp only [Glass.trace,Glass.travel,Glass.out,Glass.z,Glass.k,Glass.disc,Glass.inc,e]
  exact congrArg (a.trace b) (h ⟨lt_of_le_of_ne ha.2.2.1 (Ne.symm r),
    lt_of_le_of_ne ha.1 (Ne.symm n)⟩)

abbrev Motor := ℝ × ℝ × ℝ

theorem active_coordinates {a b c : Glass} (ha : a.admissible) (hb : b.admissible)
    (hc : c.admissible) {x : BeamState} (hx : len x.q ≤ 0.05) (s t : Motor)
    (e₁ : a.active → s.1=t.1) (e₂ : b.active → s.2.1=t.2.1)
    (e₃ : c.active → s.2.2=t.2.2) :
    rayScreen a b c x s = rayScreen a b c x t := by
  obtain ⟨hs,_,hs₂,_,hs₃,_⟩ := snell_prior ha hb hc hx s
  obtain ⟨ht,_,ht₂,_,ht₃,_⟩ := snell_prior ha hb hc hx t
  have f : a.trace x s.1 = a.trace x t.1 := passive_invariant ha hs ht e₁
  change Guarded b (a.trace x s.1).q s.2.1 at hs₂
  rw [f] at hs₂
  have g : b.trace (a.trace x t.1) s.2.1 = b.trace (a.trace x t.1) t.2.1 :=
    passive_invariant hb hs₂ ht₂ e₂
  change Guarded c (b.trace (a.trace x s.1) s.2.1).q s.2.2 at hs₃
  rw [f,g] at hs₃
  have k : c.trace (b.trace (a.trace x t.1) t.2.1) s.2.2 =
      c.trace (b.trace (a.trace x t.1) t.2.1) t.2.2 := passive_invariant hc hs₃ ht₃ e₃
  unfold rayScreen
  rw [f,g,k]

end
end PhaseScan

#print axioms PhaseScan.len_sq
#print axioms PhaseScan.len_nonneg
#print axioms PhaseScan.face_len
#print axioms PhaseScan.dp_bound
#print axioms PhaseScan.step_bound
#print axioms PhaseScan.snell_prior
#print axioms PhaseScan.kick_formula
#print axioms PhaseScan.active_kick
#print axioms PhaseScan.passive_invariant
#print axioms PhaseScan.active_coordinates
