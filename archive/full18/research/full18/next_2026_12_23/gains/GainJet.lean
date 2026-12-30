import Mathlib.Analysis.SpecialFunctions.Trigonometric.ArctanDeriv
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

/- Uniform periodic scalar estimates. The second-order bound is built
   from two first-order bounds on the function and its actual derivative. -/
namespace PhaseScan
open Real

structure G1 (f : ℝ → ℝ) (v p : ℝ) : Prop where
  per : ∀ t, f (t+2*π) = f t
  hd : ∀ t, HasDerivAt f (deriv f t) t
  val : ∀ t, |f t| ≤ v
  one : ∀ t, |deriv f t| ≤ p

structure G2 (f : ℝ → ℝ) (v p s : ℝ) : Prop extends G1 f v p where
  df : G1 (deriv f) p s

variable {f g : ℝ → ℝ} {v p s u q z a b c : ℝ}

theorem gain_mul_le {x y : ℝ} (hx : |x| ≤ a) (hy : |y| ≤ b) : |x*y| ≤ a*b := by
  rw [abs_mul]
  exact mul_le_mul hx hy (abs_nonneg _) ((abs_nonneg x).trans hx)

theorem gain_add_le {x y : ℝ} (hx : |x| ≤ a) (hy : |y| ≤ b) : |x+y| ≤ a+b :=
  (abs_add_le x y).trans (add_le_add hx hy)

theorem G1.build {d : ℝ → ℝ} (per : ∀ t, f (t+2*π) = f t)
    (hd : ∀ t, HasDerivAt f (d t) t)
    (hv : ∀ t, |f t| ≤ v) (hp : ∀ t, |d t| ≤ p) : G1 f v p :=
  ⟨per, fun t => by rw [(hd t).deriv]; exact hd t, hv, fun t => by rw [(hd t).deriv]; exact hp t⟩

theorem G1.const (ha : |a| ≤ v) : G1 (fun _ => a) v 0 :=
  G1.build (fun _ => rfl) (d := fun _ => 0) (fun t => hasDerivAt_const t a)
    (fun _ => ha) (fun _ => by simp)

theorem G1.add (hf : G1 f v p) (hg : G1 g u q) :
    G1 (fun t => f t + g t) (v+u) (p+q) :=
  G1.build (fun t => by rw [hf.per,hg.per]) (d := fun t => deriv f t + deriv g t)
    (fun t => (hf.hd t).add (hg.hd t)) (fun t => gain_add_le (hf.val t) (hg.val t))
    (fun t => gain_add_le (hf.one t) (hg.one t))

theorem G1.mul (hf : G1 f v p) (hg : G1 g u q) :
    G1 (fun t => f t * g t) (v*u) (p*u+v*q) :=
  G1.build (fun t => by rw [hf.per,hg.per])
    (d := fun t => deriv f t * g t + f t * deriv g t)
    (fun t => (hf.hd t).mul (hg.hd t)) (fun t => gain_mul_le (hf.val t) (hg.val t))
    (fun t => gain_add_le (gain_mul_le (hf.one t) (hg.val t))
      (gain_mul_le (hf.val t) (hg.one t)))

theorem G1.neg (hf : G1 f v p) : G1 (fun t => -f t) v p :=
  G1.build (fun t => by rw [hf.per]) (d := fun t => -deriv f t)
    (fun t => (hf.hd t).neg) (fun t => by rw [abs_neg]; exact hf.val t)
    (fun t => by rw [abs_neg]; exact hf.one t)

theorem G1.scale (hf : G1 f v p) (ha : |a| ≤ b) :
    G1 (fun t => a * f t) (b*v) (b*p) :=
  G1.build (fun t => by rw [hf.per]) (d := fun t => a*deriv f t)
    (fun t => (hf.hd t).const_mul a) (fun t => gain_mul_le ha (hf.val t))
    (fun t => gain_mul_le ha (hf.one t))

theorem G1.adjust (hf : G1 f v p) (hv : v ≤ a) (hp : p ≤ b) : G1 f a b :=
  ⟨hf.per, hf.hd, fun t => (hf.val t).trans hv, fun t => (hf.one t).trans hp⟩

theorem G2.build {d : ℝ → ℝ} (per : ∀ t, f (t+2*π) = f t)
    (hd : ∀ t, HasDerivAt f (d t) t) (hv : ∀ t, |f t| ≤ v)
    (hp : G1 d p s) : G2 f v p s :=
  ⟨G1.build per hd hv hp.val, by rw [show deriv f = d from funext fun t => (hd t).deriv]; exact hp⟩

theorem G2.const (ha : |a| ≤ v) : G2 (fun _ => a) v 0 0 :=
  G2.build (fun _ => rfl) (d := fun _ => 0) (fun t => hasDerivAt_const t a)
    (fun _ => ha) (G1.const (by simp))

theorem G2.add (hf : G2 f v p s) (hg : G2 g u q z) :
    G2 (fun t => f t + g t) (v+u) (p+q) (s+z) :=
  G2.build (fun t => by rw [hf.per,hg.per]) (d := fun t => deriv f t + deriv g t)
    (fun t => (hf.hd t).add (hg.hd t)) (fun t => gain_add_le (hf.val t) (hg.val t))
    (hf.df.add hg.df)

theorem G2.mul (hf : G2 f v p s) (hg : G2 g u q z) :
    G2 (fun t => f t * g t) (v*u) (p*u+v*q) (s*u+p*q+(p*q+v*z)) :=
  G2.build (fun t => by rw [hf.per,hg.per])
    (d := fun t => deriv f t * g t + f t * deriv g t)
    (fun t => (hf.hd t).mul (hg.hd t)) (fun t => gain_mul_le (hf.val t) (hg.val t))
    ((hf.df.mul hg.toG1).add (hf.toG1.mul hg.df))

theorem G2.neg (hf : G2 f v p s) : G2 (fun t => -f t) v p s :=
  G2.build (fun t => by rw [hf.per]) (d := fun t => -deriv f t)
    (fun t => (hf.hd t).neg) (fun t => by rw [abs_neg]; exact hf.val t) hf.df.neg

theorem G2.scale (hf : G2 f v p s) (ha : |a| ≤ b) :
    G2 (fun t => a * f t) (b*v) (b*p) (b*s) :=
  G2.build (fun t => by rw [hf.per]) (d := fun t => a*deriv f t)
    (fun t => (hf.hd t).const_mul a) (fun t => gain_mul_le ha (hf.val t)) (hf.df.scale ha)

theorem G2.adjust (hf : G2 f v p s) (hv : v ≤ a) (hp : p ≤ b) (hs : s ≤ c) :
    G2 f a b c := ⟨hf.toG1.adjust hv hp, hf.df.adjust hp hs⟩

theorem G2.change (hf : G2 f v p s) (h : ∀ t, g t = f t) : G2 g v p s :=
  (funext h).symm ▸ hf

theorem G2.linear {x y : ℝ} (ha : 0 ≤ a) (hb : x^2+y^2 ≤ a^2) :
    G2 (fun t => x*cos t + y*sin t) a a a := by
  let lin := fun t => x*cos t + y*sin t
  let d := fun t => x*(-sin t) + y*cos t
  have hb' (t : ℝ) : |lin t| ≤ a ∧ |d t| ≤ a := by
    have e : lin t ^ 2 + d t ^ 2 = (x^2+y^2)*(cos t ^ 2 + sin t ^ 2) := by
      dsimp [lin,d]; ring
    rw [cos_sq_add_sin_sq, mul_one] at e
    constructor
    · rw [abs_le]
      constructor <;> nlinarith only [ha,hb,e,sq_nonneg (d t)]
    · rw [abs_le]
      constructor <;> nlinarith only [ha,hb,e,sq_nonneg (lin t)]
  refine G2.build (d := d) (fun t => by rw [cos_add_two_pi, sin_add_two_pi])
    (fun t => ((hasDerivAt_cos t).const_mul x).add ((hasDerivAt_sin t).const_mul y))
    (fun t => (hb' t).1) ?_
  refine G1.build (d := fun t => -lin t)
    (fun t => by dsimp [d]; rw [cos_add_two_pi,sin_add_two_pi]) ?_
    (fun t => (hb' t).2) (fun t => by rw [abs_neg]; exact (hb' t).1)
  intro t
  rw [show -lin t = x*(-cos t) + y*(-sin t) by dsimp [lin]; ring]
  exact (((hasDerivAt_sin t).neg).const_mul x).add ((hasDerivAt_cos t).const_mul y)


theorem gain_recip_le {x : ℝ} (ha : 0 < a) (hx : a ≤ x) : |x⁻¹| ≤ a⁻¹ := by
  rw [abs_inv, abs_of_pos (ha.trans_le hx)]
  simpa only [one_div] using one_div_le_one_div_of_le ha hx

theorem G1.recipD (hf : G1 f v p) (ha : 0 < a) (hx : ∀ t, a ≤ f t) (t : ℝ) :
    HasDerivAt (fun y => (f y)⁻¹) (-(deriv f t)*(f t)⁻¹*(f t)⁻¹) t := by
  rw [show -(deriv f t)*(f t)⁻¹*(f t)⁻¹ = -deriv f t / f t ^ 2 by
    rw [div_eq_mul_inv,pow_two,mul_inv_rev,mul_assoc]]
  exact (hf.hd t).inv (ha.trans_le (hx t)).ne'

theorem G1.recip (hf : G1 f v p) (ha : 0 < a) (hx : ∀ t, a ≤ f t) :
    G1 (fun t => (f t)⁻¹) a⁻¹ (p*a⁻¹*a⁻¹) := by
  refine G1.build (fun t => by rw [hf.per]) (d := fun t => -(deriv f t)*(f t)⁻¹*(f t)⁻¹)
    (hf.recipD ha hx) (fun t => gain_recip_le ha (hx t)) ?_
  intro t
  exact gain_mul_le (gain_mul_le (by rw [abs_neg]; exact hf.one t)
    (gain_recip_le ha (hx t))) (gain_recip_le ha (hx t))

theorem G2.recip (hf : G2 f v p s) (ha : 0 < a) (hx : ∀ t, a ≤ f t) :
    G2 (fun t => (f t)⁻¹) a⁻¹ (p*a⁻¹*a⁻¹)
      ((s*a⁻¹+p*(p*a⁻¹*a⁻¹))*a⁻¹+p*a⁻¹*(p*a⁻¹*a⁻¹)) := by
  have hi := hf.toG1.recip ha hx
  exact G2.build (fun t => by rw [hf.per]) (d := fun t => -(deriv f t)*(f t)⁻¹*(f t)⁻¹)
    (hf.toG1.recipD ha hx) hi.val ((hf.df.neg.mul hi).mul hi)

/-- A constant minus a varying radicand, with the square root bounded on both sides. -/
theorem G2.sqrtShift (hf : G2 f v p s) (ha : 0 < a)
    (lo : ∀ t, a ≤ √(c-f t)) (hi : ∀ t, √(c-f t) ≤ b) :
    G2 (fun t => √(c-f t)) b ((1/2)*p*a⁻¹)
      ((1/2)*s*a⁻¹+(1/2)*p*(((1/2)*p*a⁻¹)*a⁻¹*a⁻¹)) := by
  let g := fun t => √(c-f t)
  let d := fun t => (1/2)*(-deriv f t)*(g t)⁻¹
  have hd (t) : HasDerivAt g (d t) t := by
    have hn : 0 < c-f t := sqrt_pos.mp (ha.trans_le (lo t))
    rw [show d t = -deriv f t / (2*g t) by dsimp [d]; rw [div_eq_mul_inv,div_eq_mul_inv,mul_inv_rev]; ring]
    exact ((hf.hd t).const_sub c).sqrt hn.ne'
  have hper (t) : g (t+2*π) = g t := by dsimp [g]; rw [hf.per]
  have hv (t) : |g t| ≤ b := by rw [abs_of_pos (show 0 < g t from ha.trans_le (lo t))]; exact hi t
  have hh : |(1/2:ℝ)| ≤ 1/2 := by norm_num
  have hg : G1 g b ((1/2)*p*a⁻¹) := G1.build hper hd hv
    (fun t => gain_mul_le ((hf.df.neg.scale hh).val t) (gain_recip_le ha (lo t)))
  exact G2.build hper hd hv ((hf.df.neg.scale hh).mul (hg.recip ha lo))

end PhaseScan

#print axioms PhaseScan.gain_mul_le
#print axioms PhaseScan.gain_add_le
#print axioms PhaseScan.G1.build
#print axioms PhaseScan.G1.const
#print axioms PhaseScan.G1.add
#print axioms PhaseScan.G1.mul
#print axioms PhaseScan.G1.neg
#print axioms PhaseScan.G1.scale
#print axioms PhaseScan.G1.adjust
#print axioms PhaseScan.G2.build
#print axioms PhaseScan.G2.const
#print axioms PhaseScan.G2.add
#print axioms PhaseScan.G2.mul
#print axioms PhaseScan.G2.neg
#print axioms PhaseScan.G2.scale
#print axioms PhaseScan.G2.adjust
#print axioms PhaseScan.G2.change
#print axioms PhaseScan.G2.linear
#print axioms PhaseScan.gain_recip_le
#print axioms PhaseScan.G1.recipD
#print axioms PhaseScan.G1.recip
#print axioms PhaseScan.G2.recip
#print axioms PhaseScan.G2.sqrtShift
