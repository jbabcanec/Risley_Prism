import SnellLaw
import Pairing
import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Analysis.Complex.Basic

/-! The exact ray states in the signed-travel position estimates.
    XY uses the normed product topology. The complex embedding is Euclidean. -/
namespace PhaseScan
open Real
open scoped RealInnerProductSpace
noncomputable section

def cv (v : XY) : ℂ := ⟨v.1,v.2⟩

theorem cv_len (v : XY) : ‖cv v‖ = len v := by
  rw [Complex.norm_def,Complex.normSq_apply]
  rfl

theorem cv_inner (v u : XY) : ⟪cv v, cv u⟫ = dp v u := by
  have hs := real_inner_self_eq_norm_sq (cv v+cv u)
  have e : cv v+cv u=cv (v+u) := rfl
  rw [inner_add_left,inner_add_right,inner_add_right,real_inner_self_eq_norm_sq,
    real_inner_self_eq_norm_sq,real_inner_comm (cv v) (cv u),e,cv_len,cv_len,cv_len,
    len_sq,len_sq,len_sq] at hs
  simp only [dp,Prod.fst_add,Prod.snd_add] at hs ⊢
  linarith only [hs]

theorem cv_step (p q : XY) (s : ℝ) :
    cv (stepVec p s q) = cv p + s • cv q := by
  apply Complex.ext <;> simp [cv,stepVec]

def Glass.W (a : Glass) (x : BeamState) : ℂ := (1/a.h x.q) • cv x.q
def Glass.V (a : Glass) (x : BeamState) (t : ℝ) : ℂ :=
  (1/a.z x.q t) • cv (a.out x.q t)

theorem glass_ray_eq (a : Glass) (x : BeamState) (t : ℝ) :
    cv (a.trace x t).p = cv x.p + (a.travel x t) • a.W x +
      (3+a.G-a.travel x t) • a.V x t := by
  simp only [Glass.trace,Glass.W,Glass.V,cv_step,smul_smul,mul_one_div]

theorem glass_travel_eq {a : Glass} {x : BeamState} {t : ℝ}
    (g : Guarded a x.q t) :
    a.travel x t = (3 + ⟪cv (face a.r t),cv x.p⟫) /
      (1-⟪cv (face a.r t),a.W x⟫) := by
  have hp : 0 < a.h x.q := Real.sqrt_pos.mpr (sub_pos.mpr g.1)
  have den : 1-⟪cv (face a.r t),a.W x⟫ = a.inc x.q t / a.h x.q := by
    rw [Glass.W,real_inner_smul_right,cv_inner,Glass.inc,sub_div,div_self hp.ne']
    ring
  rw [den,cv_inner,Glass.travel,div_div_eq_mul_div]

theorem ray_in_bounds {a : Glass} {x : BeamState} (ha : a.admissible)
    {M Z : ℝ} (hM : len x.q ≤ M) (hZ : 0 < Z) (bound : M^2+Z^2 ≤ 1) :
    Z ≤ a.h x.q ∧ a.h x.q ≤ 1.55 ∧ ‖a.W x‖ ≤ M/Z := by
  have hq := pow_le_pow_left₀ (len_nonneg _) hM 2
  rw [len_sq] at hq
  have hn := ha.1
  have hs : (a.h x.q)^2=a.n^2-dp x.q x.q := Real.sq_sqrt (by nlinarith)
  have hp : 0 < a.h x.q := Real.sqrt_pos.mpr (by nlinarith)
  have hl : Z ≤ a.h x.q := by nlinarith
  refine ⟨hl,?_,?_⟩
  · have h := ha.2.1
    nlinarith [len_sq x.q,sq_nonneg (len x.q)]
  · rw [Glass.W,norm_smul,cv_len,Real.norm_eq_abs,abs_of_pos (by positivity),
      one_div,inv_mul_eq_div]
    exact div_le_div₀ (le_trans (len_nonneg _) hM) hM hZ hl

theorem ray_out_bounds {a : Glass} {x : BeamState} {t M Z : ℝ}
    (g : Guarded a x.q t) (hM : len (a.out x.q t) ≤ M)
    (hZ : 0 < Z) (bound : M^2+Z^2 ≤ 1) :
    Z ≤ a.z x.q t ∧ a.z x.q t ≤ 1 ∧ ‖a.V x t‖ ≤ M/Z := by
  have hq := pow_le_pow_left₀ (len_nonneg _) hM 2
  have hs := g.2.2.2.2.2.1
  rw [← len_sq] at hs
  have hp := g.2.2.2.1
  have hl : Z ≤ a.z x.q t := by nlinarith
  refine ⟨hl,by nlinarith [sq_nonneg (len (a.out x.q t))],?_⟩
  rw [Glass.V,norm_smul,cv_len,Real.norm_eq_abs,abs_of_pos (by positivity),
      one_div,inv_mul_eq_div]
  exact div_le_div₀ (le_trans (len_nonneg _) hM) hM hZ hl

def Glass.exit (a : Glass) (x : BeamState) (t : ℝ) : ℂ :=
  cv x.p + a.travel x t • a.W x

theorem physical_signed_lengths {a b c : Glass} (ha : a.admissible)
    (hb : b.admissible) (hc : c.admissible) {x : BeamState}
    (hp : len x.p ≤ 7.4) (hx : len x.q ≤ 0.05)
    (gap : a.G=b.G) (lo : 0.5 ≤ a.G) (hi : a.G ≤ 15) (t : Motor) :
    let y := a.trace x t.1
    let z := b.trace y t.2.1
    (0 ≤ a.travel x t.1 ∧ a.travel x t.1 ≤ 5.5 ∧ ‖a.exit x t.1‖ ≤ 7.7) ∧
    len y.p ≤ 11.9 ∧
    (-0.95 ≤ b.travel y t.2.1 ∧ b.travel y t.2.1 ≤ 7.47 ∧ ‖b.exit y t.2.1‖ ≤ 13.8) ∧
    len z.p ≤ 21.7 ∧
    (-4.84 ≤ c.travel z t.2.2 ∧ c.travel z t.2.2 ≤ 12 ∧ ‖c.exit z t.2.2‖ ≤ 27.7) := by
  intro y z
  obtain ⟨ga,h₁,gb,h₂,gc,_⟩ := snell_prior ha hb hc hx t
  change len y.q ≤ 0.238 at h₁
  change len z.q ≤ 0.445 at h₂
  change Guarded b y.q t.2.1 at gb
  change Guarded c z.q t.2.2 at gc
  have f (a : Glass) (ha : a.admissible) (s : ℝ) : ‖cv (face a.r s)‖ ≤ 0.325 := by
    rw [cv_len,face_len ha.2.2.1]
    exact ha.2.2.2
  have p₂ := glass_ray_eq b y t.2.1
  rw [← gap] at p₂
  have h := snell_position_table (p₁ := cv x.p) (p₂ := cv y.p) (p₃ := cv z.p)
    (by rw [cv_len]; exact hp) lo hi (f a ha t.1) (f b hb t.2.1) (f c hc t.2.2)
    (ray_in_bounds ha (x := x) hx (Z := 0.998) (by norm_num) (by norm_num)).2.2
    (ray_in_bounds hb (x := y) h₁ (Z := 0.971) (by norm_num) (by norm_num)).2.2
    (ray_in_bounds hc (x := z) h₂ (Z := 0.895) (by norm_num) (by norm_num)).2.2
    (ray_out_bounds (x := x) ga h₁ (Z := 0.971) (by norm_num) (by norm_num)).2.2
    (ray_out_bounds (x := y) gb h₂ (Z := 0.895) (by norm_num) (by norm_num)).2.2
    (glass_travel_eq (x := x) ga) (glass_travel_eq (x := y) gb)
    (glass_travel_eq (x := z) gc) (glass_ray_eq a x t.1) p₂
  rw [cv_len,cv_len] at h
  exact h

end
end PhaseScan

#print axioms PhaseScan.cv_len
#print axioms PhaseScan.cv_inner
#print axioms PhaseScan.cv_step
#print axioms PhaseScan.glass_ray_eq
#print axioms PhaseScan.glass_travel_eq
#print axioms PhaseScan.ray_in_bounds
#print axioms PhaseScan.ray_out_bounds
#print axioms PhaseScan.physical_signed_lengths
