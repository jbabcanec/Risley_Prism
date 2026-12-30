import SnellDerivative
import SnellAnalytic
import AngleDegree
import GlassBounds

/-! Bounded continuous angle corrections for the three normalized momentum
columns. Travel may be signed. The hypotheses impose no cut on the motors. -/
namespace PhaseScan
open Real
open scoped RealInnerProductSpace
noncomputable section

private theorem cont_dp {u v : Motor → XY} (hu : Continuous u) (hv : Continuous v) :
    Continuous (fun x => dp (u x) (v x)) :=
  (hu.fst.mul hv.fst).add (hu.snd.mul hv.snd)

private theorem cont_face {θ : Motor → ℝ} (h : Continuous θ) (r : ℝ) :
    Continuous (fun x => face r (θ x)) :=
  (continuous_const.mul (Real.continuous_cos.comp h)).prodMk (continuous_const.mul (Real.continuous_sin.comp h))

private theorem cont_stage (a : Glass) {q : Motor → XY} {θ : Motor → ℝ}
    (hq : Continuous q) (ht : Continuous θ) :
    Continuous (fun x => a.out (q x) (θ x)) ∧
    Continuous (fun x => a.h (q x)) ∧
    Continuous (fun x => √(a.disc (q x) (θ x))) ∧
    Continuous (fun x => a.k (q x) (θ x)) := by
  have hf := cont_face ht a.r
  have hh : Continuous (fun x => a.h (q x)) :=
    (continuous_const.sub (cont_dp hq hq)).sqrt
  have hi : Continuous (fun x => a.inc (q x) (θ x)) := hh.sub (cont_dp hf hq)
  have hs : Continuous (fun x => √(a.disc (q x) (θ x))) :=
    ((hi.pow 2).sub continuous_const).sqrt
  have hk : Continuous (fun x => a.k (q x) (θ x)) :=
    (hi.sub hs).div_const _
  exact ⟨(hq.fst.add (hk.mul hf.fst)).prodMk (hq.snd.add (hk.mul hf.snd)),hh,hs,hk⟩

private theorem start_direction (a : Glass) {q : Motor → XY} {θ : Motor → ℝ}
    (hq : Continuous q) (ht : Continuous θ) (g : ∀ x, Guarded a (q x) (θ x)) :
    let T := fun x => a.startT (q x) (θ x)
    Continuous T ∧ Follows θ T := by
  have hf : Continuous (fun x => faceTangent (θ x)) := (Real.continuous_sin.comp ht).neg.prodMk (Real.continuous_cos.comp ht)
  have hr : Continuous (fun x => radial (θ x)) := (Real.continuous_cos.comp ht).prodMk (Real.continuous_sin.comp ht)
  have hs := (cont_stage a hq ht).2.2.1
  have hc : Continuous (fun x => a.startT (q x) (θ x)) :=
    hf.add (((continuous_const.mul (cont_dp hf hq)).div hs
      (fun x => (Real.sqrt_pos.mpr (g x).2.2.1).ne')).smul hr)
  refine ⟨hc,follows_step (follows_tangent θ) hf hc ?_⟩
  intro x
  change 0 < dp (faceTangent (θ x)) (a.startT (q x) (θ x))
  have e (s : ℝ) : dp (faceTangent (θ x))
      (faceTangent (θ x) + s • radial (θ x)) = 1 := by
    simp only [dp,faceTangent,radial,Prod.fst_add,Prod.snd_add,Prod.smul_fst,
      Prod.smul_snd,smul_eq_mul]
    linear_combination Real.sin_sq_add_cos_sq (θ x)
  rw [Glass.startT,e]
  exact one_pos

private theorem prop_positive {a : Glass} (ha : a.admissible) {q T : XY} {t : ℝ}
    (g : Guarded a q t) (h₀ : len q ≤ 0.445) (h₁ : len (a.out q t) ≤ 0.6935)
    (hT : 0 < len T) : 0 < dp T (a.propT q t T) := by
  let v : BeamState := ⟨0,q⟩
  obtain ⟨_,hh,hw⟩ := ray_in_bounds (x := v) ha h₀
    (show (0:ℝ) < 0.89 by norm_num) (by norm_num)
  obtain ⟨hz,_,_⟩ := ray_out_bounds (x := v) g h₁
    (show (0:ℝ) < 0.72 by norm_num) (by norm_num)
  change a.h q ≤ 1.55 at hh
  change 0.72 ≤ a.z q t at hz
  have d := dp_bound (face a.r t) (a.out q t)
  rw [face_len ha.2.2.1] at d
  have u := d.trans (mul_le_mul ha.2.2.2 h₁ (len_nonneg _) (by norm_num))
  have hs : 0.49 ≤ √(a.disc q t) := by linarith only [g.2.2.2.2.2.2,hz,u]
  have hp : 0 < √(a.disc q t) := Real.sqrt_pos.mpr g.2.2.1
  have hk : a.k q t ≤ 0.83 := by unfold Glass.z at hz; linarith only [hz,hh]
  have hw' : ‖a.W v‖ ^ 2 ≤ 0.25 := by
    nlinarith only [hw,norm_nonneg (a.W v)]
  have gain : 0 < 1 - a.k q t * ‖a.W v‖ ^ 2 / (4 * √(a.disc q t)) := by
    rw [sub_pos,div_lt_iff₀ (by positivity)]
    linarith only [hs,mul_le_mul hk hw' (sq_nonneg _) (by norm_num)]
  have e : cv (a.faceB q t) = a.W v + a.r • cv (radial t) := by
    apply Complex.ext <;> simp [cv,Glass.faceB,Glass.W,raySlope,v,face,radial]
  have step : cv (a.propT q t T) = cv T +
      (a.r * a.k q t / √(a.disc q t) * ⟪a.W v + a.r • cv (radial t),cv T⟫) •
        cv (radial t) := by
    rw [← e,cv_inner]
    exact cv_step T (radial t) _
  have bound := snell_momentum hp g.2.2.2.2.1 step
  rw [real_inner_comm,cv_inner,cv_len] at bound
  exact lt_of_lt_of_le (mul_pos gain (sq_pos_of_pos hT)) bound

private theorem prop_direction {a : Glass} (ha : a.admissible)
    {q T : Motor → XY} {θ φ : Motor → ℝ}
    (hq : Continuous q) (ht : Continuous θ) (g : ∀ x, Guarded a (q x) (θ x))
    (h₀ : ∀ x, len (q x) ≤ 0.445) (h₁ : ∀ x, len (a.out (q x) (θ x)) ≤ 0.6935)
    (d : Continuous T ∧ Follows φ T) :
    let U := fun x => a.propT (q x) (θ x) (T x)
    Continuous U ∧ Follows φ U := by
  obtain ⟨_,hh,hs,hk⟩ := cont_stage a hq ht
  have hr : Continuous (fun x => radial (θ x)) := (Real.continuous_cos.comp ht).prodMk (Real.continuous_sin.comp ht)
  have hB : Continuous (fun x => a.faceB (q x) (θ x)) :=
    ((continuous_const.div hh
      (fun x => (Real.sqrt_pos.mpr (sub_pos.mpr (g x).1)).ne')).smul hq).add (cont_face ht a.r)
  have hc : Continuous (fun x => a.propT (q x) (θ x) (T x)) :=
    d.1.add ((((continuous_const.mul hk).div hs
      (fun x => (Real.sqrt_pos.mpr (g x).2.2.1).ne')).mul (cont_dp hB d.1)).smul hr)
  refine ⟨hc,follows_step d.2 d.1 hc ?_⟩
  intro x
  apply prop_positive ha (g x) (h₀ x) (h₁ x)
  obtain ⟨_,_,_,_,e⟩ := d.2
  obtain ⟨r,hr,he⟩ := e x
  rw [he,face_len hr.le]
  exact hr

private theorem terminal_directions {a b c : Glass} (ha : a.admissible)
    (hb : b.admissible) (hc : c.admissible) {v : BeamState} (hv : len v.q ≤ 0.05) :
    let y : Motor → BeamState := fun t => a.trace v t.1
    let z : Motor → BeamState := fun t => b.trace (y t) t.2.1
    let A := fun t : Motor => c.propT (z t).q t.2.2 (b.propT (y t).q t.2.1 (a.startT v.q t.1))
    let B := fun t : Motor => c.propT (z t).q t.2.2 (b.startT (y t).q t.2.1)
    let C := fun t : Motor => c.startT (z t).q t.2.2
    (Continuous A ∧ Follows (fun t : Motor => t.1) A) ∧
    (Continuous B ∧ Follows (fun t : Motor => t.2.1) B) ∧
    (Continuous C ∧ Follows (fun t : Motor => t.2.2) C) := by
  let y : Motor → BeamState := fun t => a.trace v t.1
  let z : Motor → BeamState := fun t => b.trace (y t) t.2.1
  have s : Continuous (fun t : Motor => t.1) := continuous_fst
  have t : Continuous (fun t : Motor => t.2.1) := continuous_snd.fst
  have u : Continuous (fun t : Motor => t.2.2) := continuous_snd.snd
  have x : Continuous (fun _ : Motor => v.q) := continuous_const
  have cy : Continuous (fun t => (y t).q) := (cont_stage a x s).1
  have cz : Continuous (fun t => (z t).q) := (cont_stage b cy t).1
  have h := snell_prior ha hb hc hv
  have ga := fun p => (h p).1
  have gb := fun p => (h p).2.2.1
  have gc := fun p => (h p).2.2.2.2.1
  have ny (p : Motor) : len (y p).q ≤ 0.445 :=
    (h p).2.1.trans (by norm_num)
  have nz := fun p => (h p).2.2.2.1
  have no := fun p => (h p).2.2.2.2.2
  have da := start_direction a x s ga
  have db := start_direction b cy t gb
  have dab := prop_direction hb cy t gb ny (fun p => (nz p).trans (by norm_num)) da
  exact ⟨prop_direction hc cz u gc nz no dab,prop_direction hc cz u gc nz no db,
    start_direction c cz u gc⟩

theorem momentum_continuous {a b c : Glass} (ha : a.admissible)
    (hb : b.admissible) (hc : c.admissible) {v : BeamState} (hv : len v.q ≤ 0.05) :
    let y : Motor → BeamState := fun t => a.trace v t.1
    let z : Motor → BeamState := fun t => b.trace (y t) t.2.1
    Continuous (fun t : Motor => c.propT (z t).q t.2.2
      (b.propT (y t).q t.2.1 (a.startT v.q t.1))) ∧
    Continuous (fun t : Motor => c.propT (z t).q t.2.2 (b.startT (y t).q t.2.1)) ∧
    Continuous (fun t : Motor => c.startT (z t).q t.2.2) := by
  obtain ⟨A,B,C⟩ := terminal_directions ha hb hc hv
  exact ⟨A.1,B.1,C.1⟩

/-- The normalized momentum columns have bounded angular deviations
from their own motor angles on the whole universal cover. -/
theorem momentum_angles {a b c : Glass} (ha : a.admissible)
    (hb : b.admissible) (hc : c.admissible) {v : BeamState} (hv : len v.q ≤ 0.05) :
    let y : Motor → BeamState := fun t => a.trace v t.1
    let z : Motor → BeamState := fun t => b.trace (y t) t.2.1
    Follows (fun t : Motor => t.1) (fun t => c.propT (z t).q t.2.2
      (b.propT (y t).q t.2.1 (a.startT v.q t.1))) ∧
    Follows (fun t : Motor => t.2.1) (fun t => c.propT (z t).q t.2.2 (b.startT (y t).q t.2.1)) ∧
    Follows (fun t : Motor => t.2.2) (fun t => c.startT (z t).q t.2.2) := by
  obtain ⟨A,B,C⟩ := terminal_directions ha hb hc hv
  exact ⟨A.2,B.2,C.2⟩

end
end PhaseScan

#print axioms PhaseScan.momentum_continuous
#print axioms PhaseScan.momentum_angles

