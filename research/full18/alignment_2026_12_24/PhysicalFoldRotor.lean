import PhysicalFoldTarget
import PhysicalFoldSource
noncomputable section
open Real Filter Topology
namespace Wedge.Fold.Physical
open Wedge.AnalyticOptics Wedge.Terminal Wedge.Witness
set_option maxHeartbeats 1800000
set_option maxRecDepth 5000

def rotorAccel (w : Full) (i : Fin 3) :=
  (gain w.2 i)⁻¹ • motion w.1.1 w.2 i

theorem rotated_rate (w : Full) (i : Fin 3) :
    HasDerivAt (fun e => rotated (line w e) i 1) (motion w.1.1 w.2 i) 0 := by
  have k (c : ℝ) := hasDerivAt_const (0:ℝ) c
  have aff (a b : ℝ) : HasDerivAt (fun e => a + e*b) b 0 := by
    simpa using (k a).fun_add ((hasDerivAt_id' (0:ℝ)).fun_mul (k b))
  have z : HasDerivAt (fun e => w.1.1 * angular (line w e) i * 1) (w.1.1 * w.2 (idx i 8)) 0 := by
    simp only [mul_one,angular,line]
    simpa only [zero_mul,zero_add] using (k w.1.1).fun_mul (aff (freq i) (w.2 (idx i 8)))
  have x : HasDerivAt (fun e => horizontal (line w e) i) (w.2 (idx i 2)) 0 := aff _ _
  have y : HasDerivAt (fun e => vertical (line w e) i) (w.2 (idx i 5)) 0 := aff _ _
  have h := ((x.fun_mul z.cos).fun_sub (y.fun_mul z.sin)).prodMk
    ((x.fun_mul z.sin).fun_add (y.fun_mul z.cos))
  convert h using 1
  · rfl
  ext <;> simp [motion,rot,quarter,lead,alpha,line,horizontal,vertical,angular,
    show w.1.1 * freq i = freq i*w.1.1 from mul_comm _ _] <;> ring

theorem aperture_rate (w : Full) (i : Fin 3) (hg : 0 < gain w.2 i) :
    HasDerivAt (fun e => aperture (line w e) i) 0 0 := by
  have cr : ContinuousAt (fun e => radial (line w e) i) 0 := by
    simp only [radial,ratio,horizontal,vertical,line]
    fun_prop (disch := simp [hg.ne'])
  have sr : HasDerivAt (fun e : ℝ => e * radial (line w e) i) (radial (line w 0) i) 0 := by
    rw [hasDerivAt_iff_tendsto_slope_zero]
    apply (cr.tendsto.mono_left nhdsWithin_le_nhds).congr'
    filter_upwards [self_mem_nhdsWithin] with e ne
    simp [smul_eq_mul,← mul_assoc,inv_mul_cancel₀ (show e ≠ 0 from ne)]
  have h := (hasDerivAt_const (0:ℝ) (1:ℝ)).fun_sub (sr.fun_mul sr)
  simp only [zero_mul,mul_zero,add_zero,sub_zero] at h
  simp only [aperture,pow_two]
  exact h

theorem rotor_second (w : Full) (i : Fin 3) (hg : 0 < gain w.2 i) :
    Second (fun e => Record.face ((native (line w e)).rotor i) 1) 0
      (rotorRate w i) (rotorAccel w i) := by
  let r := fun e => rotated (line w e) i 1
  have r0 : r 0 = lead i w.1.1 := by
    ext <;> simp [r,rotated,line,angular,horizontal,vertical,lead,mul_comm]
  let a := fun e => aperture (line w e) i
  have a0 : a 0 = 1 := by simp [a,aperture,line]
  have da : HasDerivAt a 0 0 := aperture_rate w i hg
  let v := fun e => ((gain w.2 i)⁻¹ / Real.sqrt (a e)) • r e
  have v0 : v 0 = rotorRate w i := by simp [v,r0,a0,rotorRate]
  refine ⟨v,v0,?_,?_⟩
  · have h := (hasDerivAt_const (0:ℝ) (gain w.2 i)⁻¹).fun_div (da.sqrt (by simp [a0]))
      (by simp [a0])
    have d := h.fun_smul (rotated_rate w i)
    simp only [zero_div,zero_mul,mul_zero,sub_zero,zero_smul,add_zero,a0,Real.sqrt_one,div_one] at d
    exact d
  · have ch : Continuous (fun e => horizontal (line w e) i) := by unfold horizontal line; fun_prop
    have h0 : 0 < horizontal (line w 0) i := by simp [horizontal,line]
    filter_upwards [ch.continuousAt.eventually (lt_mem_nhds h0),
      da.continuousAt.eventually (lt_mem_nhds (show 0 < a 0 by rw [a0]; exact one_pos))]
      with e he ha
    rw [face_eq (line w e) i 1 he hg ha]
    ext <;> simp [v,tilt,a,r,line,div_eq_mul_inv] <;> ring

#print axioms rotated_rate
#print axioms aperture_rate
#print axioms rotor_second
end Wedge.Fold.Physical
