import PhysicalFoldSplit
import PhysicalFoldVelocity
noncomputable section
open Real Filter Topology Set
namespace Wedge.Fold.Physical
open Wedge.AnalyticOptics Wedge.Terminal Wedge.Witness
set_option maxHeartbeats 1700000
set_option maxRecDepth 5000

def launch (x : Coord) : Plane := (x 16,x 17)
def beta (x : Coord) : Plane := (x 0,x 1)
def originRate (x : Coord) := (-length0 x) • launch x + (6:ℝ) • launch x
def rotorRate (w : Full) (i : Fin 3) := (gain w.2 i)⁻¹ • lead i w.1.1

theorem entry_rate (w : Full) :
    HasDerivAt (fun e => Record.entry (native (line w e))) (originRate w.2) 0 := by
  let b := fun e : ℝ => (-length0 w.2) • launch w.2 + e • beta w.2
  have bc : ContinuousAt b 0 := by unfold b; fun_prop
  have off : HasDerivAt (fun e => (native (line w e)).offset) ((-length0 w.2) • launch w.2) 0 := by
    have h := (hasDerivAt_const (0:ℝ) ((1:ℝ),(0:ℝ))).add (axis_slope bc)
    have e0 : b 0 = (-length0 w.2) • launch w.2 := by simp [b]
    rw [e0,zero_add] at h
    apply h.congr_of_eventuallyEq
    apply Filter.Eventually.of_forall
    intro e
    ext <;> simp [native,line,q,launch,beta,b] <;> ring
  let v := fun e => (Real.sqrt (air (line w e)))⁻¹ • launch w.2
  have a : air (line w 0) = 1 := by simp [line,air,q,dot]
  have vc : ContinuousAt v 0 := by
    have c := air_cont
    have l := (line_analytic w 0).continuousAt
    have nz : Real.sqrt (air (line w 0)) ≠ 0 := by simp [a]
    exact (((c.continuousAt.comp l).sqrt.inv₀ nz).smul continuousAt_const)
  have ds : HasDerivAt (fun e => Record.slope (native (line w e))) (launch w.2) 0 := by
    have e0 : v 0 = launch w.2 := by simp [v,a]
    have h := axis_slope vc
    rw [e0] at h
    apply h.congr_of_eventuallyEq
    apply Filter.Eventually.of_forall
    intro e
    ext <;> simp [Record.slope,native,Real.tan_arctan,line,q,v,launch,div_eq_mul_inv] <;> ring
  exact off.add (ds.const_smul (6:ℝ))

theorem beam_rate (w : Full) :
    HasDerivAt (fun e => Record.momentum (native (line w e))) (launch w.2) 0 := by
  have a : 0 < air (line w 0) := by simp [line,air,q,dot]
  have h := (axis_slope (show ContinuousAt (fun _ : ℝ => launch w.2) 0 from continuousAt_const))
  apply h.congr_of_eventuallyEq
  have c := air_cont.continuousAt.comp (line_analytic w 0).continuousAt
  filter_upwards [c.eventually (lt_mem_nhds a)] with e he
  have hh := beam (w := line w e) he
  rw [pack,unpack_packNative] at hh
  exact hh

theorem rotor_rate (w : Full) (i : Fin 3) (hg : 0 < gain w.2 i) :
    HasDerivAt (fun e => Record.face ((native (line w e)).rotor i) 1) (rotorRate w i) 0 := by
  let r := fun e => rotated (line w e) i 1
  have c : Continuous r := by unfold r rotated line angular horizontal vertical; fun_prop
  have r0 : r 0 = lead i w.1.1 := by
    ext <;> simp [r,rotated,line,angular,horizontal,vertical,lead,mul_comm]
  let a := fun e => aperture (line w e) i
  have a0 : a 0 = 1 := by simp [a,aperture,line]
  have ac : ContinuousAt a 0 := by
    simp only [a,aperture,radial,ratio,horizontal,vertical,line]
    fun_prop (disch := simp [hg.ne'])
  let v := fun e => ((gain w.2 i)⁻¹ / Real.sqrt (a e)) • r e
  have vc : ContinuousAt v 0 :=
    (continuousAt_const.div ac.sqrt (by simp [a0])).smul c.continuousAt
  have v0 : v 0 = rotorRate w i := by simp [v,r0,a0,rotorRate]
  have h := axis_slope vc
  rw [v0] at h
  apply h.congr_of_eventuallyEq
  have ch : Continuous (fun e => horizontal (line w e) i) := by unfold horizontal line; fun_prop
  have h0 : 0 < horizontal (line w 0) i := by simp [horizontal,line]
  filter_upwards [ch.continuousAt.eventually (lt_mem_nhds h0),
    ac.eventually (lt_mem_nhds (show 0 < a 0 by rw [a0]; exact one_pos))] with e he ha
  rw [face_eq (line w e) i 1 he hg ha]
  ext <;> simp [v,tilt,a,r,line,div_eq_mul_inv] <;> ring

#print axioms entry_rate
#print axioms beam_rate
#print axioms rotor_rate
end Wedge.Fold.Physical
