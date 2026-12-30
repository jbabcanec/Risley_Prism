import PhysicalFoldInputRates
import PhysicalFoldSecond
noncomputable section
open Real Filter Topology
namespace Wedge.Fold.Physical
open Wedge.AnalyticOptics Wedge.Terminal Wedge.Witness
set_option maxHeartbeats 1600000

theorem q_second (w : Full) :
    Second (fun e => q (line w e)) 0 (launch w.2) 0 := by
  refine ⟨fun _ => launch w.2,rfl,hasDerivAt_const _ _,?_⟩
  exact Filter.Eventually.of_forall fun e => by rw [zero_add]; rfl

theorem momentum_second (w : Full) :
    Second (fun e => Record.momentum (native (line w e))) 0 (launch w.2) 0 := by
  apply (q_second w).congr
  have a : 0 < air (line w 0) := by simp [line,air,q,dot]
  have c := air_cont.continuousAt.comp (line_analytic w 0).continuousAt
  filter_upwards [c.eventually (lt_mem_nhds a)] with e he
  have eq := beam (w := line w e) he
  rwa [pack,unpack_packNative] at eq

theorem entry_second (w : Full) :
    Second (fun e => Record.entry (native (line w e))) ((1:ℝ),(0:ℝ))
      (originRate w.2) (beta w.2) := by
  have offset : Second (fun e => (native (line w e)).offset) ((1:ℝ),(0:ℝ))
      ((-length0 w.2) • launch w.2) (beta w.2) := by
    refine ⟨fun e => (-length0 w.2) • launch w.2 + e • beta w.2,by simp,?_,?_⟩
    · have k := (hasDerivAt_const (0:ℝ) ((-length0 w.2) • launch w.2)).fun_add
        (axis_slope (show ContinuousAt (fun _ : ℝ => beta w.2) 0 from continuousAt_const))
      rw [zero_add] at k
      exact k
    · apply Filter.Eventually.of_forall
      intro e
      ext <;> simp [native,line,q,launch,beta] <;> ring
  have a : air (line w 0) = 1 := by simp [line,air,q,dot]
  have c := q_second w
  have da : HasDerivAt (fun e => air (line w e)) 0 0 := by
    have k := (hasDerivAt_const (0:ℝ) (1:ℝ)).fun_sub
      (axial_dot c.val c.val c.deriv c.deriv)
    rw [sub_zero] at k
    exact k
  have dz := da.sqrt (show air (line w 0) ≠ 0 by simp [a])
  rw [zero_div] at dz
  have h := c.inside dz (by simp [a])
  simp only [a,Real.sqrt_one,inv_one,one_smul] at h
  have s : Second (fun e => Record.slope (native (line w e))) 0 (launch w.2) 0 := by
    apply h.congr
    exact Filter.Eventually.of_forall fun e => by
      simp only [Record.slope,native,Real.tan_arctan,inside]
  have k := offset.advance s (hasDerivAt_const (0:ℝ) (6:ℝ))
  simp only [smul_zero,zero_smul,add_zero] at k
  exact k

#print axioms q_second
#print axioms momentum_second
#print axioms entry_second
end Wedge.Fold.Physical
