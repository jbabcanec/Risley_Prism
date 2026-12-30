import PhysicalFoldResidual
noncomputable section
open Real Filter Topology Set
namespace Wedge.Fold.Physical
open Wedge.AnalyticOptics Wedge.Terminal Wedge.Witness
set_option maxHeartbeats 2000000
set_option maxRecDepth 5000

theorem zero_slope {q : ℝ → Plane} {x : Plane} {c : ℝ → ℝ}
    (dq : HasDerivAt q x 0) (q0 : q 0 = 0) (cc : ContinuousAt c 0) :
    HasDerivAt (fun e => c e • q e) (c 0 • x) 0 := by
  rw [hasDerivAt_iff_tendsto_slope_zero] at dq ⊢
  have h := (cc.tendsto.mono_left nhdsWithin_le_nhds).smul dq
  simp only [zero_add,q0,sub_zero,smul_zero] at h ⊢
  apply h.congr'
  exact Filter.Eventually.of_forall fun e => smul_comm (c e) e⁻¹ (q e)

theorem axis_slope {v : ℝ → Plane} (h : ContinuousAt v 0) :
    HasDerivAt (fun e : ℝ => e • v e) (v 0) 0 := by
  rw [hasDerivAt_iff_tendsto_slope_zero]
  apply (h.tendsto.mono_left nhdsWithin_le_nhds).congr'
  filter_upwards [self_mem_nhdsWithin] with e ne
  simp only [zero_add,zero_smul,sub_zero,inv_smul_smul₀ (show e ≠ 0 from ne)]

def push (n : ℝ) (x u : Plane) : Plane := x + (n-1) • u
def drift (n l : ℝ) (p x u : Plane) : Plane :=
  p + (3/n) • x + l • push n x u

theorem stage_velocity (a : ℝ → StageInput) (n l : ℝ) (n0 : 0 < n)
    (hn : ∀ e, (a e).n = n) (hl : ∀ e, (a e).ell = l)
    (q0 : (a 0).q = 0) (u0 : (a 0).u = 0)
    {p x u : Plane}
    (dp : HasDerivAt (fun e => (a e).p) p 0)
    (dq : HasDerivAt (fun e => (a e).q) x 0)
    (du : HasDerivAt (fun e => (a e).u) u 0) :
    (a 0).Q = 0 ∧ HasDerivAt (fun e => (a e).Q) (push n x u) 0 ∧
      HasDerivAt (fun e => (a e).y) (drift n l p x u) 0 := by
  have hh : (a 0).H = n := by
    simp only [StageInput.H,StageInput.glass,hn,q0,dot]
    simp [← pow_two,Real.sqrt_sq n0.le]
  have hd : (a 0).D = 1 := by simp [StageInput.D,u0,dot]
  have hP : (a 0).P = n := by simp [StageInput.P,hh,u0,dot]
  have he : (a 0).E = 1 := by
    simp [StageInput.E,StageInput.discr,hP,hd,hn]
  have hz : (a 0).Z = 1 := by simp [StageInput.Z,hh,hP,he,hd]
  have ht : (a 0).t = 0 := by simp [StageInput.t,u0,dot]
  have hc := dp.continuousAt
  have qc := dq.continuousAt
  have uc := du.continuousAt
  have cH : ContinuousAt (fun e => (a e).H) 0 := by
    simp only [StageInput.H,StageInput.glass,hn,dot]
    fun_prop
  have cD : ContinuousAt (fun e => (a e).D) 0 := by
    simp only [StageInput.D,dot]
    fun_prop
  have cP : ContinuousAt (fun e => (a e).P) 0 := by
    simp only [StageInput.P,dot]
    fun_prop
  have cE : ContinuousAt (fun e => (a e).E) 0 := by
    simp only [StageInput.E,StageInput.discr,hn]
    fun_prop
  have cZ : ContinuousAt (fun e => (a e).Z) 0 :=
    cH.sub ((cP.sub cE).div cD (by rw [hd]; exact one_ne_zero))
  have cr : ContinuousAt (fun e => (a e).r) 0 := by
    simp only [StageInput.r,inside]
    fun_prop (disch := rw [hh]; exact n0.ne')
  have ct : ContinuousAt (fun e => (a e).t) 0 := by
    simp only [StageInput.t,StageInput.den,dot,advance]
    fun_prop (disch := simp [u0,hh,n0.ne'])
  have hQ : (a 0).Q = 0 := by simp [StageInput.Q,advance,q0,u0]
  have dQ : HasDerivAt (fun e => (a e).Q) (push n x u) 0 := by
    have j := dq.add (zero_slope du u0 (cH.sub cZ))
    simp only [Pi.sub_apply,hh,hz] at j
    exact j
  have dr : HasDerivAt (fun e => (a e).r) (n⁻¹ • x) 0 := by
    have j := zero_slope dq q0 (cH.inv₀ (by rw [hh]; exact n0.ne'))
    have eq : (fun e => (a e).r) = fun e => (a e).H⁻¹ • (a e).q := by
      funext e
      ext <;> simp [StageInput.r,inside,div_eq_inv_mul]
    rw [eq]
    simpa only [Pi.inv_apply,hh] using j
  have dw : HasDerivAt (fun e => inside (a e).Q (a e).Z) (push n x u) 0 := by
    have j := zero_slope dQ hQ (cZ.inv₀ (by rw [hz]; exact one_ne_zero))
    have eq : (fun e => inside (a e).Q (a e).Z) = fun e => (a e).Z⁻¹ • (a e).Q := by
      funext e
      ext <;> simp [inside,div_eq_inv_mul]
    rw [eq]
    simpa only [Pi.inv_apply,hz,inv_one,one_smul] using j
  have cl : ContinuousAt (fun e => (a e).innerLength) 0 :=
    continuousAt_const.add ct
  have co : ContinuousAt (fun e => (a e).outerLength) 0 := by
    simp only [StageInput.outerLength,hl]
    exact continuousAt_const.sub ct
  have hr : (a 0).r = 0 := by simp [StageInput.r,inside,q0]
  have hw : inside (a 0).Q (a 0).Z = 0 := by simp [inside,hQ]
  refine ⟨hQ,dQ,?_⟩
  have j := (dp.add (zero_slope dr hr cl)).add (zero_slope dw hw co)
  have cl0 : (a 0).innerLength = 3 := by simp [StageInput.innerLength,ht]
  have co0 : (a 0).outerLength = l := by simp [StageInput.outerLength,ht,hl]
  simp only [cl0,co0,smul_smul,← div_eq_mul_inv] at j
  exact j

#print axioms zero_slope
#print axioms axis_slope
#print axioms stage_velocity
end Wedge.Fold.Physical
