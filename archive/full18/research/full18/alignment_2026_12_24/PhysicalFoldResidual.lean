import PhysicalFoldFace
noncomputable section
open Real Filter Topology Set
namespace Wedge.Fold.Physical
open Wedge.AnalyticOptics Wedge.Terminal Wedge.Witness
set_option maxHeartbeats 2000000
set_option maxRecDepth 6000

variable (t : ℝ)
theorem length_analytic :
    AnalyticAt ℝ (fun w : Full => length0 w.2) (center t) := by
  have h₀ : (center t).2 11 ≠ 0 := show (4/3:ℝ) ≠ 0 by norm_num
  have h₁ : (center t).2 12 ≠ 0 := show (7/5:ℝ) ≠ 0 by norm_num
  have h₂ : (center t).2 13 ≠ 0 := show (3/2:ℝ) ≠ 0 by norm_num
  have a := (const_analytic t 3).div (coordinate t 11) h₀
  have b := (const_analytic t 3).div (coordinate t 12) h₁
  have c := (const_analytic t 3).div (coordinate t 13) h₂
  have d := (const_analytic t 6).add ((const_analytic t 2).mul (coordinate t 14))
  exact (((d.add (coordinate t 15)).add a).add b).add c

theorem inputs (τ : ℝ) : Scanner.Inputs (fun w => Record.snapshot (native w) τ) (center t) := by
  have h₁ := (scale_analytic t).mul (coordinate t 16)
  have h₂ := (scale_analytic t).mul (coordinate t 17)
  have hq : AnalyticAt ℝ q (center t) := h₁.prod h₂
  have ha : AnalyticAt ℝ air (center t) := (const_analytic t 1).sub (dotAnalytic hq hq)
  have hs : AnalyticAt ℝ (fun w => Record.slope (native w)) (center t) := by
    have e : (fun w => Record.slope (native w)) = fun w => inside (q w) (Real.sqrt (air w)) := by
      funext w
      simp only [Record.slope,native,Real.tan_arctan,inside]
    rw [e]
    exact insideAnalytic hq (sqrtAnalytic ha (air_pos t)) (Real.sqrt_pos.mpr (air_pos t)).ne'
  have hm : AnalyticAt ℝ (fun w => Record.momentum (native w)) (center t) := by
    apply hq.congr
    filter_upwards [ha.continuousAt.eventually (lt_mem_nhds (air_pos t))] with w hw
    have h := beam (w := w) hw
    rw [pack,unpack_packNative] at h
    exact h.symm
  have e := (scale_analytic t).pow 2
  have off : AnalyticAt ℝ (fun w => (native w).offset) (center t) :=
    (((const_analytic t 1).sub ((length_analytic t).mul h₁)).add (e.mul (coordinate t 0))).prod
      (((const_analytic t 0).sub ((length_analytic t).mul h₂)).add (e.mul (coordinate t 1)))
  exact ⟨advanceAnalytic off (const_analytic t 6) hs,hm,
    face_analytic t 0 τ,face_analytic t 1 τ,face_analytic t 2 τ,
    coordinate t 11,coordinate t 12,coordinate t 13,coordinate t 14,coordinate t 15⟩

theorem trace_analytic (time : Fin 9 → ℝ) :
    AnalyticAt ℝ (fun w => Record.trace time (pack w)) (center t) := by
  have h := center_mem t time
  change Record.Admissible time (Record.unpack (pack (center t))) at h
  rw [pack,unpack_packNative] at h
  simp only [Record.trace,pack,unpack_packNative]
  exact AnalyticAt.pi (f := fun k w => (Record.snapshot (native w) (time k)).screen)
    (fun k => Scanner.screenAnalytic (inputs t (time k)) (h.strict k))

theorem lead_analytic (i : Fin 3) (τ : ℝ) :
    AnalyticAt ℝ (fun w : Full => lead i (w.1.1*τ)) (center t) := by
  have z := (const_analytic t (freq i)).mul ((speed_analytic t).mul (const_analytic t τ))
  have c := Real.analyticAt_cos.comp z
  have s := Real.analyticAt_sin.comp z
  have y := const_analytic t (((i.val:ℝ)+1)/10)
  exact (c.sub (y.mul s)).prod (s.add (y.mul c))

theorem base_analytic (time : Fin 9 → ℝ) :
    AnalyticAt ℝ (fun w : Full => base time w.1) (center t) := by
  apply AnalyticAt.pi (f := fun k (w : Full) => base time w.1 k)
  intro k
  simp only [base,Fin.sum_univ_three]
  have h := (lead_analytic t 0 (time k)).add (lead_analytic t 1 (time k))
  exact ((const_analytic t 1).prod (const_analytic t 0)).add
    ((scale_analytic t).smul (h.add (lead_analytic t 2 (time k))))

theorem residual_analytic (time : Fin 9 → ℝ) : AnalyticAt ℝ (residual time) (center t) :=
  (trace_analytic t time).sub (base_analytic t time)

#print axioms inputs
#print axioms trace_analytic
#print axioms base_analytic
#print axioms residual_analytic
end Wedge.Fold.Physical
