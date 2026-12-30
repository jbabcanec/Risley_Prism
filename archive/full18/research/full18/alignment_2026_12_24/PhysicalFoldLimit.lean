import PhysicalFoldCombine
import PhysicalFoldQuadratic
noncomputable section
open Filter Topology
namespace Wedge.Fold.Physical
open Wedge.AnalyticOptics
set_option maxHeartbeats 2200000
set_option maxRecDepth 6000

theorem scanner_second (w : Full) (hn : ∀ i, 0 < glass w.2 i)
    (hg : ∀ i, 0 < gain w.2 i) :
    Second (fun e => (Record.snapshot (native (line w e)) 1).screen)
      spot0 (∑ i : Fin 3, lead i w.1.1) (limitMap w.1.1 w.2) := by
  let s := fun e => Record.snapshot (native (line w e)) 1
  obtain ⟨dq₁,dp₁⟩ := stage_second (fun e => (s e).one) (w.2 11) (w.2 14) (hn 0)
    (fun _ => rfl) (fun _ => rfl) (entry_second w) (momentum_second w)
    (rotor_second w 0 (hg 0))
  obtain ⟨dq₂,dp₂⟩ := stage_second (fun e => (s e).two) (w.2 12) (w.2 14) (hn 1)
    (fun _ => rfl) (fun _ => rfl) dp₁ dq₁ (rotor_second w 1 (hg 1))
  have last := stage_second (fun e => (s e).three) (w.2 13) (w.2 15) (hn 2)
    (fun _ => rfl) (fun _ => rfl) dp₂ dq₂ (rotor_second w 2 (hg 2))
  rw [← triple_lead w hg,← acceleration_eq w hn hg]
  exact last.2

theorem limiting_value (w : Full) (hn : ∀ i, 0 < glass w.2 i)
    (hg : ∀ i, 0 < gain w.2 i) {H : Full → Plane}
    (hc : ContinuousAt H (eraseE w))
    (eq : ∀ᶠ y in 𝓝 (eraseE w), single y = y.1.2^2 • H y) :
    H (eraseE w) = limitMap w.1.1 w.2 := by
  obtain ⟨r,r0,d,e⟩ := scanner_second w hn hg
  have l : Tendsto (line w) (𝓝 0) (𝓝 (eraseE w)) := (line_analytic w 0).continuousAt
  have c : ContinuousAt (fun u => H (line w u)) 0 := hc.tendsto.comp l
  have k := (hasDerivAt_const (0:ℝ) (r 0)).fun_add (axis_slope c)
  rw [zero_add] at k
  have h : HasDerivAt r (H (eraseE w)) 0 := by
    apply k.congr_of_eventuallyEq
    filter_upwards [l.eventually eq,e] with u hu he
    by_cases ne : u = 0
    · simp [ne]
    have hs : single (line w u) = u • (r u - r 0) := by
      simp only [single,residual,Record.trace,Record.observations,pack,
        Wedge.Witness.unpack_packNative,Pi.sub_apply,base,unitTime]
      rw [he,r0]
      change spot0 + u • r u - (spot0 + u • ∑ i : Fin 3, lead i (w.1.1 * 1)) = _
      rw [mul_one,smul_sub]
      abel
    have hd : u • (r u - r 0) = u • (u • H (line w u)) := by
      rw [← hs,smul_smul]
      exact hu.trans (by rw [pow_two]; rfl)
    have hv := congrArg (fun v : Plane => u⁻¹ • v) hd
    simp only [inv_smul_smul₀ ne] at hv
    rw [← hv]
    abel
  exact h.unique d

variable {t : ℝ} {H : Full → Plane} {C : ℕ → Full → Plane} {R : Full → Plane} {P : Series}

theorem limiting_near (a : Actual t H C R P) :
    ∀ᶠ w in 𝓝 (center t), H (eraseE w) = limitMap w.1.1 w.2 := by
  have l : Tendsto eraseE (𝓝 (center t)) (𝓝 (center t)) :=
    eraseE.continuous.tendsto (center t)
  have n : ∀ᶠ w in 𝓝 (center t), ∀ i, 0 < glass w.2 i := by
    apply Filter.eventually_all.mpr
    intro i
    have p : 0 < glass (point t) i := by
      fin_cases i
      · exact (show (0:ℝ) < 4/3 by norm_num)
      · exact (show (0:ℝ) < 7/5 by norm_num)
      · exact (show (0:ℝ) < 3/2 by norm_num)
    exact (coordinate t (idx i 11)).continuousAt.eventually (lt_mem_nhds p)
  have g : ∀ᶠ w in 𝓝 (center t), ∀ i, 0 < gain w.2 i :=
    Filter.eventually_all.mpr (fun i =>
      (gain_cont t i).eventually (lt_mem_nhds (gain_pos t i)))
  filter_upwards [n,g,l.eventually a.1.eventually_analyticAt,
    l.eventually a.2.1.eventually_nhds] with w h k m b
  exact limiting_value w h k m.continuousAt b

#print axioms scanner_second
#print axioms limiting_value
#print axioms limiting_near
end Wedge.Fold.Physical
