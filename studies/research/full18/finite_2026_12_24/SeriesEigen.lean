import SeriesLift

/-! Evaluation on geometric vectors recovers the scalar power series. -/
noncomputable section
namespace Wedge.Prepare
open Filter Topology Set
set_option maxHeartbeats 1200000
set_option maxRecDepth 4000
variable {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]

def adjust (x : E × ℝ) (t : ℝ) : E × ℝ := (x.1, t * x.2)

theorem piece {n : ℕ} (s : Finset (Fin n)) (x : E × ℝ) (t : ℝ) :
    (fun i => (if i ∈ s then t else 1) • slots s i x) =
    s.piecewise (fun _ => t • vertical x) (fun _ => horizontal x) := by
  funext i
  by_cases b : i ∈ s <;> simp [Finset.piecewise,slots,b]

theorem lift_apply (p : FormalMultilinearSeries ℝ (E × ℝ) ℝ)
    (x : E × ℝ) {t : ℝ} (ht : ‖t‖ ≤ 1) (n : ℕ) :
    (liftSeries p n (fun _ => x)) (v t) = (p n (fun _ => adjust x t)) • v t := by
  have sum : (fun _ : Fin n => adjust x t) =
      (fun _ : Fin n => t • vertical x) + (fun _ : Fin n => horizontal x) := by
    funext i
    change (x.1,t * x.2) = t • ((0:E),x.2) + (x.1,(0:ℝ))
    ext <;> simp
  rw [sum,ContinuousMultilinearMap.map_add_univ,Finset.sum_smul]
  simp only [liftSeries,sum_apply]
  apply Finset.sum_congr rfl
  intro s _
  rw [← piece s x t,(p n).map_smul_univ]
  have pow : (∏ i : Fin n, if i ∈ s then t else 1) = t ^ s.card := by
    rw [← Finset.prod_filter]
    simp
  rw [pow]
  change (((p n) (fun i => slots s i x)) • (D ^ s.card) : Alg) (v t) =
    (t ^ s.card • (p n) (fun i => slots s i x)) • v t
  rw [smul_apply,v_eigen ht,smul_smul,smul_eq_mul,mul_comm]

theorem analytic_lift {f : E × ℝ → ℝ} (h : AnalyticAt ℝ f 0) :
    ∃ F : E × ℝ → Alg, AnalyticAt ℝ F 0 ∧
      ∀ᶠ a in 𝓝 ((0 : E × ℝ),(0 : ℝ)),
        F a.1 (v a.2) = f (adjust a.1 a.2) • v a.2 := by
  obtain ⟨p,hp⟩ := h
  have hl := ((liftSeries p).hasFPowerSeriesOnBall (lift_radius p hp.radius_pos)).hasFPowerSeriesAt
  refine ⟨(liftSeries p).sum,⟨_,hl⟩,?_⟩
  have ct : Continuous (fun a : (E × ℝ) × ℝ => adjust a.1 a.2) := by
    unfold adjust
    fun_prop
  have k : ∀ᶠ a in 𝓝 ((0 : E × ℝ),(0 : ℝ)),
      HasSum (fun n => p n (fun _ => adjust a.1 a.2)) (f (adjust a.1 a.2)) := by
    have ha := hp.eventually_hasSum
    simp only [zero_add] at ha
    have h0 := ct.tendsto ((0:E × ℝ),(0:ℝ))
    change Tendsto _ _ (𝓝 (adjust (0:E × ℝ) (0:ℝ))) at h0
    rw [show adjust (0:E × ℝ) (0:ℝ) = 0 by simp [adjust]] at h0
    exact h0.eventually ha
  have hh := hl.eventually_hasSum
  simp only [zero_add] at hh
  have small : ∀ᶠ a in 𝓝 ((0 : E × ℝ),(0 : ℝ)), ‖a.2‖ < 1 :=
    continuousAt_snd.norm.eventually (gt_mem_nhds (by simp))
  filter_upwards [k,continuousAt_fst.eventually hh,small] with a hs ht sm
  have hsum := ((ContinuousLinearMap.apply ℝ X (v a.2) : Alg →L[ℝ] X).hasSum ht)
  apply hsum.unique
  convert hs.smul_const (v a.2) using 1
  funext n
  exact lift_apply p a.1 sm.le n

#print axioms lift_apply
#print axioms analytic_lift
end Wedge.Prepare
