import LowerDivision
import PhysicalFoldRescale
import PhysicalFoldZero

/-! Coordinate difference quotients in the native scaling variables. -/
noncomputable section
open Filter Topology Set
namespace Wedge.Fold.Physical
open Wedge.AnalyticOptics Wedge.Hadamard
set_option maxHeartbeats 1200000

def speed : Full →L[ℝ] ℝ :=
  (ContinuousLinearMap.fst ℝ ℝ ℝ).comp (ContinuousLinearMap.fst ℝ Scales Coord)
def amp : Full →L[ℝ] ℝ :=
  (ContinuousLinearMap.snd ℝ ℝ ℝ).comp (ContinuousLinearMap.fst ℝ Scales Coord)
def eraseS : Full →L[ℝ] Full :=
  ((0 : Full →L[ℝ] ℝ).prod amp).prod (ContinuousLinearMap.snd ℝ Scales Coord)
def eraseE : Full →L[ℝ] Full :=
  (speed.prod (0 : Full →L[ℝ] ℝ)).prod (ContinuousLinearMap.snd ℝ Scales Coord)
def line (w : Full) (e : ℝ) : Full := ((w.1.1,e),w.2)
theorem line_zero (w : Full) : line w 0 = eraseE w := rfl
theorem line_self (w : Full) : line w w.1.2 = w := rfl
theorem line_analytic (w : Full) (t : ℝ) : AnalyticAt ℝ (line w) t :=
  (analyticAt_const.prod analyticAt_id).prod analyticAt_const

theorem norm_eraseS : ‖eraseS‖ ≤ 1 := by
  apply ContinuousLinearMap.opNorm_le_bound _ zero_le_one
  intro w
  change ‖(((0:ℝ),w.1.2),w.2)‖ ≤ _
  simp only [Prod.norm_def,norm_zero,one_mul]
  exact max_le_max (max_le_max (norm_nonneg _) le_rfl) le_rfl

theorem norm_eraseE : ‖eraseE‖ ≤ 1 := by
  apply ContinuousLinearMap.opNorm_le_bound _ zero_le_one
  intro w
  change ‖((w.1.1,(0:ℝ)),w.2)‖ ≤ _
  simp only [Prod.norm_def,norm_zero,one_mul]
  exact max_le_max (max_le_max le_rfl (norm_nonneg _)) le_rfl

variable {t : ℝ} {f : Full → Plane}

theorem split_speed (h : AnalyticAt ℝ f (center t)) :
    ∃ g : Full → Plane, AnalyticAt ℝ g (center t) ∧
      ∀ᶠ w in 𝓝 (center t), f w - f (eraseS w) = w.1.1 • g w := by
  apply analytic_difference h eraseS norm_eraseS rfl (((1:ℝ),0),0) speed rfl
  intro w
  change w - (((0:ℝ),w.1.2),w.2) = w.1.1 • (((1:ℝ),(0:ℝ)),(0:Coord))
  ext <;> simp

theorem split_amp (h : AnalyticAt ℝ f (center t))
    (hz : ∀ᶠ w in 𝓝 (center t), f (eraseE w) = 0) :
    ∃ g : Full → Plane, AnalyticAt ℝ g (center t) ∧
      ∀ᶠ w in 𝓝 (center t), f w = w.1.2 • g w := by
  have eq (w : Full) : w - eraseE w = amp w • (((0:ℝ),(1:ℝ)),(0:Coord)) := by
    change w - ((w.1.1,(0:ℝ)),w.2) = w.1.2 • (((0:ℝ),(1:ℝ)),(0:Coord))
    ext <;> simp
  obtain ⟨g,a,b⟩ := analytic_difference h eraseE norm_eraseE rfl _ amp rfl eq
  refine ⟨g,a,?_⟩
  filter_upwards [hz,b] with w hw he
  rw [hw,sub_zero] at he
  exact he

def single (w : Full) : Plane := residual unitTime w 0

theorem single_analytic (t : ℝ) : AnalyticAt ℝ single (center t) :=
  (analyticAt_pi_iff (f := fun i w => residual unitTime w i)).mp
    (residual_analytic t unitTime) 0

theorem split_single (t : ℝ) :
    ∃ g : Full → Plane, AnalyticAt ℝ g (center t) ∧
      ∀ᶠ w in 𝓝 (center t), single w = w.1.2 • g w := by
  apply split_amp (single_analytic t)
  have hc : Tendsto Prod.snd (𝓝 (center t)) (𝓝 (point t)) := continuousAt_snd
  filter_upwards [hc.eventually (flat_near unitTime t)] with w hw
  exact congrFun (hw w.1.1) 0

#print axioms split_speed
#print axioms split_amp
#print axioms single_analytic
#print axioms split_single
end Wedge.Fold.Physical
