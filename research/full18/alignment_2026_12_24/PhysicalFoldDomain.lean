import PhysicalFoldContinuity
import PhysicalFoldPrior
noncomputable section
open Real Filter Topology Set
namespace Wedge.Fold.Physical
open Wedge.AnalyticOptics Wedge.Witness
set_option maxHeartbeats 3000000
set_option maxRecDepth 6000

variable (t : ℝ) {B : ℝ}

theorem center_relaxed (hB : 0 < B) : pack (center t) ∈ relaxed B := by
  unfold relaxed
  rw [Set.mem_ofPred_eq,pack,unpack_packNative]
  refine ⟨?_,?_,?_,?_,?_,?_,?_,?_,?_,?_⟩
  · intro i
    simpa [native,center] using hB
  · intro i
    simp [native,center,Real.pi_pos]
  · intro i
    have h : 0 < ratio (center t) i ∧ ratio (center t) i ≤ 3/10 := by
      fin_cases i <;> norm_num [ratio,vertical,horizontal,center]
    have a := Real.arctan_pos.mpr h.1
    have b := Real.lt_tan a (Real.arctan_lt_pi_div_two _)
    rw [Real.tan_arctan] at b
    exact ⟨a,lt_trans b (by linarith only [h.2,Real.pi_gt_three])⟩
  · intro i
    fin_cases i
    · change (13/10:ℝ) < 4/3 ∧ (4/3:ℝ) < 31/20
      norm_num
    · change (13/10:ℝ) < 7/5 ∧ (7/5:ℝ) < 31/20
      norm_num
    · change (13/10:ℝ) < 3/2 ∧ (3/2:ℝ) < 31/20
      norm_num
  · change (50:ℝ) < 100 ∧ (100:ℝ) < 200
    norm_num
  · change (2:ℝ) < 6 ∧ (6:ℝ) < 15
    norm_num
  · change -(π/90) < (native (center t)).beam.1 ∧ (native (center t)).beam.1 < π/90
    simp [native,center,q,Real.pi_pos]
  · change -(π/90) < (native (center t)).beam.2 ∧ (native (center t)).beam.2 < π/90
    simp [native,center,q,Real.pi_pos]
  · change -5 < (native (center t)).offset.1 ∧ (native (center t)).offset.1 < 5
    norm_num [native,center,q]
  · change -5 < (native (center t)).offset.2 ∧ (native (center t)).offset.2 < 5
    norm_num [native,center,q]

theorem near_prior (hB : 0 < B) :
    ∀ᶠ w in 𝓝 (center t), 0 < w.1.1 → 0 < w.1.2 → pack w ∈ prior B := by
  have a : ∀ᶠ w in 𝓝 (center t), ∀ i, 0 < angular w i := by
    apply Filter.eventually_all.mpr
    intro i
    exact (angular_cont i).continuousAt.eventually
      (Ioi_mem_nhds (show 0 < angular (center t) i by
        fin_cases i <;> norm_num [angular,center,freq]))
  have b : ∀ᶠ w in 𝓝 (center t), ∀ i, 0 < radial w i :=
    Filter.eventually_all.mpr fun i => (radial_cont t i).eventually
      (Ioi_mem_nhds (radial_pos t i))
  have c : ∀ᶠ w in 𝓝 (center t), angular w 0 < angular w 1 :=
    (isOpen_lt (angular_cont 0) (angular_cont 1)).eventually_mem
      (by norm_num [angular,center,freq])
  have d : ∀ᶠ w in 𝓝 (center t), angular w 1 < angular w 2 :=
    (isOpen_lt (angular_cont 1) (angular_cont 2)).eventually_mem
      (by norm_num [angular,center,freq,show (2:Fin 3) ≠ 0 by decide,show (2:Fin 3) ≠ 1 by decide])
  have r := (pack_cont t).eventually ((relaxed_open B).eventually_mem (center_relaxed t hB))
  filter_upwards [a,b,c,d,r] with w hw ht hc hd hr
  intro hs he
  unfold prior
  rw [Set.mem_ofPred_eq,pack,unpack_packNative]
  change pack w ∈ relaxed B at hr
  unfold relaxed at hr
  rw [Set.mem_ofPred_eq,pack,unpack_packNative] at hr
  refine ⟨fun i => ⟨?_,hr.1 i⟩,?_,?_,fun i => ⟨?_,hr.2.1 i⟩,hr.2.2⟩
  · exact div_pos (mul_pos hs (hw i)) (by positivity)
  · exact div_lt_div_of_pos_right (mul_lt_mul_of_pos_left hc hs) (by positivity)
  · exact div_lt_div_of_pos_right (mul_lt_mul_of_pos_left hd hs) (by positivity)
  · exact Real.arcsin_pos.mpr (mul_pos he (ht i))

def allowed (time : Fin 9 → ℝ) (B : ℝ) (w : Full) : Prop :=
  (pack w ∈ Record.domain time ∧ 0 < air w) ∧
    (0 < w.1.1 → 0 < w.1.2 → pack w ∈ prior B)

theorem allowed_near (time : Fin 9 → ℝ) (hB : 0 < B) :
    ∀ᶠ w in 𝓝 (center t), allowed time B w :=
  (pack_near t time).and (near_prior t hB)

#print axioms center_relaxed
#print axioms near_prior
#print axioms allowed_near
end Wedge.Fold.Physical
