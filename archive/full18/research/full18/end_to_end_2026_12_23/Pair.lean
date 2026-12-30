import PairRay

/- Strict transmission for the centered two-active witness on the whole
   phase domain, independent of the drive quantization or time cells. -/
namespace PhaseScan
open Real Pair

private theorem k_bounds : 0 < k ∧ k ≤ 0.6 := by
  let x := n^2 - (1+r^2)*(n^2-1)
  have hx : (0.9:ℝ)^2 ≤ x := by norm_num [x,n,r]
  have hs : 0.9 ≤ √x :=
    by nlinarith only [hx,Real.sq_sqrt (show 0 ≤ x by linarith only [hx]),sqrt_nonneg x]
  have hp : 0 < n+√x := by unfold n; linarith only [hs]
  constructor
  · exact div_pos (by norm_num [n]) hp
  · apply (div_le_iff₀ hp).mpr
    unfold n
    linarith only [hs]

private theorem B_bounds : 0 ≤ B ∧ B ≤ 0.18 := by
  unfold B r
  constructor <;> linarith only [k_bounds]

private theorem Z_bound : 0.95 ≤ Z := by
  unfold Z n
  linarith only [k_bounds]

private theorem A_bounds : 0 ≤ A ∧ A ≤ 1 := by
  have hp : 0 < Z := by linarith only [Z_bound]
  constructor
  · exact div_nonneg (mul_nonneg (by norm_num) B_bounds.1) hp.le
  · apply (div_le_iff₀ hp).mpr
    linarith only [B_bounds,Z_bound]

private theorem h_sq : 2.25 ≤ n^2-B^2 ∧ n^2-B^2 ≤ 2.56 := by
  unfold n
  constructor <;> nlinarith only [B_bounds,sq_nonneg B]

private theorem h_bounds : 1.5 ≤ h ∧ h ≤ 1.6 := by
  have hs : h^2=n^2-B^2 := Real.sq_sqrt (by linarith only [h_sq])
  have hp : 0 ≤ h := sqrt_nonneg _
  constructor <;> nlinarith only [hs,hp,h_sq]

private theorem incidence {d : ℝ} (hd : |d| ≤ 1) : 1.44 ≤ I d := by
  have hm := mul_le_mul_of_nonneg_left (abs_le.mp hd).2 B_bounds.1
  unfold I v
  linarith only [hm,B_bounds,h_bounds]

private theorem discriminant {d : ℝ} (hd : |d| ≤ 1) :
    0 < I d ^ 2-(1+v^2)*(n^2-1) := by
  unfold n v
  nlinarith only [incidence hd]

private theorem transmitted {d : ℝ} (hd : |d| ≤ 1) : 0 < h-K d := by
  have hs : 0 ≤ S d := sqrt_nonneg _
  have hp : 0 < I d+S d := by linarith only [hs,incidence hd]
  have hk : K d ≤ 1 := by
    apply (div_le_iff₀ hp).mpr
    unfold n
    linarith only [hs,incidence hd]
  linarith only [hk,h_bounds]

private theorem depth_bounds {d : ℝ} (hd : |d| ≤ 1) : 0 < depth d ∧ depth d ≤ 5 := by
  have hm : |A*d| ≤ 1 := by
    rw [abs_mul,abs_of_nonneg A_bounds.1]
    exact (mul_le_mul A_bounds.2 hd (abs_nonneg _) (by norm_num)).trans (by norm_num)
  have hb : 0 < 3+v*A*d ∧ 3+v*A*d ≤ 4 := by
    unfold v
    constructor <;> linarith only [abs_le.mp hm]
  have hp : 0 < I d := by linarith only [incidence hd]
  constructor
  · exact div_pos (mul_pos (by linarith only [h_bounds]) hb.1) hp
  · apply (div_le_iff₀ hp).mpr
    have hu := mul_le_mul h_bounds.2 hb.2 hb.1.le (by norm_num)
    linarith only [hu,incidence hd]

private theorem first_guards : axial.transmits first 0 4 := by
  norm_num [Beam.transmits,Beam.depth,Beam.kick,Beam.inc,Beam.z,first,axial]

private theorem second_guards (β : ℝ) : axial.transmits second β 4 := by
  unfold Beam.transmits
  rw [pair_second_z,pair_second_inc,pair_second_kick,pair_second_depth]
  have hk : 0 < n-k := by change 0 < Z; linarith only [Z_bound]
  exact ⟨by norm_num [second,n,axial],by norm_num [n],by norm_num [second,n,r],
    hk,by norm_num,by norm_num⟩

theorem pair_third_guards (β γ : ℝ) : (middle β).transmits third γ 200 := by
  let d := cos β*cos γ+sin β*sin γ
  have hd : |d| ≤ 1 := by unfold d; rw [← cos_sub]; exact abs_cos_le_one _
  have he : cos β*cos γ+sin β*sin γ = d := rfl
  unfold Beam.transmits
  rw [pair_middle_norm,pair_third_z,pair_third_inc he,pair_third_kick he,
    pair_third_depth he]
  refine ⟨?_,?_,discriminant hd,transmitted hd,(depth_bounds hd).1,?_⟩
  · change 0 < n^2-B^2
    linarith only [h_sq]
  · linarith only [incidence hd]
  · linarith only [depth_bounds hd]

theorem pair_guards {T : Type*} (t u : T → ℝ) (i : T) : (train t u).transmits i := by
  unfold Train.transmits
  rw [pair_entrance]
  let β := t i+u i-π/2
  let γ := t i-u i+π/2
  change axial.transmits first 0 4 ∧
    (axial.step first 0 4).transmits second β 4 ∧
    ((axial.step first 0 4).step second β 4).transmits third γ 200
  rw [pair_first,pair_second]
  exact ⟨first_guards,second_guards β,pair_third_guards β γ⟩

end PhaseScan

#print axioms PhaseScan.pair_third_guards
#print axioms PhaseScan.pair_guards
