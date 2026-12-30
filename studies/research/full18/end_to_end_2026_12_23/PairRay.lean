import PairDefs

/- Direct reduction of the centered three-step vector trace. The first
   element has index one, so the second receives the on-axis beam. -/
namespace PhaseScan
open Real Pair
noncomputable section

def Beam.transmits (b : Beam) (s : Lens) (t G : ℝ) : Prop :=
  0 < s.n^2-(b.qx^2+b.qy^2) ∧ 0 < b.inc s t ∧
  0 < b.inc s t ^ 2-(1+s.r^2)*(s.n^2-1) ∧
  0 < b.z s.n-b.kick s t ∧ 0 < b.depth s t ∧ 0 < 3+G-b.depth s t

def Train.transmits {T : Type*} (w : Train T) (i : T) : Prop :=
  let b := w.entrance.step w.a (w.α i) w.G
  let c := b.step w.b (w.β i) w.G
  w.entrance.transmits w.a (w.α i) w.G ∧
  b.transmits w.b (w.β i) w.G ∧ c.transmits w.c (w.γ i) w.D

namespace Pair

def axial : Beam := ⟨0,0,0,0⟩
def middle (β : ℝ) : Beam := ⟨A*cos β,A*sin β,B*cos β,B*sin β⟩

end Pair
variable {T : Type*}

theorem pair_prior (t u : T → ℝ) : (train t u).Prior := by
  constructor <;> norm_num [train,first,second,third,n,r,v]
  all_goals constructor <;> norm_num

theorem pair_count (t u : T → ℝ) : (train t u).count = 2 := by
  norm_num [Train.count,train,Lens.count,first,second,third,n,r,v]

theorem pair_entrance (t u : T → ℝ) : (train t u).entrance = axial := by
  simp [Train.entrance,Train.source,Beam.shift,train,axial]

theorem pair_first : axial.step first 0 4 = axial := by
  norm_num [Beam.step,axial,first]

theorem pair_second_z : axial.z second.n = n := by
  have hn : 0 ≤ n := by norm_num [n]
  simp only [Beam.z,axial,second,zero_pow (by decide : 2 ≠ 0),add_zero,sub_zero,sqrt_sq hn]

theorem pair_second_inc (β : ℝ) : axial.inc second β = n := by
  unfold Beam.inc
  rw [pair_second_z]
  simp [axial]

theorem pair_second_kick (β : ℝ) : axial.kick second β = k := by
  unfold Beam.kick
  rw [pair_second_inc]
  rfl

theorem pair_second_depth (β : ℝ) : axial.depth second β = 3 := by
  unfold Beam.depth
  rw [pair_second_z,pair_second_inc]
  norm_num [axial,n]

theorem pair_second (β : ℝ) : axial.step second β 4 = middle β := by
  unfold Beam.step
  rw [pair_second_kick,pair_second_depth,pair_second_z]
  simp only [axial,second,middle,A,Z,B]
  congr 1 <;> ring

theorem pair_middle_norm (β : ℝ) : (middle β).qx^2+(middle β).qy^2 = B^2 := by
  simp only [middle,mul_pow,← mul_add,cos_sq_add_sin_sq,mul_one]

theorem pair_third_z (β : ℝ) : (middle β).z third.n = h := by
  unfold Beam.z
  rw [pair_middle_norm]
  rfl

variable {β γ d : ℝ}

theorem pair_third_inc (hd : cos β*cos γ+sin β*sin γ=d) :
    (middle β).inc third γ = I d := by
  unfold Beam.inc
  rw [pair_third_z]
  simp only [middle,third,I,← hd]
  ring

theorem pair_third_kick (hd : cos β*cos γ+sin β*sin γ=d) :
    (middle β).kick third γ = K d := by
  unfold Beam.kick
  rw [pair_third_inc hd]
  rfl

theorem pair_third_depth (hd : cos β*cos γ+sin β*sin γ=d) :
    (middle β).depth third γ = depth d := by
  unfold Beam.depth
  rw [pair_third_inc hd,pair_third_z]
  simp only [middle,third,depth]
  have he : A*cos β*cos γ+A*sin β*sin γ=A*d := by rw [← hd]; ring
  rw [he,← mul_assoc v A d]

theorem pair_third (hd : cos β*cos γ+sin β*sin γ=d) :
    ((middle β).step third γ 200).spot =
      (C d*cos β+E d*cos γ,C d*sin β+E d*sin γ) := by
  unfold Beam.step
  rw [pair_third_kick hd,pair_third_depth hd,pair_third_z]
  simp only [middle,third,C,E,R,Beam.spot]
  congr 1 <;> ring

theorem pair_dot (t u : ℝ) :
    cos (t+u-π/2)*cos (t-u+π/2) + sin (t+u-π/2)*sin (t-u+π/2) =
      sin u^2-cos u^2 := by
  rw [← cos_sub,show t+u-π/2-(t-u+π/2)=u+u-π by ring,cos_sub_pi,cos_add]
  ring

theorem pair_trace (t u : T → ℝ) (i : T) :
    (train t u).trace i = Pair.rotate (t i) (spot (sin (u i)) (cos (u i))) := by
  unfold Train.trace
  rw [pair_entrance]
  change (((axial.step first 0 4).step second (t i+u i-π/2) 4).step
    third (t i-u i+π/2) 200).spot = _
  rw [pair_first,pair_second,pair_third (pair_dot _ _)]
  simp only [Pair.rotate,spot,X,Y,cos_add,sin_add,cos_sub,sin_sub,cos_pi_div_two,sin_pi_div_two]
  congr 1 <;> ring

end
end PhaseScan

#print axioms PhaseScan.pair_prior
#print axioms PhaseScan.pair_count
#print axioms PhaseScan.pair_entrance
#print axioms PhaseScan.pair_first
#print axioms PhaseScan.pair_second_z
#print axioms PhaseScan.pair_second_inc
#print axioms PhaseScan.pair_second_kick
#print axioms PhaseScan.pair_second_depth
#print axioms PhaseScan.pair_second
#print axioms PhaseScan.pair_middle_norm
#print axioms PhaseScan.pair_third_z
#print axioms PhaseScan.pair_third_inc
#print axioms PhaseScan.pair_third_kick
#print axioms PhaseScan.pair_third_depth
#print axioms PhaseScan.pair_third
#print axioms PhaseScan.pair_dot
#print axioms PhaseScan.pair_trace
