import MixedData
import MixedPowers

/-! The two distinct roots of the terminal exit radicand, viewed
as a quadratic in the magnitude of the surface slope. -/
noncomputable section
namespace Wedge.Mixed
open Wedge.Cover Wedge.Flow Wedge.Graph Wedge.LastAxis Wedge.Angular Wedge.Terminal
open Wedge.OpticalDescent Wedge.Radicals Wedge.Ordered Wedge.Impact Wedge.Spatial
local notation "Diff" => Wedge.EulerExponents.Derivation
set_option maxHeartbeats 2400000
set_option maxRecDepth 4500
variable {L : Type} [Field L]

variable {Y : Tick L} {s : L} {e : L × L}

theorem slope_conditions (data : UpperData Y) (unit : dot e e = 1) (face : Y.c.u = scale s e) :
    dot e Y.c.q ≠ 0 ∧ dot e Y.c.q*dot e Y.c.q - (indexSq Y.c-1) ≠ 0 ∧
    dot e Y.c.q*dot e Y.c.q - (indexSq Y.c-1) + Y.c.H*Y.c.H ≠ 0 := by
  have t : dot Y.c.u Y.c.q = s*dot e Y.c.q := by rw [face]; simp only [scale,dot]; ring
  have n : dot Y.c.u Y.c.u = s*s := by
    rw [face]
    simp only [scale,dot] at unit ⊢
    linear_combination s*s*unit
  refine ⟨fun h => data.projection (by rw [t,h,mul_zero]),?_,?_⟩
  · intro h
    apply data.leading
    rw [t,n]
    linear_combination s*s*h
  · intro h
    apply data.discriminant
    rw [t,n]
    linear_combination s*s*h

variable [CharZero L] [IsAlgClosed L] {K : Subfield L} [IsAlgClosed K]

theorem split_levels {A H N W : L} (h : H*H = N-A) (g : N-1 ≠ 0)
    (nv : W*W-(N-1) ≠ 0) (disc : W*W-(N-1)+H*H ≠ 0)
    (ka : A ∈ K) (kh : H ∈ K) (kn : N ∈ K) (kw : W ∈ K) :
    ∃ x y : L, x ∈ K ∧ y ∈ K ∧ x ≠ y ∧ SplitKick A H N W (W*W-(N-1)) x y := by
  let V := W*W-(N-1)
  let D := H*H*W*W - V*(1-A)
  have ne : D ≠ 0 := by
    have eq : D = (N-1)*(W*W-(N-1)+H*H) := by
      unfold D V
      rw [h]
      ring
    rw [eq]
    exact mul_ne_zero g disc
  have kv := K.sub_mem (K.mul_mem kw kw) (K.sub_mem kn K.one_mem)
  have kd : D ∈ K := K.sub_mem (K.mul_mem (K.mul_mem (K.mul_mem kh kh) kw) kw)
    (K.mul_mem kv (K.sub_mem K.one_mem ka))
  obtain ⟨d,hd⟩ := IsAlgClosed.exists_pow_nat_eq D (n:=2) (by decide)
  rw [pow_two] at hd
  have dm : d ∈ K := square_mem (by rw [hd]; exact kd)
  let x := (H*W+d)/V
  let y := (H*W-d)/V
  have ex : x*V = H*W+d := div_mul_cancel₀ _ nv
  have ey : y*V = H*W-d := div_mul_cancel₀ _ nv
  refine ⟨x,y,K.div_mem (K.add_mem (K.mul_mem kh kw) dm) kv,
    K.div_mem (K.sub_mem (K.mul_mem kh kw) dm) kv,?_,h,rfl,?_,?_⟩
  · intro eq
    rw [eq] at ex
    have z : d = 0 := by linear_combination (ey-ex)/2
    exact ne (by rw [← hd,z,zero_mul])
  · change V*(x+y) = _
    linear_combination ex+ey
  · apply mul_right_cancel₀ nv
    change V*(x*y)*V = (1-A)*V
    unfold D at hd
    linear_combination y*V*ex + (H*W+d)*ey - hd

#print axioms slope_conditions
#print axioms split_levels
end Wedge.Mixed
