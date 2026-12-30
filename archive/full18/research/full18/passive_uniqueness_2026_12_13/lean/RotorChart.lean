import RotorField

/-! Derive the Laurent projection, the contrast term and irrationality
directly from both Cartesian coordinates of the rotating surface.
Write U = α X^m, V = β/X^m, i² = −1. The signed tangent slope
times (cos θ, sin θ) is (U+V, i(V−U)). Its squared length is 4αβ. -/
noncomputable section
namespace Wedge.RotorRadical
open Wedge.Terminal Wedge.Radicals Wedge.LastAxis Wedge.Angular
variable {K L : Type} [Field K] [Field L]

def realMode (α β : K) (m : ℕ) : RatFunc K :=
  RatFunc.C α * RatFunc.X^m + RatFunc.C β / RatFunc.X^m

def imagMode (α β i : K) (m : ℕ) : RatFunc K :=
  RatFunc.C i * (RatFunc.C β / RatFunc.X^m - RatFunc.C α * RatFunc.X^m)

theorem modeProjection (α β i x y : K) (m : ℕ) :
    realMode α β m * RatFunc.C x + imagMode α β i m * RatFunc.C y =
      RatFunc.C (α*(x-i*y)) * RatFunc.X^m + RatFunc.C (β*(x+i*y)) / RatFunc.X^m := by
  simp only [realMode,imagMode,map_mul,map_add,map_sub]
  ring

theorem modeNorm (α β i : K) (m : ℕ) (hi : i*i = -1) :
    realMode α β m * realMode α β m + imagMode α β i m * imagMode α β i m =
      RatFunc.C (4*α*β) := by
  have ii : RatFunc.C i * RatFunc.C i = -1 := by
    rw [← map_mul,hi,map_neg,map_one]
  let u := RatFunc.C α * RatFunc.X^m
  let v := RatFunc.C β / RatFunc.X^m
  have uv : u*v = RatFunc.C α * RatFunc.C β := by
    have nz := pow_ne_zero m (RatFunc.X_ne_zero (K:=K))
    unfold u v
    rw [mul_assoc, mul_comm (RatFunc.X^m) _, div_mul_cancel₀ _ nz]
  change (u+v)*(u+v) + (RatFunc.C i*(v-u))*(RatFunc.C i*(v-u)) = _
  rw [map_mul,map_mul,map_ofNat]
  grind only

theorem modeCoefficients {α β i x y : K} (hi : i*i = -1)
    (a : α ≠ 0) (b : β ≠ 0) (nz : x*x+y*y ≠ 0) :
    α*(x-i*y) ≠ 0 ∧ β*(x+i*y) ≠ 0 := by
  have h : (x-i*y)*(x+i*y) = x*x+y*y := by grind only
  have prod : (x-i*y)*(x+i*y) ≠ 0 := h ▸ nz
  exact ⟨mul_ne_zero a (left_ne_zero_of_mul prod),mul_ne_zero b (right_ne_zero_of_mul prod)⟩


variable [CharZero K] [IsAlgClosed K]

/-- The exit radical of the genuine moving-face stage lies outside
the rational phase field. Also produce the complete ExitSlice needed
for angular recovery. We require a nonaxial incident state, nonflat
wedge, nonunit index and the standard axial and D guards. -/
theorem fixedInput {a : Stage L} {N E : L} (roots : SnellRoots a N E)
    (φ : RatFunc K →+* L) {m : ℕ} {α β i x y H G : K}
    (hm : 0 < m) (hi : i*i = -1) (wedge : 4*α*β ≠ 0)
    (incoming : x*x+y*y ≠ 0) (hh : H ≠ 0) (ng : G-1 ≠ 0)
    (nd : 1+4*α*β ≠ 0)
    (q : a.q = (φ (RatFunc.C x), φ (RatFunc.C y)))
    (u : a.u = (φ (realMode α β m), φ (imagMode α β i m)))
    (axial : a.H = φ (RatFunc.C H)) (index : N = φ (RatFunc.C G)) :
    ¬ (rotorBase φ).mem E ∧ ExitSlice a (rotorBase φ) := by
  have na : α ≠ 0 := fun h => wedge (by rw [h,mul_zero,zero_mul])
  have nb : β ≠ 0 := fun h => wedge (by rw [h,mul_zero])
  obtain ⟨ha,hb⟩ := modeCoefficients hi na nb incoming
  have p : dot a.u a.q = φ (RatFunc.C (α*(x-i*y))*RatFunc.X^m +
      RatFunc.C (β*(x+i*y))/RatFunc.X^m) := by
    rw [← modeProjection,u,q]
    simp only [dot,map_add,map_mul]
  have d : a.D = φ (RatFunc.C (1+4*α*β)) := by
    rw [Stage.D,u,map_add,map_one,← modeNorm α β i m hi]
    simp only [dot,map_add,map_one,map_mul]
  have contrast : a.D*(N-1) = φ (RatFunc.C ((1+4*α*β)*(G-1))) := by
    rw [d,index]
    simp only [map_mul,map_sub,map_one]
  have dn : a.D ≠ 0 := by
    rw [d]
    exact (map_ne_zero φ).mpr ((map_ne_zero RatFunc.C).mpr nd)
  have hq : (rotorBase φ).vec a.q := by
    rw [q]
    exact ⟨⟨RatFunc.C x,rfl⟩,⟨RatFunc.C y,rfl⟩⟩
  have hu : (rotorBase φ).vec a.u := by
    rw [u]
    exact ⟨⟨realMode α β m,rfl⟩,⟨imagMode α β i m,rfl⟩⟩
  have hj := mul_ne_zero nd ng
  exact ⟨exitOutside roots φ hm ha hb hh hj axial contrast p,
    exitSlice roots φ hm ha hb hh hj axial contrast p hq hu dn⟩

#print axioms fixedInput

end Wedge.RotorRadical
