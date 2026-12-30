import FoldNative
import Mathlib.LinearAlgebra.Vandermonde
noncomputable section
namespace Wedge.Fold
open Matrix

def xv (x : Coord) (i : Fin 9) := x (Fin.castLE (by decide : 9 ≤ 18) i)
def yv (x : Coord) (i : Fin 9) := x ⟨i.val+9,by omega⟩

def outputLinear (time : Fin 9 → ℝ) (s e : ℝ) : Coord →ₗ[ℝ] Nine :=
  let M := vandermonde (fun i => s*time i)
  { toFun := fun x i => (e^2 * M.mulVec (xv x) i,e^2 * M.mulVec (yv x) i)
    map_add' := by
      intro x y
      have xx : xv (x+y) = xv x + xv y := rfl
      have yy : yv (x+y) = yv x + yv y := rfl
      funext i
      simp [xx,yy,mulVec_add,mul_add]
    map_smul' := by
      intro c x
      have xx : xv (c • x) = c • xv x := rfl
      have yy : yv (c • x) = c • yv x := rfl
      funext i
      simp [xx,yy,mulVec_smul,smul_eq_mul,mul_left_comm] }

theorem onto {time : Fin 9 → ℝ} (distinct : Function.Injective time)
    {s e : ℝ} (hs : s ≠ 0) (he : e ≠ 0) :
    Function.Surjective (outputLinear time s e) := by
  let M := vandermonde (fun i => s*time i)
  have inj : Function.Injective (fun i => s*time i) :=
    fun i j h => distinct (mul_left_cancel₀ hs h)
  have ns : M.det ≠ 0 := det_vandermonde_ne_zero_iff.mpr inj
  have inv := (M.isUnit_iff_isUnit_det).mpr (isUnit_iff_ne_zero.mpr ns)
  have sur : Function.Surjective M.mulVec := LinearMap.injective_iff_surjective
    (f := M.mulVecLin) |>.mp (Matrix.mulVec_injective_iff_isUnit.mpr inv)
  intro y
  obtain ⟨a,ha⟩ := sur (fun i => (y i).1 / e^2)
  obtain ⟨b,hb⟩ := sur (fun i => (y i).2 / e^2)
  let x : Coord := fun j => if h : j.val < 9 then a ⟨j,h⟩ else b ⟨j.val-9,by omega⟩
  have xh : xv x = a := by funext i; simp [xv,x,i.isLt]
  have yh : yv x = b := by funext i; simp [yv,x]
  refine ⟨x,?_⟩
  funext i
  change (e^2 * M.mulVec (xv x) i,e^2 * M.mulVec (yv x) i) = y i
  rw [xh,yh,ha,hb]
  simp only [mul_div_cancel₀ _ (pow_ne_zero _ he),Prod.mk.eta]

theorem output_open {time : Fin 9 → ℝ} (distinct : Function.Injective time)
    {s e : ℝ} (hs : s ≠ 0) (he : e ≠ 0) (z : Nine) :
    IsOpenMap (fun x => outputLinear time s e x + z) := by
  have h := (outputLinear time s e).toContinuousLinearMap.isOpenMap (onto distinct hs he)
  exact (isOpenMap_add_right z).comp h

#print axioms onto
#print axioms output_open
end Wedge.Fold
