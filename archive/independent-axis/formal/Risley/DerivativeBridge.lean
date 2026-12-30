import Risley.UniformRecovery
import Mathlib.Analysis.Calculus.MeanValue

/-! Row-wise mean-value bridge: derivative bounds on a convex domain imply
the secant bound needed by the projected solver. No concrete optical
derivative enclosure is assumed to have been formally checked by this file. -/

namespace Risley.UniformRecovery

open Set
open scoped BigOperators

theorem row_mean_value {n : ℕ} (S : Set (Vec n)) (hS : Convex ℝ S)
    (f : Vec n → ℝ) (D : Vec n → Vec n →L[ℝ] ℝ) (b : Vec n)
    (hd : ∀ z ∈ S, HasFDerivWithinAt f (D z) S z)
    (hb : ∀ z ∈ S, ∀ v, |D z v| ≤ ∑ j, b j * |v j|)
    (x y : Vec n) (hx : x ∈ S) (hy : y ∈ S) :
    |f y - f x| ≤ ∑ j, b j * |y j - x j| := by
  let g := (AffineMap.lineMap x y : ℝ → Vec n)
  have hg : MapsTo g (Icc 0 1) S := hS.mapsTo_lineMap hx hy
  have hD : ∀ t ∈ Icc (0 : ℝ) 1,
      HasDerivWithinAt (f ∘ g) (D (g t) (y-x)) (Icc 0 1) t := by
    intro t ht
    exact (hd (g t) (hg ht)).comp_hasDerivWithinAt t
      AffineMap.hasDerivWithinAt_lineMap hg
  have hbound : ∀ t ∈ Ico (0 : ℝ) 1,
      ‖D (g t) (y-x)‖ ≤ ∑ j, b j * |y j - x j| := by
    intro t ht
    simpa only [Real.norm_eq_abs, Pi.sub_apply] using
      hb (g t) (hg (Ico_subset_Icc_self ht)) (y-x)
  simpa [g, Real.norm_eq_abs] using
    norm_image_sub_le_of_norm_deriv_le_segment_01' hD hbound

theorem preconditioned_secant {n m : ℕ} (lo hi : Vec n)
    (F : Vec n → Vec m) (C : Matrix (Fin n) (Fin m) ℝ)
    (B : Matrix (Fin n) (Fin n) ℝ)
    (D : Vec n → Fin n → Vec n →L[ℝ] ℝ)
    (hconvex : Convex ℝ {x | InBox lo hi x})
    (hd : ∀ z, InBox lo hi z → ∀ i,
      HasFDerivWithinAt (fun x => correction F C x i) (D z i)
        {x | InBox lo hi x} z)
    (hb : ∀ z, InBox lo hi z → ∀ i v,
      |D z i v| ≤ ∑ j, B i j * |v j|)
    (x y : Vec n) (hx : InBox lo hi x) (hy : InBox lo hi y) :
    ∀ i, |correction F C x i - correction F C y i| ≤
      ∑ j, B i j * |x j - y j| := by
  intro i
  exact row_mean_value _ hconvex _ (fun z => D z i) (B i)
    (fun z hz => hd z hz i) (fun z hz => hb z hz i) y x hy hx

end Risley.UniformRecovery
