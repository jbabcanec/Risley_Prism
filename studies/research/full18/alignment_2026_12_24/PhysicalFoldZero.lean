import PhysicalFoldNormalize
import PhysicalFoldContinuity
noncomputable section
open Filter Topology Set
namespace Wedge.Fold.Physical
open Wedge.AnalyticOptics Wedge.Terminal Wedge.Witness
set_option maxHeartbeats 1800000
set_option maxRecDepth 4000

/-- This vanishing holds on the whole flat-optics slice, with no
restriction on the speed scale or on the timestamps. -/
theorem flat_residual (time : Fin 9 → ℝ) (s : ℝ) (x : Coord)
    (n₁ : 0 < x 11) (n₂ : 0 < x 12) (n₃ : 0 < x 13)
    (g : 0 < x 14) (d : 0 < x 15) :
    residual time ((s,0),x) = 0 := by
  let a : Scanner := ⟨(1,0),(0,0),(0,0),(0,0),(0,0),x 11,x 12,x 13,x 14,x 15⟩
  have out : a.screen = ((1:ℝ),(0:ℝ)) :=
    congrArg Prod.fst (Scanner.flatAxial (1,0) _ _ _ _ _ n₁ n₂ n₃ g d).2
  have snap (τ : ℝ) : Record.snapshot (native ((s,0),x)) τ = a := by
    simp [Record.snapshot,Record.entry,Record.momentum,Record.lengthSq,Record.slope,
      Record.face,native,q,advance,inside,dot,a]
    exact ⟨rfl,rfl,rfl⟩
  apply sub_eq_zero.mpr
  funext k
  simp only [Record.trace,Record.observations,pack,unpack_packNative,snap,out,base,
    zero_smul,add_zero]

theorem flat_near (time : Fin 9 → ℝ) (t : ℝ) :
    ∀ᶠ x in 𝓝 (point t), ∀ s, residual time ((s,0),x) = 0 := by
  have p (i : Fin 18) (h : 0 < point t i) : ∀ᶠ x in 𝓝 (point t), 0 < x i :=
    (continuous_apply i).continuousAt.eventually (lt_mem_nhds h)
  filter_upwards [p 11 (show (0:ℝ) < 4/3 by norm_num),p 12 (show (0:ℝ) < 7/5 by norm_num),
    p 13 (show (0:ℝ) < 3/2 by norm_num),p 14 (show (0:ℝ) < 6 by norm_num),
    p 15 (show (0:ℝ) < 100 by norm_num)] with x a b c g d
  exact fun s => flat_residual time s x a b c g d

#print axioms flat_residual
#print axioms flat_near
end Wedge.Fold.Physical
