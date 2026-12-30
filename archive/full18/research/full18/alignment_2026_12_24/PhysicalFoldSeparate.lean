import PhysicalFoldTarget
import Mathlib.Tactic.Module
noncomputable section
namespace Wedge.Fold.Physical
open Wedge.AnalyticOptics
set_option maxHeartbeats 2400000
set_option maxRecDepth 6000

def absorb (z : ℝ) (x : Coord) (j : Fin 3) (v : Plane) :=
  (lead j z).1 • ((glass x j * lever x j)⁻¹ • v)

theorem absorb_add (z : ℝ) (x : Coord) (j i : Fin 3) (v : Plane) :
    absorb z x j (v + (lever x i)⁻¹ • lead i z) =
    absorb z x j v + crossTerm x i j • wavePair z i j := by
  simp only [absorb,crossTerm,wavePair,div_eq_mul_inv,mul_inv_rev]
  module

theorem absorb_launch (z : ℝ) (x : Coord) (j : Fin 3) :
    absorb z x j (launch x) =
      beamTerm x j 16 • ((lead j z).1,(0:ℝ)) +
      beamTerm x j 17 • ((0:ℝ),(lead j z).1) := by
  ext <;> simp [absorb,launch,beamTerm,div_eq_mul_inv] <;> ring

def losses (z : ℝ) (x : Coord) (i : Fin 3) (v : Plane) :=
  diagonal x i • wavePair z i i + absorb z x i v

def tilted (z : ℝ) (x : Coord) (i : Fin 3) (v : Plane) :=
  v + (lever x i)⁻¹ • lead i z

theorem separate_losses (z : ℝ) (x : Coord) :
    let a := launch x
    let b := tilted z x 0 a
    let c := tilted z x 1 b
    losses z x 0 a + losses z x 1 b + losses z x 2 c =
      ∑ k : Fin 12, coeff x k • response z k := by
  simp only [losses,tilted,absorb_add,absorb_launch]
  have expand (f : Fin 12 → Plane) : ∑ k, f k =
      f 0 + f 1 + f 2 + f 3 + f 4 + f 5 + f 6 + f 7 + f 8 + f 9 + f 10 + f 11 := by
    simp only [Fin.sum_univ_succ,Finset.univ_eq_empty,Finset.sum_empty,add_zero]
    abel
  rw [expand]
  let W := wavePair z
  change _ =
    diagonal x 0 • W 0 0 + crossTerm x 0 1 • W 0 1 + diagonal x 1 • W 1 1 +
    crossTerm x 0 2 • W 0 2 + crossTerm x 1 2 • W 1 2 + diagonal x 2 • W 2 2 +
    beamTerm x 0 16 • ((lead 0 z).1,(0:ℝ)) + beamTerm x 1 16 • ((lead 1 z).1,(0:ℝ)) +
    beamTerm x 2 16 • ((lead 2 z).1,(0:ℝ)) + beamTerm x 0 17 • ((0:ℝ),(lead 0 z).1) +
    beamTerm x 1 17 • ((0:ℝ),(lead 1 z).1) + beamTerm x 2 17 • ((0:ℝ),(lead 2 z).1)
  unfold W
  abel

#print axioms absorb_add
#print axioms absorb_launch
#print axioms separate_losses
end Wedge.Fold.Physical
