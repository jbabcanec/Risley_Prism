import PhysicalFoldSeparate
import PhysicalFoldStage
import PhysicalFoldRotor
noncomputable section
namespace Wedge.Fold.Physical
open Wedge.AnalyticOptics
set_option maxHeartbeats 2400000
set_option maxRecDepth 5000

theorem effect (w : Full) (i : Fin 3) (v : Plane)
    (hn : 0 < glass w.2 i) (hg : 0 < gain w.2 i) :
    push (glass w.2 i) v (rotorRate w i) = tilted w.1.1 w.2 i v ∧
    increment (glass w.2 i) v (rotorRate w i) = - losses w.1.1 w.2 i v := by
  have hprod : (glass w.2 i - 1) * lever w.2 i ≠ 0 := hg.ne'
  have nr := left_ne_zero_of_mul hprod
  have nl := right_ne_zero_of_mul hprod
  constructor
  · unfold push rotorRate tilted gain
    rw [smul_smul]
    congr 2
    field_simp
  · ext <;> simp [increment,push,rotorRate,losses,diagonal,wavePair,absorb,gain]
      <;> field_simp <;> ring

def propagated (x : Coord) (u v z a b c : Plane) : Plane :=
  let p := drift (x 11) (x 14) (beta x) 0 u + a
  let i := push (x 11) 0 u
  let q := drift (x 12) (x 14) p i v + b
  let j := push (x 12) i v
  drift (x 13) (x 15) q j z + c

theorem linear_prop (x : Coord) (u v z a b c : Plane) :
    propagated x u v z a b c =
      beta x + (gain x 0 • u + gain x 1 • v + gain x 2 • z) + (a + b + c) := by
  have a0 : gain x 0 = (x 11-1)*(x 15+(2*x 14 + 3/x 12+3/x 13)) := rfl
  have a1 : gain x 1 = (x 12-1)*(x 15+(x 14+3/x 13)) := rfl
  have a2 : gain x 2 = (x 13-1)*(x 15+0) := rfl
  rw [a0,a1,a2]
  unfold propagated drift push
  module

def acceleration (w : Full) : Plane :=
  let v := launch w.2
  let a := fun i => rotorRate w i
  let b := fun i => rotorAccel w i
  let p := push (w.2 11) v (a 0)
  let q := push (w.2 12) p (a 1)
  propagated w.2 (b 0) (b 1) (b 2)
    (increment (w.2 11) v (a 0)) (increment (w.2 12) p (a 1))
    (increment (w.2 13) q (a 2))

theorem acceleration_eq (w : Full) (hn : ∀ i, 0 < glass w.2 i)
    (hg : ∀ i, 0 < gain w.2 i) : acceleration w = limitMap w.1.1 w.2 := by
  have aux (i : Fin 3) : gain w.2 i • rotorAccel w i = motion w.1.1 w.2 i :=
    smul_inv_smul₀ (hg i).ne' _
  have ef (i : Fin 3) (v : Plane) := effect w i v (hn i) (hg i)
  let a := launch w.2
  let b := tilted w.1.1 w.2 0 a
  let c := tilted w.1.1 w.2 1 b
  have f0 : push (w.2 11) a (rotorRate w 0) = b := (ef 0 a).1
  have f1 : push (w.2 12) b (rotorRate w 1) = c := (ef 1 b).1
  have j0 : increment (w.2 11) a (rotorRate w 0) = - losses w.1.1 w.2 0 a := (ef 0 a).2
  have j1 : increment (w.2 12) b (rotorRate w 1) = - losses w.1.1 w.2 1 b := (ef 1 b).2
  have j2 : increment (w.2 13) c (rotorRate w 2) = - losses w.1.1 w.2 2 c := (ef 2 c).2
  simp only [acceleration,linear_prop,aux]
  rw [f0,f1,j0,j1,j2,limitMap,Fin.sum_univ_three,← separate_losses]
  dsimp only [a,b,c]
  abel

#print axioms effect
#print axioms linear_prop
#print axioms acceleration_eq
end Wedge.Fold.Physical
