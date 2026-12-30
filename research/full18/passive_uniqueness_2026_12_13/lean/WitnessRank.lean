import WitnessValues
import ScannerLimit
import RankPersistence

/-!
Realize the two limiting minors by derivatives of the positive-root
three-prism scanner, with the same physical base at every column of a
given tick. This file does not assume any derivative limit.
-/
noncomputable section
open Filter Topology
namespace Wedge.Witness
open Wedge.Minor Wedge.GermJet Wedge.GermJet.Column Wedge.GermJet.Variation Wedge.Jet
open Wedge.Persistence
set_option maxHeartbeats 2300000
set_option maxRecDepth 3000

def liftV (x : Vec ℚ) : Vec ℝ := (x.1,x.2)
def line (a b : ℚ) : A := cn a + cn b * eta
def driftV (x : Vec ℚ) : Vec A := (line 0 x.1, line 0 x.2)

theorem start (a b : ℚ) : ev 0 (line a b) = a := by
  change (a:ℝ) + (b:ℝ) * 0 = a
  rw [mul_zero, add_zero]

theorem velocity (a b : ℚ) : vertical (line a b) 0 = b := by
  apply (vertical_spec (line a b)).self_of_nhds.unique
  have h := ((hasDerivAt_id' (0:ℝ)).const_mul (b:ℝ)).const_add (a:ℝ)
  rw [mul_one] at h
  exact h

theorem startV (x : Vec ℚ) : atOrigin (driftV x) = (0,0) := by
  simp only [atOrigin, driftV, vec, start, Rat.cast_zero]

theorem velocityV (x : Vec ℚ) : dVec (driftV x) = liftV x :=
  Prod.ext (velocity _ _) (velocity _ _)

/-- k is the sample number. j selects one of the fifteen independent
directions before multiplication by a clock weight. -/
def family (k j : ℕ) : Column where
  n₁ := line (4/3) (delta j 10)
  n₂ := line (7/5) (delta j 11)
  n₃ := line (3/2) (delta j 12)
  gap := line 6 (delta j 13)
  dist := line 100 (delta j 14)
  b := (1,0)
  u := liftV (rotor k 0)
  v := liftV (rotor k 1)
  w := liftV (rotor k 2)
  x := driftV (delta j 2,delta j 3)
  db := driftV (delta j 0,delta j 1)
  du := driftV (motion k 0 j)
  dv := driftV (motion k 1 j)
  dw := driftV (motion k 2 j)

theorem hardware (k j : ℕ) : (family k j).Regular := by
  have h (a b : ℚ) : (line a b).val 0 = a := start a b
  constructor <;> norm_num [family,h]

private theorem lift_response (n₁ n₂ n₃ g d v₁ v₂ v₃ vg vd : ℚ)
    (b u v w x db du dv dw : Vec ℚ) :
    liftV (response n₁ n₂ n₃ g d v₁ v₂ v₃ vg vd b u v w x db du dv dw) =
    response (n₁:ℝ) n₂ n₃ g d v₁ v₂ v₃ vg vd (liftV b) (liftV u) (liftV v)
      (liftV w) (liftV x) (liftV db) (liftV du) (liftV dv) (liftV dw) := by
  simp only [liftV, response, columns, scale, dot, add, sub]
  push_cast
  rfl

theorem realized (k j : ℕ) :
    dVec (family k j).correction = liftV (baseRate k j) := by
  rw [(family k j).rate (hardware k j) (startV _),baseRate,lift_response]
  have base : liftV (1,0) = (1,0) := by simp [liftV]
  simp only [family, start, velocity, velocityV, base]

theorem base_limit (k j : ℕ) (y : Bool) :
    Tendsto (fun t => deriv ((family k j).trace y t) 0 / t^2)
      (𝓝[>] (0:ℝ)) (𝓝 ((if y then (baseRate k j).2 else (baseRate k j).1 : ℚ) : ℝ)) := by
  have e : vertical (coord y (family k j).correction) 0 =
      ((if y then (baseRate k j).2 else (baseRate k j).1 : ℚ) : ℝ) := by
    cases y
    · exact congrArg Prod.fst (realized k j)
    · exact congrArg Prod.snd (realized k j)
  rw [← e]
  exact (family k j).trace_limit (hardware k j) y

/-- A square minor of the scaled real screen derivatives. -/
def measured (n : ℕ) (t : ℝ) : Matrix (Fin n) (Fin n) ℝ := Matrix.of fun i j =>
  let k := i.val / 2
  let m := source n j.val
  (weight k m : ℝ) * (deriv ((family k (indexU m)).trace (axis i.val) t) 0 / t^2)

theorem limiting {n : ℕ} (ok : (List.range n).all (compareRow n) = true)
    (i j : Fin n) :
    Tendsto (fun t => measured n t i j) (𝓝[>] (0:ℝ)) (𝓝 (target n i j)) := by
  have cast (r : Fr) : ((r.value : ℚ) : ℝ) = (r.value : ℝ) := by
    simp [Fr.value]
  have e : (computed n i j : ℝ) = target n i j := by
    rw [compareEntry ok i j,cast]
    rfl
  rw [← e,computed,Rat.cast_mul]
  exact tendsto_const_nhds.mul (base_limit _ _ _)

/-- Eventual simultaneous nonsingularity for the actual 17-tick lifted
minor and the first-nine-position minor. -/
theorem both_real :
    ∀ᶠ t in 𝓝[>] (0:ℝ), Function.Injective (measured 33 t).mulVec ∧
      Function.Injective (measured 18 t).mulVec :=
  both_persist _ _ (limiting compare33) (limiting compare18)

#print axioms hardware
#print axioms realized
#print axioms base_limit
#print axioms limiting
#print axioms both_real
end Wedge.Witness
