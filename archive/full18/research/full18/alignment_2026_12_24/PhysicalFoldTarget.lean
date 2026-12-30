import PhysicalFoldInputRates

/-! Separated form of the second wedge coefficient and its proposed
scaled-time Taylor coefficients. -/
noncomputable section
open Real Filter Topology
namespace Wedge.Fold.Physical
open Wedge.AnalyticOptics

def diagonal (x : Coord) (i : Fin 3) : ℝ :=
  1 / ((glass x i - 1) * lever x i ^ 2)

def crossTerm (x : Coord) (i j : Fin 3) : ℝ :=
  1 / (lever x i * glass x j * lever x j)

def beamTerm (x : Coord) (i : Fin 3) (a : Fin 18) : ℝ :=
  x a / (glass x i * lever x i)

def coeff (x : Coord) : Fin 12 → ℝ :=
  ![diagonal x 0,crossTerm x 0 1,diagonal x 1,crossTerm x 0 2,crossTerm x 1 2,
    diagonal x 2,beamTerm x 0 16,beamTerm x 1 16,beamTerm x 2 16,
    beamTerm x 0 17,beamTerm x 1 17,beamTerm x 2 17]

def alpha (x : Coord) (i : Fin 3) : Plane := (x (idx i 2),x (idx i 5))

def rot (z : ℝ) (v : Plane) : Plane :=
  (v.1 * cos z - v.2 * sin z,v.1 * sin z + v.2 * cos z)

def quarter (v : Plane) : Plane := (-v.2,v.1)

def motion (z : ℝ) (x : Coord) (i : Fin 3) : Plane :=
  rot (freq i*z) (alpha x i) + (z*x (idx i 8)) • quarter (lead i z)

def wavePair (z : ℝ) (i j : Fin 3) : Plane :=
  (lead j z).1 • lead i z

def response (z : ℝ) : Fin 12 → Plane :=
  ![wavePair z 0 0,wavePair z 0 1,wavePair z 1 1,wavePair z 0 2,wavePair z 1 2,
    wavePair z 2 2,((lead 0 z).1,0),((lead 1 z).1,0),((lead 2 z).1,0),
    (0,(lead 0 z).1),(0,(lead 1 z).1),(0,(lead 2 z).1)]

def limitMap (z : ℝ) (x : Coord) : Plane :=
  beta x + (∑ i : Fin 3, motion z x i) - ∑ k : Fin 12, coeff x k • response z k

def prediction (t : ℝ) (x : Coord) (row : ℕ) : ℝ :=
  (∑ j : Fin 11, value t (lift (linear row j)) * x (Fin.castLE (by decide : 11 ≤ 18) j)) +
  ∑ k : Fin 12, value t (lift (weight row k)) * coeff x k

def predictPlane (t : ℝ) (x : Coord) (i : ℕ) : Plane :=
  (prediction t x i,prediction t x (i+9))

theorem prediction_pair (t : ℝ) (x : Coord) (i : ℕ) :
    predictPlane t x i = (prediction t x i,prediction t x (i+9)) := rfl

#print axioms prediction_pair
end Wedge.Fold.Physical
