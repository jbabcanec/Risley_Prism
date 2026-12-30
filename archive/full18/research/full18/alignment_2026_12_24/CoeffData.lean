import CoeffAnalytic
import CoeffScalar
/-! Propagate the scalar derivatives through the optical coordinates.
The beam variable is kept symbolic on the two real branches. -/
noncomputable section
open Filter Topology
namespace Wedge.Fold.Physical
set_option maxHeartbeats 4000000
set_option maxRecDepth 7000

def glassJet (v : Coord) : Fin 3 → Jet :=
  ![⟨4/3,v 11,0⟩,⟨7/5,v 12,0⟩,⟨3/2,v 13,0⟩]

def leverJet (v : Coord) : Fin 3 → Jet :=
  let a := (Jet.fixed 3).over (glassJet v 1)
  let b := (Jet.fixed 3).over (glassJet v 2)
  let d : Jet := ⟨100,v 15,0⟩
  let g : Jet := ⟨6,v 14,0⟩
  ![d.plus ((((Jet.fixed 2).times g).plus a).plus b),d.plus (g.plus b),d.plus (Jet.fixed 0)]

def diagJet (v : Coord) (i : Fin 3) :=
  (Jet.fixed 1).over (((glassJet v i).minus (Jet.fixed 1)).times
    ((leverJet v i).times (leverJet v i)))

def crossJet (v : Coord) (i j : Fin 3) :=
  (Jet.fixed 1).over (((leverJet v i).times (glassJet v j)).times (leverJet v j))

def beamJet (v : Coord) (i : Fin 3) (b : ℝ) (j : Fin 18) :=
  (Jet.mk b (v j) 0).over ((glassJet v i).times (leverJet v i))

def jets (t : ℝ) (v : Coord) : Fin 12 → Jet :=
  ![diagJet v 0,crossJet v 0 1,diagJet v 1,crossJet v 0 2,crossJet v 1 2,
    diagJet v 2,beamJet v 0 (value t u) 16,beamJet v 1 (value t u) 16,
    beamJet v 2 (value t u) 16,beamJet v 0 0 17,beamJet v 1 0 17,beamJet v 2 0 17]

theorem glass_fits (t : ℝ) (v : Coord) (i : Fin 3) :
    Fits (fun r => glass (point t + r • v) i) (glassJet v i) := by
  fin_cases i
  · exact Fits.affine (4/3) (v 11)
  · exact Fits.affine (7/5) (v 12)
  · exact Fits.affine (3/2) (v 13)

theorem lever_fits (t : ℝ) (v : Coord) (i : Fin 3) :
    Fits (fun r => lever (point t + r • v) i) (leverJet v i) := by
  have a := (Fits.fixed 3).over (glass_fits t v 1) (by
    rw [zero_smul,add_zero]; exact glass_ne t 1)
  have b := (Fits.fixed 3).over (glass_fits t v 2) (by
    rw [zero_smul,add_zero]; exact glass_ne t 2)
  have d := Fits.affine 100 (v 15)
  have g := Fits.affine 6 (v 14)
  fin_cases i
  · exact d.plus ((((Fits.fixed 2).times g).plus a).plus b)
  · exact d.plus (g.plus b)
  · exact d.plus (Fits.fixed 0)

theorem diag_fits (t : ℝ) (v : Coord) (i : Fin 3) :
    Fits (fun r => diagonal (point t + r • v) i) (diagJet v i) := by
  have g := (glass_fits t v i).minus (Fits.fixed 1)
  have h := lever_fits t v i
  simp only [diagonal,pow_two]
  exact (Fits.fixed 1).over (g.times (h.times h)) (by
    rw [zero_smul,add_zero]
    exact mul_ne_zero (contrast_ne t i) (mul_ne_zero (lever_ne t i) (lever_ne t i)))

theorem cross_fits (t : ℝ) (v : Coord) (i j : Fin 3) :
    Fits (fun r => crossTerm (point t + r • v) i j) (crossJet v i j) := by
  exact (Fits.fixed 1).over
    (((lever_fits t v i).times (glass_fits t v j)).times (lever_fits t v j)) (by
      rw [zero_smul,add_zero]
      exact mul_ne_zero (mul_ne_zero (lever_ne t i) (glass_ne t j)) (lever_ne t j))

theorem beam_fits (t : ℝ) (v : Coord) (i : Fin 3) (j : Fin 18) :
    Fits (fun r => beamTerm (point t + r • v) i j) (beamJet v i (point t j) j) := by
  exact (Fits.affine (point t j) (v j)).over ((glass_fits t v i).times (lever_fits t v i)) (by
    rw [zero_smul,add_zero]
    exact mul_ne_zero (glass_ne t i) (lever_ne t i))

theorem coeff_fits (t : ℝ) (v : Coord) (k : Fin 12) :
    Fits (fun r => coeff (point t + r • v) k) (jets t v k) := by
  fin_cases k
  · exact diag_fits t v 0
  · exact cross_fits t v 0 1
  · exact diag_fits t v 1
  · exact cross_fits t v 0 2
  · exact cross_fits t v 1 2
  · exact diag_fits t v 2
  · exact beam_fits t v 0 16
  · exact beam_fits t v 1 16
  · exact beam_fits t v 2 16
  · exact beam_fits t v 0 17
  · exact beam_fits t v 1 17
  · exact beam_fits t v 2 17

#print axioms glass_fits
#print axioms lever_fits
#print axioms diag_fits
#print axioms cross_fits
#print axioms beam_fits
#print axioms coeff_fits
end Wedge.Fold.Physical
