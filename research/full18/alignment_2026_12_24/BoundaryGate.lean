import OrderedComparison

/-! At the first exposure, the squared index contrast times the
squared surface slope distinguishes the active part of each rotor.
This quantity is an analytic rational readout of the observations. -/
noncomputable section
namespace Wedge.Boundary
open Wedge.Graph Wedge.OpticalDescent Wedge.Witness Wedge.Identification
open Wedge.Readout Wedge.Readout.RealClock Wedge.AnalyticOptics Wedge.Specialization
open Wedge.Tangent Wedge.Terminal Wedge.Angular Filter Topology
set_option maxHeartbeats 2300000
set_option maxRecDepth 5200
variable {K : Type} [Field K] [Algebra ℂ K] {ψ : ChartMap K}

def checkRotor {R : Type} [Field R] (w : Coordinate → R) (i : Fin 3) :=
  (w (.index i)-1) *
    (w (.first i false) * w (.first i false) + w (.first i true) * w (.first i true))

def active (i : Fin 3) (x : Specialization.Params) : ℂ := checkRotor (invariant december scanner x) i

theorem active_analytic (i : Fin 3) : AnalyticOnNhd ℝ (active i) domain17 := by
  have a := invariant_analytic (.first i false)
  have b := invariant_analytic (.first i true)
  exact ((invariant_analytic (.index i)).sub analyticOnNhd_const).mul ((a.mul a).add (b.mul b))

theorem active_image (ψ : ChartMap K) (i : Fin 3) :
    ψ (restrict allowed (active i)) = checkRotor (image ψ (invariant december scanner)) i := by
  let v (j : Coordinate) := restrict allowed (fun x => invariant december scanner x j)
  change ψ ((v (.index i)-1) * (v (.first i false) * v (.first i false) +
    v (.first i true) * v (.first i true))) = _
  rw [map_mul,map_sub,map_one,map_add,map_mul,map_mul]
  rfl

theorem active_nonzero (h : Specialization.Faithful ψ) (i : Fin 3) :
    ψ (restrict allowed (active i)) ≠ 0 := by
  have p := physical h 0
  rw [active_image,checkRotor,← SensorLink.value_link ψ (.index i),
    ← SensorLink.value_link ψ (.first i false),← SensorLink.value_link ψ (.first i true)]
  fin_cases i
  · exact mul_ne_zero p.fa.nn1 p.ga.u2
  · exact mul_ne_zero p.fb.nn1 p.gb.u2
  · exact mul_ne_zero p.fc.nn1 p.gc.u2

theorem active_observed (h : Specialization.Faithful ψ) (i : Fin 3) :
    ψ (restrict allowed (active i)) ∈ observed ψ (Specialization.output scanner) := by
  let F := observed ψ (Specialization.output scanner)
  have r := Paired.descent h comparison
  rw [active_image]
  exact F.mul_mem (F.sub_mem (r (.index i)) F.one_mem)
    (F.add_mem (F.mul_mem (r (.first i false)) (r (.first i false)))
      (F.mul_mem (r (.first i true)) (r (.first i true))))

theorem active_glass {x : Specialization.Params} (one : indicesAtLeastOne x) (i : Fin 3)
    (h : active i x ≠ 0) : 1 < ((Record.unpack x).rotor i).glass := by
  apply lt_of_le_of_ne (one i)
  intro eq
  apply h
  have a : invariant december scanner x (.index i) = 1 := by
    change (((((Record.unpack x).rotor i).glass * ((Record.unpack x).rotor i).glass) : ℝ) : ℂ) = 1
    rw [← eq,one_mul,Complex.ofReal_one]
  rw [active,checkRotor,a,sub_self,zero_mul]

theorem active_wedge {x : Specialization.Params} (i : Fin 3) (h : active i x ≠ 0) :
    ((Record.unpack x).rotor i).wedge ≠ 0 := by
  intro eq
  apply h
  have z (b : Bool) : invariant december scanner x (.first i b) = 0 := by
    simp [invariant,Identification.read,component,scanner,Readout.face,december,times,eq]
  rw [active,checkRotor,z,z,zero_mul,add_zero,mul_zero]

#print axioms active_analytic
#print axioms active_image
#print axioms active_nonzero
#print axioms active_observed
#print axioms active_glass
#print axioms active_wedge
end Wedge.Boundary
