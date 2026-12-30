import FoldReduction
import PathVelocity
import InteriorPath
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Inverse

/-! The native scanner at positive scales, including the exact signed
sine convention for the initial wedge. The variable order agrees with
the eighteen columns of the limiting fold. -/
noncomputable section
open Real Filter Topology
namespace Wedge.Fold.Physical
open Wedge.AnalyticOptics Wedge.Terminal Wedge.Witness
set_option maxHeartbeats 2000000
set_option maxRecDepth 6000

def point (t : ℝ) : Coord :=
  ![0,0,0,0,0,0,0,0,0,0,0,4/3,7/5,3/2,6,100,value t u,0]
def center (t : ℝ) : Full := (0,point t)
def idx (i : Fin 3) (j : Fin 18) := Fin.castLE (by decide : 3 ≤ 18) i + j
def freq (i : Fin 3) : ℝ := if i = 0 then 1 else if i = 1 then 5 else 25
def glass (x : Coord) (i : Fin 3) := x (idx i 11)
def lever (x : Coord) (i : Fin 3) :=
  x 15 + (if i = 0 then 2*x 14 + 3/x 12 + 3/x 13
    else if i = 1 then x 14 + 3/x 13 else 0)
def gain (x : Coord) (i : Fin 3) := (glass x i - 1) * lever x i
def length0 (x : Coord) := 6 + 2*x 14 + x 15 + 3/x 11 + 3/x 12 + 3/x 13

def q (w : Full) : Plane := (w.1.2*w.2 16,w.1.2*w.2 17)
def air (w : Full) := 1 - dot (q w) (q w)
def horizontal (w : Full) (i : Fin 3) := 1 + w.1.2*w.2 (idx i 2)
def vertical (w : Full) (i : Fin 3) := ((i.val:ℝ)+1)/10 + w.1.2*w.2 (idx i 5)
def ratio (w : Full) (i : Fin 3) := vertical w i / horizontal w i
def radial (w : Full) (i : Fin 3) :=
  horizontal w i * Real.sqrt (1 + ratio w i ^ 2) / gain w.2 i
def angular (w : Full) (i : Fin 3) := freq i + w.1.2*w.2 (idx i 8)
def native (w : Full) : Record.Native where
  rotor i := { speed := w.1.1 * angular w i / (2*π)
               wedge := arcsin (w.1.2 * radial w i)
               phase := arctan (ratio w i)
               glass := glass w.2 i }
  distance := w.2 15
  gap := w.2 14
  beam := (arctan ((q w).1 / Real.sqrt (air w)),arctan ((q w).2 / Real.sqrt (air w)))
  offset := (1 - length0 w.2 * (q w).1 + w.1.2^2 * w.2 0,
    0 - length0 w.2 * (q w).2 + w.1.2^2 * w.2 1)
def pack (w : Full) := packNative (native w)

theorem gain_pos (t : ℝ) (i : Fin 3) : 0 < gain (point t) i := by
  fin_cases i
  · change (0:ℝ) < (4/3-1)*(100 + (2*6 + 3/(7/5) + 3/(3/2)))
    norm_num
  · change (0:ℝ) < (7/5-1)*(100 + (6 + 3/(3/2)))
    norm_num
  · change (0:ℝ) < (3/2-1)*(100 + 0)
    norm_num

theorem beam {w : Full} (h : 0 < air w) :
    Record.momentum (Record.unpack (pack w)) = q w := by
  let z := Real.sqrt (air w)
  have hz : 0 < z := Real.sqrt_pos.mpr h
  have hsq : z^2 = 1 - dot (q w) (q w) := Real.sq_sqrt h.le
  have slope : Record.slope (native w) = inside (q w) z := by
    simp only [Record.slope,native,Real.tan_arctan,inside,z]
  rw [pack,unpack_packNative,Record.momentum,Record.lengthSq,slope]
  have a : 1 + dot (inside (q w) z) (inside (q w) z) = (z⁻¹)^2 := by
    simp only [dot,inside] at hsq ⊢
    field_simp
    linarith only [hsq]
  rw [a,Real.sqrt_sq (inv_pos.mpr hz).le]
  simp only [inside,div_inv_eq_mul,div_mul_cancel₀ _ hz.ne']

theorem center_mem (t : ℝ) (time : Fin 9 → ℝ) :
    pack (center t) ∈ Record.domain time := by
  change Record.Admissible time (Record.unpack (pack (center t)))
  rw [pack,unpack_packNative]
  refine ⟨⟨?_,Real.arctan_mem_Ioo _,Real.arctan_mem_Ioo _⟩,?_⟩
  · intro i
    simp [native,center,Record.Principal,Real.pi_pos]
  · have h := (nativeNear 1 0).self_of_nhds.1.2 (0 : Fin 1)
    change (Record.snapshot (nativePath 0 (0,0)) (WitnessClock.tick 0)).Strict at h
    rw [pathZero] at h
    intro k
    have eq : Record.snapshot (native (center t)) (time k) =
        Record.snapshot (centralPath 0) (WitnessClock.tick 0) := by
      simp [Record.snapshot,Record.entry,Record.momentum,Record.lengthSq,
        Record.slope,Record.face,native,centralPath,center,point,glass,idx,Fin.castLE,q]
    rwa [eq]

#print axioms gain_pos
#print axioms beam
#print axioms center_mem
end Wedge.Fold.Physical
