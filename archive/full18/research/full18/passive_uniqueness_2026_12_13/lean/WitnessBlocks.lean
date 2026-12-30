import WitnessDirections
import PhaseBridge

/-! Connect the real scaled screen columns to the algebraic phase
characterization on all 34 real coordinates, using the first 33 for
the independence test. -/
open Filter Topology
noncomputable section
namespace Wedge.Witness
open Wedge.Passive
set_option maxHeartbeats 1400000

abbrev Hwd := (Fin 7 → ℝ) × (Fin 5 → ℝ)
abbrev Ph := Fin 3 → ℝ
abbrev Obs := Fin 34 → ℝ

def hardwareBlock (t : ℝ) (h : Hwd) (i : Fin 34) :=
  (∑ j : Fin 7, direction t j i * h.1 j) +
    ∑ j : Fin 5, direction t (10+j.val) i * h.2 j
def phaseBlock (t : ℝ) (p : Ph) (i : Fin 34) :=
  ∑ j : Fin 3, direction t (7+j.val) i * p j

def blocks (t : ℝ) : Blocks Hwd Ph clock where
  A := hardwareBlock t
  B := phaseBlock t
  A0 := by funext i; simp [hardwareBlock]
  B0 := by funext i; simp [phaseBlock]
  D0 := by funext i; simp [clock]
  Dadd := by intro x y; funext i; simp [clock,mul_add]

private def join (h : Hwd) (p : Ph) : Fin 15 → ℝ := Fin.append (Fin.append h.1 p) h.2
private def pack (h : Hwd) (p : Ph) (g : Hwd) (q r : Ph) : Fin 33 → ℝ :=
  Fin.append (Fin.append (join h p) (join g q)) r

private theorem injAppend {m n : ℕ} {a c : Fin m → ℝ} {b d : Fin n → ℝ}
    (h : Fin.append a b = Fin.append c d) : a=c ∧ b=d := by
  constructor
  · funext i
    simpa only [Fin.append_left] using congrFun h (Fin.castAdd n i)
  · funext i
    simpa only [Fin.append_right] using congrFun h (Fin.natAdd m i)

private theorem injJoin {h h' : Hwd} {p p' : Ph}
    (eq : join h p = join h' p') : h=h' ∧ p=p' := by
  obtain ⟨a,b⟩ := injAppend eq
  obtain ⟨c,d⟩ := injAppend a
  exact ⟨Prod.ext c b,d⟩

theorem sumBlock (t : ℝ) (h : Hwd) (p : Ph) (i : Fin 34) :
    (∑ j : Fin 15, direction t j i * join h p j) =
      hardwareBlock t h i + phaseBlock t p i := by
  rw [Fin.sum_univ_add (a:=10) (b:=5), Fin.sum_univ_add (a:=7) (b:=3)]
  simp only [join, Fin.append_left, Fin.append_right, Fin.val_castAdd, Fin.val_natAdd,
    hardwareBlock, phaseBlock]
  exact add_right_comm _ _ _

private theorem first (t : ℝ) (i : Fin 33) (j : Fin 15) :
    measured 33 t i (Fin.castAdd 3 (Fin.castAdd 15 j)) =
      direction t j (Fin.castLE (by decide) i) := by
  rw [entry_dir t _ _ _ (by decide)]
  simp [source,weight,indexU,j.isLt]

private theorem second (t : ℝ) (i : Fin 33) (j : Fin 15) :
    measured 33 t i (Fin.castAdd 3 (Fin.natAdd 15 j)) =
      ((i.val/2:ℕ):ℝ) * direction t j (Fin.castLE (by decide) i) := by
  rw [entry_dir t _ _ _ (by decide)]
  have ha : ¬15 + j.val < 15 := by omega
  have hb : 15 + j.val < 30 := by omega
  simp only [Fin.val_castAdd, Fin.val_natAdd, source, show ¬(33 = 18 ∧ 15 ≤ 15+j.val) by omega,
    if_false,weight,indexU,ha,hb,if_true,Nat.add_sub_cancel_left,Rat.cast_natCast]

private theorem last (t : ℝ) (i : Fin 33) (j : Fin 3) :
    measured 33 t i (Fin.natAdd 30 j) =
      ((i.val/2:ℕ):ℝ) * ((i.val/2:ℕ):ℝ) * direction t (7+j.val) (Fin.castLE (by decide) i) := by
  rw [entry_dir t _ _ _ (by decide)]
  have ha : ¬30 + j.val < 15 := by omega
  have hb : ¬30 + j.val < 30 := by omega
  simp only [Fin.val_natAdd, source, show ¬(33 = 18 ∧ 15 ≤ 30+j.val) by omega,
    if_false,weight,indexU,ha,hb,Nat.add_sub_cancel_left,Rat.cast_mul,Rat.cast_natCast,
    Nat.add_comm j.val 7]

theorem apply_packed (t : ℝ) (h : Hwd) (p : Ph) (g : Hwd) (q r : Ph) (i : Fin 33) :
    (measured 33 t).mulVec (pack h p g q r) i =
      (blocks t).packed h p g q r (Fin.castLE (by decide) i) := by
  unfold Matrix.mulVec dotProduct
  rw [Fin.sum_univ_add (a:=30) (b:=3), Fin.sum_univ_add (a:=15) (b:=15)]
  simp only [pack, Fin.append_left, Fin.append_right, first,second,last]
  simp only [mul_assoc, ← Finset.mul_sum, sumBlock, Blocks.packed, blocks,
    Pi.add_apply, clock, Fin.val_castLE]
  simp only [phaseBlock, mul_add]

theorem independent {t : ℝ} (h : Function.Injective (measured 33 t).mulVec) :
    (blocks t).Independent := by
  intro a b c d e a' b' c' d' e' eq
  have full : pack a b c d e = pack a' b' c' d' e' := by
    apply h
    funext i
    rw [apply_packed,apply_packed,eq]
  obtain ⟨left,last'⟩ := injAppend full
  obtain ⟨ab,cd⟩ := injAppend left
  exact ⟨(injJoin ab).1,(injJoin ab).2,(injJoin cd).1,(injJoin cd).2,last'⟩

theorem actual_phase :
    ∀ᶠ t in 𝓝[>] (0:ℝ), (blocks t).Independent ∧
      ∀ v : Obs, ((blocks t).tangent v ∧ (blocks t).tangent (clock v)) ↔
        ∃ p, (blocks t).B p = v := by
  filter_upwards [both_real] with t h
  exact ⟨independent h.1,(blocks t).phase_iff (independent h.1)⟩

#print axioms apply_packed
#print axioms independent
#print axioms actual_phase
end Wedge.Witness
