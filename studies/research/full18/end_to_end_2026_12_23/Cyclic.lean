import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/- A doubly infinite real sequence obtained by repeating the integer
   command table. Both the seam step and negative indices are included. -/
namespace PhaseScan

def cyclic (d : ℕ) (k : ℤ) : ℕ := (k % (d:ℤ)).toNat

def replaySeq (d : ℕ) (z : ℕ → ℤ) (k : ℤ) : ℝ := (z (cyclic d k) : ℝ)

private theorem cast_mod (a b : ℕ) : ((a%b:ℕ):ℤ) = (a:ℤ) % b := by norm_cast

private theorem cyclic_cast {d : ℕ} (hd : 0<d) (k : ℤ) :
    (cyclic d k:ℤ) = k % (d:ℤ) :=
  Int.toNat_of_nonneg (Int.emod_nonneg _ (by positivity))

theorem cyclic_lt {d : ℕ} (hd : 0<d) (k : ℤ) : cyclic d k < d := by
  have h : (cyclic d k:ℤ) < (d:ℤ) := by
    rw [cyclic_cast hd]
    exact Int.emod_lt_of_pos _ (by positivity)
  exact_mod_cast h

theorem cyclic_nat {d j : ℕ} (hj : j<d) : cyclic d (j:ℤ) = j := by
  unfold cyclic
  rw [Int.emod_eq_of_lt (by positivity) (by exact_mod_cast hj),Int.toNat_natCast]

theorem replay_period (d : ℕ) (z : ℕ → ℤ) (i : ℤ) :
    replaySeq d z (i+d) = replaySeq d z i := by
  unfold replaySeq cyclic
  rw [Int.add_emod_right]

theorem replay_step {d : ℕ} {z : ℕ → ℤ} (hd : 0<d)
    (hs : ∀ i : ℕ, i<d → |z ((i+1)%d) - z i| ≤ 1) (i : ℤ) :
    |replaySeq d z (i+1)-replaySeq d z i| ≤ 1 := by
  have h : cyclic d (i+1) = (cyclic d i + 1)%d := by
    apply Int.ofNat_inj.mp
    rw [cyclic_cast hd, cast_mod, Int.natCast_add, Int.natCast_one,
      cyclic_cast hd, Int.add_emod i 1, Int.add_emod (i%(d:ℤ)) 1, Int.emod_emod]
  unfold replaySeq
  rw [h]
  exact_mod_cast hs _ (cyclic_lt hd i)

theorem cyclic_lift {n m : ℕ} (hn : 0<n) (hm : 0<m) (k : ℤ) :
    ∃ t : ℤ, (k:ℝ) = ↑(cyclic (n*m) k % n) + (n:ℝ)*t := by
  let d := (n:ℤ)*m
  let j := cyclic (n*m) k
  have hj : (j:ℤ) = k % d := by
    dsimp [j,d]
    rw [cyclic_cast (Nat.mul_pos hn hm),Int.natCast_mul]
  refine ⟨(j:ℤ)/n + (m:ℤ)*(k/d), ?_⟩
  have h : k = ((j%n:ℕ):ℤ) + (n:ℤ)*((j:ℤ)/n + (m:ℤ)*(k/d)) := by
    rw [cast_mod, mul_add, ← add_assoc, Int.emod_add_mul_ediv, hj,
      ← mul_assoc, show (n:ℤ)*m = d by rfl, Int.emod_add_mul_ediv]
  simpa only [Int.cast_add,Int.cast_mul,Int.cast_natCast,j] using
    congrArg (fun x : ℤ => (x:ℝ)) h

end PhaseScan

#print axioms PhaseScan.cyclic_lt
#print axioms PhaseScan.cyclic_nat
#print axioms PhaseScan.replay_period
#print axioms PhaseScan.replay_step
#print axioms PhaseScan.cyclic_lift
