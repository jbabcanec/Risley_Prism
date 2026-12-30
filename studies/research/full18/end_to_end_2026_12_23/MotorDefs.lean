import Kernel
import Pair

namespace PhaseScan
open Real
noncomputable section

def cmdLine (a : ℤ → ℝ) := smoothTick quarticTick (tickLine a)
def ct (n : ℕ) (x : ℝ) := 2*π*x/n
def cu (n : ℕ) (a : ℤ → ℝ) (x : ℝ) := 2*π*cmdLine a x/(5*n)

/-- Physical limits for the three slots. The forward source is normalized
    in Train.Prior. The slope bounds here are the actual angle caps. -/
def Train.December {T : Type*} (w : Train T) : Prop :=
  w.Prior ∧ |w.tx| ≤ tan (π/90) ∧ |w.ty| ≤ tan (π/90) ∧
  w.a.r ≤ tan (π/10) ∧ w.b.r ≤ tan (π/10) ∧ w.c.r ≤ tan (π/10) ∧
  1/2 ≤ w.G ∧ w.D ≤ 200

/-- Time in seconds for one mean turn per second, phase in turns. -/
def motorPhase (n : ℕ) (θ : ℝ → ℝ) (t : ℝ) := θ (n*t)/(2*π)

def PhaseOK (turns : ℕ) (f : ℝ → ℝ) : Prop :=
  (∀ s t, t ≠ s → 4/5 ≤ slope f s t ∧ slope f s t ≤ 6/5) ∧
  (∀ s v, HasDerivAt f v s → 4/5 ≤ v ∧ v ≤ 6/5) ∧
  (∀ t, f (t+turns)-f t = turns)

structure MotorOK (n turns : ℕ) (a : ℤ → ℝ) : Prop where
  hn : 0 < n
  ht : 0 < turns
  limits : (Pair.train (ct n) (cu n a)).December
  count : (Pair.train (ct n) (cu n a)).count = 2
  transmits : ∀ x, (Pair.train (ct n) (cu n a)).transmits x
  fixed : ∀ x, (Pair.train (ct n) (cu n a)).α x = 0
  second : PhaseOK turns (motorPhase n (Pair.train (ct n) (cu n a)).β)
  third : PhaseOK turns (motorPhase n (Pair.train (ct n) (cu n a)).γ)
  closes : ∀ x, (Pair.train (ct n) (cu n a)).trace (x+(n*turns:ℕ)) =
                (Pair.train (ct n) (cu n a)).trace x

end
end PhaseScan
