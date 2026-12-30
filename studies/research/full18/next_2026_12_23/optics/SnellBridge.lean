import SnellScreen
import WitnessBridge
import GainBounds

/- The only one-slot hypothesis here identifies the raw rays. The gain
   identities, differential bounds and supporting lines are all conclusions. -/
namespace PhaseScan
variable {m n : ℕ} {T P : Type*} {trace : T → Spot}

def SnellOne (f : T → Spot) : Prop :=
  ∃ o : Optic, o.Prior ∧ ∃ phase : T → ℝ, ∀ i, f i = o.screen (phase i)

theorem snell_one_supported (h : SnellOne trace) :
    ∀ t, ∃ u v : ℝ, u^2+v^2=1 ∧
      ∀ s, (trace s).1*u+(trace s).2*v ≤ (trace t).1*u+(trace t).2*v := by
  obtain ⟨o,p,phase,he⟩ := h
  apply snell_gain_support p (o.flat o.px o.qx) (o.flat o.py o.qy) o.scale (snell_scale_pos p)
  intro i
  rw [he]
  exact snell_parametrized p phase i

theorem snell_minimum_two {z : Fin m → Spot} {e : ℝ} (M : ScannerModel P)
    (f : P → T → Spot) (p : P)
    (fit : ∀ q, M.admissible q → (M.error q ≤ e ↔ ScanCovers z (f q) e))
    (one : ∀ q, M.admissible q → M.count q = 1 → SnellOne (f q))
    (admissible : M.admissible p) (two : M.count p = 2)
    (sc : SpectralCertificate z e) (w : ScanCells z (f p) n e) :
    CountResult M e e (some p) :=
  spectral_minimum_two M f p fit
    (fun q h h1 => snell_one_supported (one q h h1)) admissible two sc w

end PhaseScan

#print axioms PhaseScan.snell_one_supported
#print axioms PhaseScan.snell_minimum_two
