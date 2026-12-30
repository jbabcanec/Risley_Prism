import FoldVandermonde
import FoldTaylor

/-! A sufficient local normalization statement for the lower bound.
The encoding of a positive-scale neighborhood into an admissible
scanner and the derivative identities for the extended family remain
to be verified for the physical model. -/
noncomputable section
namespace Wedge.Fold
open Filter Topology Set Wedge.AnalyticOptics

/-- Positive-scale realizations. The leading offset subtracted in the
normalization may depend on both scales and all sampling times. The
first transverse direction cosine is the scaled beam coordinate. -/
def Encoding (time : Fin 9 → ℝ) (A : Set Record.Parameters)
    (F : Full → Coord) (allowed : Full → Prop) (p : Scales) : Prop :=
  ∃ (i : Coord → Record.Parameters) (base : Nine), ∀ x, allowed (p,x) →
    i x ∈ A ∩ Record.domain time ∧
    (Record.momentum (Record.unpack (i x))).1 = p.2*x 16 ∧
    Record.trace time (i x) = outputLinear time p.1 p.2 (F (p,x)) + base

theorem reduction {time : Fin 9 → ℝ} (distinct : Function.Injective time)
    {A : Set Record.Parameters} {F : Full → Coord} {allowed : Full → Prop}
    {t : ℝ} {x : Coord} {D : Full →L[ℝ] Coord}
    (ht : t*t = (disc:ℝ))
    (admissible : ∀ᶠ y in 𝓝 ((0:Scales),x), allowed y)
    (derivative : HasStrictFDerivAt F D (0,x))
    (spatial : ∀ v : Coord, D (0,v) = direction t v)
    (second : RawTaylor F (0,x) t)
    (link : ∀ᶠ p : Scales in 𝓝 0, 0 < p.1 → 0 < p.2 → Encoding time A F allowed p) :
    Multiple time A := by
  apply obstruction ht admissible derivative spatial (raw_to_projected ht second)
  filter_upwards [link] with p hp
  intro sp ep
  obtain ⟨i,b,ok⟩ := hp sp ep
  refine ⟨i,_,output_open distinct sp.ne' ep.ne' b,fun y hy =>
    ⟨(ok y hy).1,(ok y hy).2.2⟩,?_⟩
  intro y z hy hz ne eq
  apply ne
  apply mul_left_cancel₀ ep.ne'
  rw [←(ok y hy).2.1,←(ok z hz).2.1,eq]

#print axioms reduction
end Wedge.Fold
