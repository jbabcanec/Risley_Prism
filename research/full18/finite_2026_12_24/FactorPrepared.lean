import PolyBase
noncomputable section
namespace Wedge.Local
open Set Filter Topology
set_option maxHeartbeats 2000000
set_option maxRecDepth 4000
variable {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- The induction step for germs whose vertical restriction is nonzero. -/
def Prepared : Prop :=
  ∀ {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E] [FiniteDimensional ℝ E]
    (p : E) (T : E → ℝ), (∀ f : E → ℝ, AnalyticAt ℝ f p → Isolates p T f) →
    ∀ f : E × ℝ → ℝ, AnalyticAt ℝ f (p,0) →
      (¬ ∀ᶠ r : ℝ in 𝓝 0, f (p,r) = 0) → Isolates (p,(0:ℝ)) (fun z => T z.1) f

#print axioms Prepared
end Wedge.Local
