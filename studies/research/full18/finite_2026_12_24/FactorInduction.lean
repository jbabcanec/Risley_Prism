import FactorTransfer
import FactorChart
noncomputable section
namespace Wedge.Local
open Set Filter Topology
set_option maxHeartbeats 2000000
set_option maxRecDepth 4000
variable {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- Induct on the spatial dimension. At each step the chosen spatial
line is a nonzero restriction of the time slice, and the remaining
variables include the original time coordinate. -/
theorem coordinate_rank (prep : Prepared) (n : ℕ) :
    ∀ {F : Type} [NormedAddCommGroup F] [NormedSpace ℝ F] [FiniteDimensional ℝ F],
      Module.finrank ℝ F = n → ∀ (p : F × ℝ) (f : F × ℝ → ℝ),
        AnalyticAt ℝ f p → Isolates p Prod.snd f := by
  induction n using Nat.strong_induction_on with
  | h n ih =>
    intro F _ _ _ hn p f af
    obtain ⟨x,t⟩ := p
    apply isolate_slice af
    intro g ag nz
    rcases subsingleton_or_nontrivial F with sub | non
    · have v : g (x,t) ≠ 0 := by
        intro e
        exact nz (Eventually.of_forall fun y => by rw [sub.elim y x,e])
      filter_upwards [ag.continuousAt.eventually_ne v] with z hz
      exact fun zero => (hz zero).elim
    · have slice : AnalyticAt ℝ (fun y => g (y,t)) x :=
        ag.comp (f := fun y : F => (y,t)) (analyticAt_id.prod analyticAt_const)
      obtain ⟨v,hv,regular⟩ := Factor.direction slice nz
      obtain ⟨K,lt,L,R,al,cr,id,cen,snd,line⟩ := chart x v t hv
      have small := ih (Module.finrank ℝ K) (lt.trans_eq hn) (F := K) rfl ((0:K),t)
      have hit : L ((0,t),0) = (x,t) := by rw [line,zero_smul,add_zero]
      have a : AnalyticAt ℝ (g ∘ L) ((0,t),0) :=
        (show AnalyticAt ℝ g (L ((0,t),0)) by rwa [hit]).comp (al _)
      have r : ¬ ∀ᶠ s : ℝ in 𝓝 0, (g ∘ L) ((0,t),s) = 0 := by
        simpa only [Function.comp_apply,line] using regular
      have h := prep ((0:K),t) Prod.snd small (g ∘ L) a r
      have c : Continuous L := continuous_iff_continuousAt.mpr fun z => (al z).continuousAt
      apply Isolates.section_map c cr id
      have time : Prod.snd ∘ L = fun z => z.1.2 := funext snd
      rwa [time,cen]

theorem coordinate (prep : Prepared) [FiniteDimensional ℝ E] (p : E × ℝ)
    (f : E × ℝ → ℝ) (a : AnalyticAt ℝ f p) : Isolates p Prod.snd f :=
  coordinate_rank prep (Module.finrank ℝ E) rfl p f a

#print axioms coordinate_rank
#print axioms coordinate
end Wedge.Local
