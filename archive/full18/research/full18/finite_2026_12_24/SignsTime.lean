import PolyBase

/-! Transport a last-coordinate theorem to the scanner pair and time
without changing either the zero set or the local constancy condition. -/

noncomputable section
namespace Wedge.Local
open Set Filter Topology
open Wedge.Tenth Wedge.AnalyticOptics Wedge.AnalyticOptics.Record
set_option maxHeartbeats 2200000
set_option maxRecDepth 4000

abbrev TimeBase := Parameters × Parameters

def trialIso : Prop :=
  ∀ (p : Trials) (f : Trials → ℝ), AnalyticAt ℝ f p → Isolates p (fun z => z.2.2) f

theorem associate_iso
    (coord : ∀ (p : TimeBase × ℝ) (f : TimeBase × ℝ → ℝ),
      AnalyticAt ℝ f p → Isolates p Prod.snd f) :
    trialIso := by
  let L : Trials → TimeBase × ℝ := fun z => ((z.1,z.2.1),z.2.2)
  let R : TimeBase × ℝ → Trials := fun z => (z.1.1,z.1.2,z.2)
  have l (z : Trials) : AnalyticAt ℝ L z :=
    (analyticAt_fst.prod (analyticAt_fst.comp analyticAt_snd)).prod
      (analyticAt_snd.comp analyticAt_snd)
  have r (z : TimeBase × ℝ) : AnalyticAt ℝ R z :=
    (analyticAt_fst.comp analyticAt_fst).prod
      ((analyticAt_snd.comp analyticAt_fst).prod analyticAt_snd)
  intro p f a
  have active := coord (L p) (f ∘ R) (a.comp (r (L p)))
  filter_upwards [(l p).continuousAt.eventually active] with z b
  intro e loc
  exact b e ((r (L z)).continuousAt.eventually loc)

#print axioms trialIso
#print axioms associate_iso
end Wedge.Local
