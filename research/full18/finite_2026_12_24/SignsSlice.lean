import SignsCompact

/-! The finite-time conclusion also holds in the opposite order of
quantifiers. For a fixed generic scanner and any bounded speed prior,
a distinct first-nine competitor can match the additional exposure
at only finitely many times in a compact interval. -/

noncomputable section
namespace Wedge.Local
open Set Filter Topology Wedge.Formula Wedge.Tame
open Wedge.Tenth Wedge.AnalyticOptics Wedge.AnalyticOptics.Record
set_option maxHeartbeats 2200000
set_option maxRecDepth 4000

open Wedge.Publication Wedge.Dimension Wedge.Arbitrary Wedge.Fold Wedge.Specialization

variable {B a b : ℝ} {τ : Times} {x : Parameters}

def fixedScanner (B a b : ℝ) (τ : Times) (x : Parameters) :=
  {z : Trials | z.1 = x ∧ z ∈ incidence (box B) τ (Icc a b)}

theorem fixed_test (B a b : ℝ) (τ : Times) (x : Parameters) :
    Test (fixedScanner B a b τ x) := by
  have hx : Test {z : Trials | ∀ j, z.1 j = x j} :=
    Test.all fun j => Test.eq (first_inputs.coords j) (Expr.const (x j))
  have c : Test {z : Trials | z.1 = x} := hx.replace_test fun _ => funext_iff
  exact c.and (incidence_test B a b τ)

theorem fixed_local (clean : suitable τ x) :
    {t ∈ Icc a b | x ∈ exceptions (box B) τ t} ⊆
      localValues (fixedScanner B a b τ x) := by
  rintro t ⟨m,y,r,e⟩
  have g := clean y ⟨box_sub B r.1,box_sub B r.2.1,r.2.2⟩
  obtain ⟨U,op,mem,_,inj⟩ := local_inverse (flatAnalytic τ y r.2.2.2.2.1) g.1
    ((finiteChart τ).1.mem_nhds r.2.2.2.2.1)
  obtain ⟨V,sub,ov,v⟩ := mem_nhds_iff.mp (isolated g.2 e)
  let W : Set Trials := Set.univ ×ˢ (U ×ˢ V)
  refine ⟨W,isOpen_univ.prod (op.prod ov),⟨(x,y,t),⟨mem_univ _,mem,v⟩,rfl,m,r,e⟩,?_⟩
  rintro z ⟨⟨_,u,h⟩,eq,_,s,k⟩
  have same : trace τ z.2.1 = trace τ y :=
    s.2.2.2.2.2.symm.trans ((congrArg (trace τ) eq).trans r.2.2.2.2.2)
  have idy : z.2.1 = y := inj u mem (congrArg coord same)
  apply sub h
  rwa [eq,idy] at k

theorem finite_for_scanner (iso : trialIso) (clean : suitable τ x) (B a b : ℝ) :
    {t ∈ Icc a b | x ∈ exceptions (box B) τ t}.Finite :=
  (finite_of_isolates iso ((incidence_bounded B a b τ).subset (fun _ m => m.2))
    (fixed_test B a b τ x)).subset (fixed_local clean)

theorem scanner_then_times (iso : trialIso) (d : Function.Injective τ) :
    ∃ S : Set Parameters, IsMeagre S ∧ ∀ x ∉ S, ∀ B a b : ℝ,
      {t ∈ Icc a b | x ∈ exceptions (box B) τ t}.Finite :=
  ⟨_,exceptional Tangent.identification (Wedge.Fold.Physical.resolved_rank τ d),
    fun _ h => finite_for_scanner iso (Classical.byContradiction h)⟩

#print axioms fixed_test
#print axioms fixed_local
#print axioms finite_for_scanner
#print axioms scanner_then_times
end Wedge.Local
