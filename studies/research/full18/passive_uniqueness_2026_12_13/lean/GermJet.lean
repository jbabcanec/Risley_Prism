import Mathlib.Analysis.Analytic.Constructions
import Mathlib.Analysis.Analytic.IteratedFDeriv
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.FDeriv.Prod
import Mathlib.RingTheory.Ideal.Quotient.Operations
import Mathlib.Topology.Instances.Real.Lemmas
import Mathlib.Tactic.Ring
open Filter Topology
namespace Wedge.GermJet
noncomputable section
abbrev T := ℝ × ℝ

/-- Functions analytic near the axial ray. The first variable scales
the wedges; the second follows one hardware variation. -/
def functions : Subring (T → ℝ) where
  carrier := {f | AnalyticAt ℝ f 0}
  add_mem' := fun ha hb => AnalyticAt.add ha hb
  zero_mem' := analyticAt_const
  neg_mem' := fun ha => AnalyticAt.neg ha
  one_mem' := analyticAt_const
  mul_mem' := fun ha hb => AnalyticAt.mul ha hb

abbrev A := ↥functions

def eps : A := ⟨fun v => v.1, analyticAt_fst⟩
def eta : A := ⟨fun v => v.2, analyticAt_snd⟩
def cn (c : ℝ) : A := ⟨fun _ => c, analyticAt_const⟩

theorem analytic (f : A) : AnalyticAt ℝ (f : T → ℝ) 0 := f.property

/-- Local ideal (t³,s²). A term of order t²s is deliberately retained. -/
def dropped : Ideal A where
  carrier := {f | ∃ g h : A, ∀ᶠ v : T in 𝓝 0,
    f.val v = v.1^3 * g.val v + v.2^2 * h.val v}
  zero_mem' := by
    refine ⟨0,0,Eventually.of_forall ?_⟩
    intro v
    change (0:ℝ) = v.1^3 * 0 + v.2^2 * 0
    ring
  add_mem' := by
    rintro a b ⟨g,h,p⟩ ⟨u,v,q⟩
    refine ⟨g+u,h+v,?_⟩
    filter_upwards [p,q] with x ha hb
    change a.val x + b.val x = x.1^3 * (g.val x + u.val x) + x.2^2 * (h.val x + v.val x)
    rw [ha,hb]
    ring
  smul_mem' := by
    rintro a b ⟨g,h,p⟩
    refine ⟨a*g,a*h,?_⟩
    filter_upwards [p] with x hx
    change a.val x * b.val x = x.1^3 * (a.val x * g.val x) + x.2^2 * (a.val x * h.val x)
    rw [hx]
    ring

abbrev J := A ⧸ dropped
def πj : A →+* J := Ideal.Quotient.mk dropped

theorem same {a b : A} (eq : a.val =ᶠ[𝓝 (0:T)] b.val) : πj a = πj b := by
  apply Ideal.Quotient.eq.mpr
  refine ⟨0,0,?_⟩
  filter_upwards [eq] with x hx
  change a.val x - b.val x = x.1^3 * 0 + x.2^2 * 0
  rw [hx]
  ring

theorem unit {a : A} (nz : a.val 0 ≠ 0) : ∃ b : J, πj a * b = 1 := by
  let b : A := ⟨a.val⁻¹, (analytic a).inv nz⟩
  refine ⟨πj b, ?_⟩
  rw [← map_mul, ← map_one πj]
  apply same
  filter_upwards [(analytic a).continuousAt.eventually_ne nz] with x hx
  exact mul_inv_cancel₀ hx

theorem nil3 : πj eps * πj eps * πj eps = 0 := by
  rw [← map_mul, ← map_mul]
  apply Ideal.Quotient.eq_zero_iff_mem.mpr
  refine ⟨1,0,Eventually.of_forall ?_⟩
  intro v
  change v.1 * v.1 * v.1 = v.1^3 * 1 + v.2^2 * 0
  ring

theorem nil2 : πj eta * πj eta = 0 := by
  rw [← map_mul]
  apply Ideal.Quotient.eq_zero_iff_mem.mpr
  refine ⟨0,1,Eventually.of_forall ?_⟩
  intro v
  change v.2*v.2 = v.1^3 * 0 + v.2^2 * 1
  ring

def vertical (f : A) (t : ℝ) : ℝ := fderiv ℝ f.val (t,0) (0,1)

theorem regular (f : A) : ContinuousAt (vertical f) 0 := by
  have stage : ContinuousAt (fun t : ℝ => (t,(0 : ℝ))) 0 :=
    continuousAt_id.prodMk_nhds continuousAt_const
  have h : ContinuousAt (fderiv ℝ f.val) ((fun t : ℝ => (t,(0:ℝ))) 0) :=
    (analytic f).fderiv.continuousAt
  have c : ContinuousAt (fun t : ℝ => fderiv ℝ f.val (t,0)) 0 :=
    h.tendsto.comp stage.tendsto
  exact c.clm_apply continuousAt_const

theorem vertical_spec (f : A) :
    ∀ᶠ t : ℝ in 𝓝 0, HasDerivAt (fun s => f.val (t,s)) (vertical f t) 0 := by
  have stage : ContinuousAt (fun t : ℝ => (t,(0 : ℝ))) 0 :=
    continuousAt_id.prodMk_nhds continuousAt_const
  have near : ∀ᶠ t : ℝ in 𝓝 0, AnalyticAt ℝ f.val (t,0) :=
    stage.eventually (analytic f).eventually_analyticAt
  filter_upwards [near] with t h
  have path := (hasFDerivAt_const (𝕜:=ℝ) t (0:ℝ)).prodMk (hasFDerivAt_id (𝕜:=ℝ) (0:ℝ))
  exact (h.differentiableAt.hasFDerivAt.comp (0:ℝ) path).hasDerivAt

/-- Equality in J controls the *actual* derivative w.r.t. the second
argument as t tends to zero from the right. No remainder bound is assumed. -/
theorem error_limit {f : A} (eq : πj f = 0) :
    Tendsto (fun t => deriv (fun s => f.val (t,s)) 0 / t^2)
      (𝓝[>] (0:ℝ)) (𝓝 0) := by
  obtain ⟨g,h,rem⟩ := Ideal.Quotient.eq_zero_iff_mem.mp eq
  change ∀ᶠ v : T in 𝓝 ((0,0):T), _ at rem
  rw [nhds_prod_eq] at rem
  have lim : Tendsto (fun t => t * vertical g t) (𝓝[>] (0:ℝ)) (𝓝 0) := by
    have along : ContinuousAt (fun t => t * vertical g t) 0 := continuousAt_id.mul (regular g)
    simpa using along.continuousWithinAt (s := Set.Ioi (0:ℝ)) |>.tendsto
  apply lim.congr'
  filter_upwards [rem.curry.filter_mono nhdsWithin_le_nhds,
    (vertical_spec g).filter_mono nhdsWithin_le_nhds,
    (vertical_spec h).filter_mono nhdsWithin_le_nhds, self_mem_nhdsWithin] with t he hg hh ht
  have nn : t ≠ 0 := ne_of_gt ht
  have v : HasDerivAt (fun s => f.val (t,s)) (t^3 * vertical g t) 0 := by
    have idD := hasDerivAt_id' (0:ℝ)
    have sqD : HasDerivAt (fun s : ℝ => s^2) 0 0 := by
      simpa only [pow_two, Pi.mul_def, zero_mul, mul_zero, add_zero] using idD.mul idD
    have d := (hg.const_mul (t^3)).add (sqD.mul hh)
    simp only [pow_two, zero_mul, add_zero] at d
    simp only [pow_two] at he
    exact d.congr_of_eventuallyEq he
  rw [v.deriv, eq_div_iff (pow_ne_zero 2 nn)]
  ring

/-- The two low orders may vary with t but must be independent of s. -/
theorem normalized_limit {f b g : A}
    (fixed : ∀ t s : ℝ, b.val (t,s) = b.val (t,0))
    (eq : πj f = πj b + πj eps * πj eps * πj g) :
    Tendsto (fun t => deriv (fun s => f.val (t,s)) 0 / t^2)
      (𝓝[>] (0:ℝ)) (𝓝 (vertical g 0)) := by
  let r := f - (b + eps * eps * g)
  have hr : πj r = 0 := by simp only [r, map_sub, map_add, map_mul, eq, sub_self]
  have lim := (error_limit hr).add ((regular g).continuousWithinAt (s := Set.Ioi 0)).tendsto
  rw [zero_add] at lim
  apply lim.congr'
  filter_upwards [(vertical_spec g).filter_mono nhdsWithin_le_nhds,
    (vertical_spec f).filter_mono nhdsWithin_le_nhds, self_mem_nhdsWithin] with t hg hf ht
  have nn : t ≠ 0 := ne_of_gt ht
  have hb : HasDerivAt (fun s => b.val (t,s)) 0 0 :=
    (hasDerivAt_const (0:ℝ) (b.val (t,0))).congr_of_eventuallyEq (Eventually.of_forall (fixed t))
  have dr : HasDerivAt (fun s => r.val (t,s)) (vertical f t - (0 + t*t*vertical g t)) 0 :=
    hf.sub (hb.add (hg.const_mul (t*t)))
  rw [dr.deriv, hf.deriv, eq_div_iff (pow_ne_zero 2 nn), add_mul,
    div_mul_cancel₀ _ (pow_ne_zero 2 nn)]
  ring

#print axioms normalized_limit
#print axioms nil3
#print axioms nil2
#print axioms error_limit
end
end Wedge.GermJet