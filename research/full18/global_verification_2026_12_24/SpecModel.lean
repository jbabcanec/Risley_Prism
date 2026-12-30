import SpecFraction
import Mathlib.RingTheory.Ideal.Maximal
import Mathlib.RingTheory.Localization.FractionRing

/-!
A simultaneous generic value of all real-analytic functions on a connected
open chart. This construction does not assume an algebraic parametrization
or a preexisting readout. The target field is an ambient field only.
-/
noncomputable section
namespace Wedge.Specialization
open Filter Topology
variable {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E] {U : Set E}

/-- Analytic functions that are not identically zero form a multiplicative
set. If a product vanishes, one factor vanishes on an open patch, hence
on the whole chart. -/
def nonzeroAnalytic (op : IsOpen U) (conn : IsPreconnected U) (ne : U.Nonempty) :
    Submonoid (U → ℂ) where
  carrier := {f | ∃ g : E → ℂ, AnalyticOnNhd ℝ g U ∧ restrict U g = f ∧
    ∃ x ∈ U, g x ≠ 0}
  one_mem' := by
    obtain ⟨x,hx⟩ := ne
    exact ⟨fun _ => 1,analyticOnNhd_const,rfl,x,hx,one_ne_zero⟩
  mul_mem' := by
    rintro _ _ ⟨f,hf,rfl,x,hx,nx⟩ ⟨g,hg,rfl,y,hy,ny⟩
    refine ⟨fun z => f z * g z, hf.mul hg, rfl, ?_⟩
    by_contra vanish
    have patch : g =ᶠ[𝓝 x] (fun _ => (0 : ℂ)) := by
      filter_upwards [op.mem_nhds hx,(hf x hx).continuousAt.eventually_ne nx] with z hz nz
      exact Classical.byContradiction fun ng => vanish ⟨z,hz,mul_ne_zero nz ng⟩
    exact ny (hg.eqOn_of_preconnected_of_eventuallyEq
      analyticOnNhd_const conn hx patch hy)

theorem faithful_exists (op : IsOpen U) (conn : IsPreconnected U)
    (ne : U.Nonempty) :
    ∃ (K : Type) (_ : Field K) (_ : Algebra ℂ K)
      (ψ : (U → ℂ) →ₐ[ℂ] K), Faithful ψ := by
  classical
  let M := nonzeroAnalytic op conn ne
  have h : Disjoint (↑(⊥ : Ideal (U → ℂ)) : Set (U → ℂ)) (↑M : Set (U → ℂ)) := by
    rw [Set.disjoint_left]
    rintro f z ⟨g,_,e,x,hx,nx⟩
    have zero : f = 0 := Ideal.mem_bot.mp z
    exact nx (congrFun (e.trans zero) ⟨x,hx⟩)
  obtain ⟨P,prime,_,disj⟩ := Ideal.exists_le_prime_disjoint (⊥ : Ideal (U → ℂ)) M h
  have : P.IsPrime := prime
  let R := (U → ℂ) ⧸ P
  let K := FractionRing R
  let ψ : (U → ℂ) →ₐ[ℂ] K :=
    (IsScalarTower.toAlgHom ℂ R K).comp (Ideal.Quotient.mkₐ ℂ P)
  refine ⟨K,inferInstance,inferInstance,ψ,?_⟩
  intro f ana z x hx
  by_contra nz
  have inP : restrict U f ∈ P := by
    apply Ideal.Quotient.eq_zero_iff_mem.mp
    apply IsFractionRing.injective R K
    rw [map_zero]
    exact z
  exact Set.disjoint_left.mp disj inP ⟨f,ana,rfl,x,hx,nz⟩

#print axioms faithful_exists
end Wedge.Specialization
end
