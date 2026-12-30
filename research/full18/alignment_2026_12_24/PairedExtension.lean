import PairedCharts
import PairedFields

/-! Two conjugates of the finite lift are embedded in a common
algebraically closed field along with two complete faithful charts.
The observations coincide because the original embeddings fix the
observation field. Injectivity then carries readout equality back. -/
noncomputable section
namespace Wedge.Paired
open Wedge.Graph Wedge.Tangent Wedge.OpticalDescent Wedge.Specialization
set_option maxHeartbeats 2400000
set_option maxRecDepth 5000
variable {K : Type} [Field K] [Algebra ℂ K] {ψ : ChartMap K}

theorem compare_maps (cmp : Comparison) (faith : Specialization.Faithful ψ)
    {E : Type} [Field E] [IsAlgClosed E] (u v : K →+* E)
    (fixed : ∀ z : observations ψ, u z.val = v z.val)
    (k : Fin 17) (early : k.val < 2) (i : Tag) :
    u (value (tickK ψ k) i) = v (value (tickK ψ k) i) := by
  let : Algebra ℂ E := (u.comp (algebraMap ℂ K)).toAlgebra
  let : CharZero E := ⟨by
    intro m n h
    apply Nat.cast_injective (R := ℂ)
    apply (algebraMap ℂ E).injective
    rw [map_natCast,map_natCast]
    exact h⟩
  let U : K →ₐ[ℂ] E := { u with commutes' := fun _ => rfl }
  let V : K →ₐ[ℂ] E := { v with
    commutes' := fun c => (fixed (algebraMap ℂ (observations ψ) c)).symm }
  have h := cmp (faithful_extend faith U) (faithful_extend faith V)
    (spots_agree ψ U V fixed) k early i
  rw [← readout_extend,← readout_extend] at h
  exact h

theorem fixed_embeddings (cmp : Comparison) (faith : Specialization.Faithful ψ)
    {L : Type} [Field L] [Algebra (observations ψ) L]
    (f g : (liftField ψ) →ₐ[observations ψ] L)
    (k : Fin 17) (early : k.val < 2) (i : Tag) :
    f (value (lifted ψ k) i) = g (value (lifted ψ k) i) := by
  obtain ⟨E,fe,ce,u,v,e,left,right⟩ := common_field (liftField ψ).val.toRingHom
    f.toRingHom g.toRingHom
  have fixed (z : observations ψ) : u z.val = v z.val := by
    let a := algebraMap (observations ψ) (liftField ψ) z
    have eq : f a = g a := (f.commutes z).trans (g.commutes z).symm
    exact (left a).trans ((congrArg e eq).trans (right a).symm)
  have h := compare_maps cmp faith u v fixed k early i
  apply e.injective
  have a : u ((liftField ψ).val (value (lifted ψ k) i)) = e (f (value (lifted ψ k) i)) :=
    left _
  have b : v ((liftField ψ).val (value (lifted ψ k) i)) = e (g (value (lifted ψ k) i)) :=
    right _
  rw [← a,← b,liftedValue]
  exact h

#print axioms compare_maps
#print axioms fixed_embeddings
end Wedge.Paired
