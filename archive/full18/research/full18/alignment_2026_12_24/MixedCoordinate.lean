import MixedOrbit

/-! Make a transcendental coordinate the last element of a basis.
The remaining coefficients can be closed algebraically inside the
ambient field without absorbing this coordinate. -/
noncomputable section
namespace Wedge.Mixed
open Wedge.Cover Wedge.Flow Wedge.Graph Wedge.LastAxis Wedge.Angular Wedge.Terminal
open Wedge.OpticalDescent Wedge.Radicals Wedge.Ordered Wedge.Impact Wedge.Spatial
local notation "Diff" => Wedge.EulerExponents.Derivation
set_option maxHeartbeats 2400000
set_option maxRecDepth 4500
variable {L : Type} [Field L]

open IntermediateField
open scoped IntermediateField
open Wedge.RotorRadical
variable [IsAlgClosed L] {F : Subfield L} {x : L}

theorem coordinate (h : Transcendental F x) :
    ∃ K : Subfield L, F ≤ K ∧ IsAlgClosed K ∧ x ∉ K ∧
      ∀ (φ : RatFunc K →+* L), emb φ = K.subtype → φ RatFunc.X = x →
        let _ := φ.toAlgebra
        Algebra.IsAlgebraic (RatFunc K) L := by
  have indep : AlgebraicIndepOn F id ({x} : Set L) :=
    (algebraicIndependent_singleton_iff (⟨x,Set.mem_singleton x⟩ : ({x} : Set L))).mpr h
  obtain ⟨S,sub,b⟩ := exists_isTranscendenceBasis_superset indep
  let i : S := ⟨x,sub (Set.mem_singleton x)⟩
  let T := ({i} : Set S)ᶜ
  let A := adjoin F (Subtype.val '' T)
  let M := algebraicClosure A L
  let K := M.toSubfield
  have fk : F ≤ K := by
    intro y hy
    exact M.algebraMap_mem (algebraMap F A ⟨y,hy⟩)
  have closed : IsAlgClosed K := (algebraicClosure.isAlgClosure A L).isAlgClosed
  have out : x ∉ K := by
    intro hx
    exact b.1.transcendental_adjoin (s:=T) (i:=i) (by simp [T])
      (isAlgebraic_adjoin_iff.mp (mem_algebraicClosure_iff.mp (show x ∈ M from hx)))
  refine ⟨K,fk,closed,out,?_⟩
  intro φ e v
  let : Algebra (RatFunc K) L := φ.toAlgebra
  let R := adjoin F (Set.range (Subtype.val : S → L))
  have alg : Algebra.IsAlgebraic R L := isAlgebraic_adjoin_iff_top.mpr b.isAlgebraic
  have up {y : L} (hy : y ∈ K) : (rotorBase φ).mem y :=
    ⟨RatFunc.C ⟨y,hy⟩,DFunLike.congr_fun e _⟩
  have inside (y : L) (hy : y ∈ R) : (rotorBase φ).mem y := by
    induction hy using IntermediateField.adjoin_induction with
    | mem z hz =>
      obtain ⟨j,rfl⟩ := hz
      by_cases hj : j = i
      · rw [hj]; exact ⟨RatFunc.X,v⟩
      apply up
      exact M.algebraMap_mem ⟨_,subset_adjoin F _ ⟨j,by simpa [T] using hj,rfl⟩⟩
    | algebraMap y => exact up (fk y.property)
    | add _ _ _ _ p q => exact (rotorBase φ).add p q
    | mul _ _ _ _ p q => exact (rotorBase φ).mul p q
    | inv w _ p =>
      obtain ⟨z,hz⟩ := p
      exact ⟨z⁻¹,by rw [map_inv₀,hz]⟩
  choose j eq using (fun y : R => inside y y.property)
  have inj := φ.injective
  let f : R →+* RatFunc K :=
    { toFun := j
      map_zero' := inj (by rw [eq,map_zero]; rfl)
      map_one' := inj (by rw [eq,map_one]; rfl)
      map_mul' := fun a b => inj (by rw [eq,map_mul,eq,eq]; rfl)
      map_add' := fun a b => inj (by rw [eq,map_add,eq,eq]; rfl) }
  let : Algebra R (RatFunc K) := f.toAlgebra
  have : IsScalarTower R (RatFunc K) L := IsScalarTower.of_algebraMap_eq (fun y => (eq y).symm)
  exact Algebra.IsAlgebraic.tower_top (K:=R) (RatFunc K)

#print axioms coordinate
end Wedge.Mixed

noncomputable section
namespace Wedge.Mixed
open Wedge.Cover Wedge.Flow Wedge.Graph Wedge.LastAxis Wedge.Angular Wedge.Terminal
open Wedge.OpticalDescent Wedge.Radicals Wedge.Ordered Wedge.Impact Wedge.Spatial
local notation "Diff" => Wedge.EulerExponents.Derivation
set_option maxHeartbeats 2400000
set_option maxRecDepth 4500
variable {L : Type} [Field L]

open Wedge.RotorRadical

theorem extend_map {R S T : Type} [Field R] [Field S] [Field T]
    [Algebra R S] [Algebra R T] [Algebra.IsAlgebraic R S] [IsAlgClosed T] :
    ∃ σ : S →+* T, ∀ x : R, σ (algebraMap R S x) = algebraMap R T x :=
  ⟨(IsAlgClosed.lift : S →ₐ[R] T).toRingHom,fun x => AlgHom.commutes _ x⟩

variable [IsAlgClosed L] {C : Subfield L} {x : L}

theorem translations (tx : Transcendental C x) :
    ∃ α : ℕ → L →+* L, (∀ n, ∀ z ∈ C, α n z = z) ∧ ∀ n, α n x = x+n := by
  obtain ⟨K,sub,ck,nx,alg⟩ := coordinate tx
  obtain ⟨φ,e,p⟩ := make_parameter K.subtype x (by
    rintro ⟨u,rfl⟩; exact nx u.property)
  have make (n : ℕ) : ∃ σ : L →+* L, (∀ z ∈ C, σ z = z) ∧ σ x = x+n := by
    obtain ⟨ψ,f,q⟩ := make_parameter K.subtype (x+n) (by
      rintro ⟨u,h⟩
      apply nx
      rw [← add_sub_cancel_right x (n:L),← h]
      exact K.sub_mem u.property (natCast_mem K _))
    obtain ⟨σ,b⟩ := @extend_map (RatFunc K) L L _ _ _ φ.toAlgebra ψ.toAlgebra (alg φ e p) _
    have j : ∀ r, σ (φ r) = ψ r := b
    refine ⟨σ,?_,by rw [← p,j,q,p]⟩
    intro z hz
    let u : K := ⟨z,sub hz⟩
    have h : σ (emb φ u) = emb ψ u := j (RatFunc.C u)
    rw [e,f] at h
    exact h
  choose α a b using make
  exact ⟨α,a,b⟩

#print axioms extend_map
#print axioms translations
end Wedge.Mixed
