import TenthNative
import TenthGrid
import TenthCompact

/-! The tenth-exposure reduction in native coordinates. The prior may
have closed faces or half-open phase intervals. Strict traversal is
required only at the specified measurement times. -/
noncomputable section
open Set TopologicalSpace
namespace Wedge.Tenth
open Wedge.AnalyticOptics Wedge.AnalyticOptics.Record
set_option maxHeartbeats 1500000

def matchAt (x y : Parameters) : Set ℝ :=
  {t | valid x t ∧ valid y t ∧ posn x t = posn y t}

theorem timeCover (x y : Parameters) : IsSigmaCompact (matchAt x y) := by
  let D := {t | valid x t ∧ valid y t}
  have op : IsOpen D := (localExposure.1.preimage
    (continuous_const.prodMk continuous_id)).inter (localExposure.1.preimage
    (continuous_const.prodMk continuous_id))
  have eq : matchAt x y = {z | ∃ t ∈ D, posn x t = posn y t ∧ id t = z} := by
    ext z
    constructor
    · rintro ⟨vx,vy,e⟩
      exact ⟨z,⟨vx,vy⟩,e,rfl⟩
    · rintro ⟨t,⟨vx,vy⟩,e,rfl⟩
      exact ⟨vx,vy,e⟩
  rw [eq]
  apply compactIncidence D op.isLocallyClosed (posn x) (posn y) _ _ id continuous_id
  · intro t h
    exact (localExposure.2 (x,t) h.1).comp
      (continuous_const.prodMk continuous_id).continuousAt
  · intro t h
    exact (localExposure.2 (y,t) h.2).comp
      (continuous_const.prodMk continuous_id).continuousAt

def rivals (P : Set Parameters) (τ : Fin 9 → ℝ) (x : Parameters) : Set Parameters :=
  {y | x ∈ P ∧ y ∈ P ∧ x ≠ y ∧ x ∈ domain τ ∧ y ∈ domain τ ∧
    trace τ x = trace τ y}

abbrev Trials := Parameters × Parameters × ℝ

def casesAt (P : Set Parameters) (τ : Fin 9 → ℝ) : Set Trials :=
  {p | p.1 ∈ P ∧ p.2.1 ∈ P ∧ p.1 ≠ p.2.1 ∧ p.1 ∈ domain τ ∧ p.2.1 ∈ domain τ ∧
    valid p.1 p.2.2 ∧ valid p.2.1 p.2.2}

theorem localCases {P : Set Parameters} (prior : IsLocallyClosed P) (τ : Fin 9 → ℝ) :
    IsLocallyClosed (casesAt P τ) := by
  have cx : Continuous (fun p : Trials => p.1) := continuous_fst
  have cy : Continuous (fun p : Trials => p.2.1) := continuous_snd.fst
  have ct : Continuous (fun p : Trials => p.2.2) := continuous_snd.snd
  exact (prior.preimage cx).inter ((prior.preimage cy).inter
    (((isClosed_eq cx cy).isOpen_compl.inter (((finiteChart τ).1.preimage cx).inter
      (((finiteChart τ).1.preimage cy).inter
      ((localExposure.1.preimage (cx.prodMk ct)).inter
        (localExposure.1.preimage (cy.prodMk ct)))))).isLocallyClosed))

theorem snellCover {P : Set Parameters} (prior : IsLocallyClosed P) (τ : Fin 9 → ℝ) :
    IsSigmaCompact (additional (rivals P τ) matchAt) := by
  let f (p : Trials) := (trace τ p.1, posn p.1 p.2.2)
  let g (p : Trials) := (trace τ p.2.1, posn p.2.1 p.2.2)
  let pr (p : Trials) := (p.1,p.2.2)
  have cx : Continuous (fun p : Trials => p.1) := continuous_fst
  have cy : Continuous (fun p : Trials => p.2.1) := continuous_snd.fst
  have ct : Continuous (fun p : Trials => p.2.2) := continuous_snd.snd
  have eq : additional (rivals P τ) matchAt =
      {z | ∃ p ∈ casesAt P τ, f p = g p ∧ pr p = z} := by
    ext z
    constructor
    · rintro ⟨y,⟨hx,hy,d,dx,dy,e⟩,vx,vy,s⟩
      exact ⟨(z.1,y,z.2),⟨hx,hy,d,dx,dy,vx,vy⟩,Prod.ext e s,rfl⟩
    · rintro ⟨p,⟨hx,hy,d,dx,dy,vx,vy⟩,e,rfl⟩
      exact ⟨p.2.1,⟨hx,hy,d,dx,dy,congrArg Prod.fst e⟩,vx,vy,congrArg Prod.snd e⟩
  rw [eq]
  apply compactIncidence _ (localCases prior τ) f g _ _ pr (cx.prodMk ct)
  · rintro p ⟨_,_,_,dx,_,vx,_⟩
    exact (((finiteChart τ).2 p.1 dx).continuousAt.comp (x:=p) (f:=fun p : Trials => p.1) cx.continuousAt).prodMk
      ((localExposure.2 (p.1,p.2.2) vx).comp (x:=p) (f:=fun p : Trials => (p.1,p.2.2)) (cx.prodMk ct).continuousAt)
  · rintro p ⟨_,_,_,_,dy,_,vy⟩
    exact (((finiteChart τ).2 p.2.1 dy).continuousAt.comp (x:=p) (f:=fun p : Trials => p.2.1) cy.continuousAt).prodMk
      ((localExposure.2 (p.2.1,p.2.2) vy).comp (x:=p) (f:=fun p : Trials => (p.2.1,p.2.2)) (cy.prodMk ct).continuousAt)

#print axioms timeCover
#print axioms localCases
#print axioms snellCover
end Wedge.Tenth
