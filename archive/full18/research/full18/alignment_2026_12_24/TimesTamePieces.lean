import TimesTen

/-! Count labels that extend locally through a preconnected piece.
This uses only ambient closed sets and the relative openness of the
corresponding label on the piece. -/
noncomputable section
namespace Wedge.Tame
open Set Filter Topology TopologicalSpace Wedge.AnalyticOptics Wedge.AnalyticOptics.Record
open Wedge.Tenth Wedge.Arbitrary Wedge.Fold Wedge.GlobalReduction
set_option maxHeartbeats 2200000
set_option maxRecDepth 5000
variable {τ : Times} {P : Set Parameters}

def FinitePieces (S : Set Trials) : Prop :=
  ∃ C : Set (Set Trials), C.Finite ∧ S ⊆ ⋃₀ C ∧
    ∀ Z ∈ C, Z ⊆ S ∧ IsPreconnected Z

theorem labels {S : Set Trials} {A : Set ℝ} {F : ℝ → Set Trials}
    (pieces : FinitePieces S)
    (closed : ∀ t, IsClosed (F t))
    (op : ∀ t, ∀ p ∈ S, p ∈ F t → ∀ᶠ q in 𝓝 p, q ∈ S → q ∈ F t)
    (single : ∀ t, ∀ p ∈ F t, p.2.2 = t)
    (hit : ∀ t ∈ A, ∃ p ∈ S, p ∈ F t) : A.Finite := by
  obtain ⟨C,fin,cover,pieces⟩ := pieces
  have propagate {Z : Set Trials} (hZ : Z ∈ C)
      {t : ℝ} {p : Trials} (hp : p ∈ Z) (ft : p ∈ F t) : Z ⊆ F t := by
    obtain ⟨sub,conn⟩ := pieces Z hZ
    let U := interior {q | q ∈ S → q ∈ F t}
    have small : Z ∩ U ⊆ F t := fun _ h => (interior_subset h.2) (sub h.1)
    have inU (z : Trials) (m : z ∈ Z) (e : z ∈ F t) : z ∈ U :=
      mem_interior_iff_mem_nhds.mpr (op t z (sub m) e)
    have c : Z ⊆ U ∪ (F t)ᶜ := by
      intro z m
      by_cases e : z ∈ F t
      · exact Or.inl (inU z m e)
      exact Or.inr e
    intro z m
    by_contra n
    obtain ⟨y,my,u,v⟩ := conn U (F t)ᶜ isOpen_interior (closed t).isOpen_compl c
      ⟨p,hp,inU _ hp ft⟩ ⟨z,m,n⟩
    exact v (small ⟨my,u⟩)
  let B (Z : Set Trials) := {t | ∃ p ∈ Z, p ∈ F t}
  have unique (Z : Set Trials) (h : Z ∈ C) : (B Z).Subsingleton := by
    rintro s ⟨p,hp,fs⟩ t ⟨q,hq,ft⟩
    exact (single s p fs).symm.trans (single t p (propagate h hq ft hp))
  apply (fin.biUnion (fun Z h => (unique Z h).finite)).subset
  intro t ht
  obtain ⟨p,hp,hf⟩ := hit t ht
  obtain ⟨Z,hz,m⟩ := mem_sUnion.mp (cover hp)
  exact mem_iUnion₂.mpr ⟨Z,hz,p,m,hf⟩

#print axioms labels
end Wedge.Tame
