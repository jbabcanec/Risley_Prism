import Mathlib.Data.Finset.Max
import Mathlib.Data.Fintype.Card
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

namespace PhaseScan
open Finset
variable {ι T : Type*} [Fintype ι]

private noncomputable def sublevel (f : ι → ℝ) (x : ℝ) : Finset ι :=
  univ.filter fun i => f i ≤ x

private theorem level_mem (f : ι → ℝ) (x : ℝ) (i : ι) :
    i ∈ sublevel f x ↔ f i ≤ x := by simp [sublevel]

private theorem level_mono (f : ι → ℝ) {x y : ℝ} (h : x ≤ y) :
    sublevel f x ⊆ sublevel f y := by
  intro i hi
  exact (level_mem f y i).mpr (((level_mem f x i).mp hi).trans h)

private theorem level_perm (f g : ι → ℝ) (σ : Equiv.Perm ι)
    (h : ∀ i, f i = g (σ i)) (x : ℝ) :
    (sublevel f x).card = (sublevel g x).card := by
  apply card_bij (fun i _ => σ i)
  · intro i hi
    rw [level_mem, ← h]
    exact (level_mem _ _ _).mp hi
  · intro i _ j _ eq
    exact σ.injective eq
  · intro j hj
    obtain ⟨i,rfl⟩ := σ.surjective j
    exact ⟨i, (level_mem _ _ _).mpr ((h i).le.trans ((level_mem _ _ _).mp hj)), rfl⟩

private theorem level_pick (f : ι → ℝ) {k : ℕ}
    (lo : 0 < k) (hi : k ≤ (univ : Finset ι).card) :
    ∃ x, (∃ i, f i = x) ∧ k ≤ (sublevel f x).card ∧
      ∀ y, k ≤ (sublevel f y).card → x ≤ y := by
  obtain ⟨a,_,ha⟩ := exists_max_image (univ : Finset ι) f (card_pos.mp (lo.trans_le hi))
  let s := univ.filter (fun i => k ≤ (sublevel f (f i)).card)
  have good : a ∈ s := by
    refine mem_filter.mpr ⟨mem_univ _, hi.trans (card_le_card ?_)⟩
    intro i h
    exact (level_mem _ _ _).mpr (ha i h)
  obtain ⟨i,hi',best⟩ := exists_min_image s f ⟨a,good⟩
  refine ⟨f i,⟨i,rfl⟩,(mem_filter.mp hi').2, ?_⟩
  intro y hy
  obtain ⟨b,hb,big⟩ := exists_max_image (sublevel f y) f (card_pos.mp (lo.trans_le hy))
  have hb' : b ∈ s := by
    refine mem_filter.mpr ⟨mem_univ _,hy.trans (card_le_card ?_)⟩
    intro j hj
    exact (level_mem _ _ _).mpr (big j hj)
  exact (best b hb').trans ((level_mem _ _ _).mp hb)

/-- Sorting the lifted turns preserves each specified hit on a closed
single turn. The time type can be the whole real unit interval. -/
theorem hit_on_one_turn (f : T → ι → ℝ) (time : T → ℝ) (p : ℝ)
    (rate : ∀ s t i, |f s i - f t i| ≤ p * |time s - time t|)
    (a b : T) (σ : Equiv.Perm ι) (seam : ∀ i, f b i = f a (σ i))
    (t : T) (i : ι) :
    ∃ g : T → ℝ, (∀ s, ∃ j, f s j = g s) ∧ g a = g b ∧ g t = f t i ∧
      ∀ r s, |g r - g s| ≤ p * |time r - time s| := by
  let k := (sublevel (f t) (f t i)).card
  have lo : 0 < k := card_pos.mpr ⟨i,(level_mem _ _ _).mpr le_rfl⟩
  have hi : k ≤ (univ : Finset ι).card := card_le_card (subset_univ _)
  choose g sel rank least using fun s => level_pick (f s) lo hi
  refine ⟨g,sel,?_,?_,?_⟩
  · exact le_antisymm
      (least a _ ((rank b).trans_eq (level_perm _ _ σ seam _)))
      (least b _ ((rank a).trans_eq (level_perm _ _ σ seam _).symm))
  · refine le_antisymm (least t _ le_rfl) (le_of_not_gt ?_)
    intro less
    have sub := level_mono (f t) less.le
    have strict := (ssubset_iff_of_subset sub).mpr
      ⟨i,(level_mem _ _ _).mpr le_rfl,fun h => less.not_ge ((level_mem _ _ _).mp h)⟩
    exact (card_lt_card strict).not_ge (rank t)
  · have step (r s : T) : g r ≤ g s + p * |time r - time s| := by
      apply least
      refine (rank s).trans (card_le_card ?_)
      intro j hj
      have hj' := (level_mem _ _ _).mp hj
      apply (level_mem _ _ _).mpr
      linarith only [hj',(abs_le.mp (rate r s j)).2]
    intro r s
    have h := step s r
    rw [abs_sub_comm (time s)] at h
    exact abs_le.mpr ⟨by linarith, by linarith [step r s]⟩

end PhaseScan

#print axioms PhaseScan.hit_on_one_turn
