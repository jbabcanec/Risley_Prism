import Mathlib.Analysis.Convex.Topology
import Mathlib.Analysis.Normed.Module.Ray
import Mathlib.Topology.MetricSpace.Closeds
import Mathlib.Topology.Instances.Real.Lemmas
import Mathlib.Tactic.Linarith

/-!
# Finite search for scan replication with a prescribed error budget

P contains only admissible settings. F maps a setting to the output in the
metric being certified. A rational score is an upper enclosure of the actual
distance to the observation. The list and these enclosures are inputs to the
executable search. Compactness and rational density give existence only.
For connected targets see fit_waypoints and fit_connected_replication.
For the finite-cloud feasibility criterion see fit_graph_iff.
No claim here validates a particular optical model, grid or numerical routine.

Replay from this directory with python -B verify_universal.py.
-/

namespace PhaseScan

open TopologicalSpace

variable {P Y : Type*} [PseudoMetricSpace Y]

/-- Every model output is close to some output realized by a listed setting. -/
def FitCover (F : P → Y) (G : List P) (ρ : ℝ) : Prop :=
  ∀ p, ∃ q ∈ G, dist (F q) (F p) ≤ ρ

/-- Upper scores must be sound and at most ε too high on the entire list. -/
def FitScores (F : P → Y) (y : Y) (G : List P) (score : P → ℚ) (ε : ℝ) : Prop :=
  ∀ q ∈ G, dist (F q) y ≤ (score q : ℝ) ∧ (score q : ℝ) ≤ dist (F q) y + ε

/-- The entire decision procedure uses rational comparisons. -/
def firstFit (score : P → ℚ) (b : ℚ) : List P → Option P
  | [] => none
  | p :: ps => if score p ≤ b then some p else firstFit score b ps

variable {F : P → Y} {G : List P} {score : P → ℚ} {b : ℚ} {p q : P}
  {x y : Y} {ρ ε δ η : ℝ}

theorem firstFit_some (h : firstFit score b G = some q) :
    q ∈ G ∧ score q ≤ b := by
  induction G with
  | nil => simp [firstFit] at h
  | cons a rest ih =>
    by_cases ha : score a ≤ b
    · simp [firstFit, ha] at h
      subst q
      exact ⟨List.mem_cons_self, ha⟩
    · simp [firstFit, ha] at h
      exact ⟨List.mem_cons_of_mem a (ih h).1, (ih h).2⟩

theorem firstFit_none (h : firstFit score b G = none) :
    ∀ a ∈ G, b < score a := by
  induction G with
  | nil => simp
  | cons a rest ih =>
    by_cases ha : score a ≤ b
    · simp [firstFit, ha] at h
    · simp [firstFit, ha] at h
      intro c hc
      rcases List.mem_cons.mp hc with rfl | hc
      · exact lt_of_not_ge ha
      · exact ih h c hc

/-- A hit is sound even on an incomplete list. Only the upper bound is used. -/
theorem fit_sound (upper : ∀ a ∈ G, dist (F a) y ≤ (score a : ℝ))
    (hit : firstFit score b G = some q) : q ∈ G ∧ dist (F q) y ≤ (b : ℝ) := by
  obtain ⟨hq, hb⟩ := firstFit_some hit
  exact ⟨hq, (upper q hq).trans (Rat.cast_le.mpr hb)⟩

/-- A miss excludes the tighter threshold b - ρ - ε over the entire family. -/
theorem fit_miss (cover : FitCover F G ρ) (scores : FitScores F y G score ε)
    (miss : firstFit score b G = none) (a : P) :
    (b : ℝ) < dist (F a) y + ρ + ε := by
  obtain ⟨c, hc, hca⟩ := cover a
  have hbc : (b : ℝ) < (score c : ℝ) := Rat.cast_lt.mpr (firstFit_none miss c hc)
  linarith only [hbc, (scores c hc).2, hca, dist_triangle (F c) (F a) y]

/-- Model discrepancy δ and observation noise η are separate inputs.
The returned setting matches the observation within b and reality within b + η. -/
theorem fit_replication (cover : FitCover F G ρ) (scores : FitScores F y G score ε)
    (model : dist (F p) x ≤ δ) (noise : dist x y ≤ η)
    (budget : δ + η + ρ + ε ≤ (b : ℝ)) :
    ∃ a ∈ G, firstFit score b G = some a ∧
      dist (F a) y ≤ (b : ℝ) ∧ dist (F a) x ≤ (b : ℝ) + η := by
  cases h : firstFit score b G with
  | none =>
    exfalso
    linarith only [fit_miss cover scores h p, model, noise, budget, dist_triangle (F p) x y]
  | some a =>
    obtain ⟨ha, hy⟩ := fit_sound (fun c hc => (scores c hc).1) h
    refine ⟨a, ha, rfl, hy, ?_⟩
    exact (dist_triangle (F a) y x).trans (add_le_add hy ((dist_comm y x).le.trans noise))

/-- Normalize by a positive reference radius before calling this specialization.
If the discrepancy and noise together cost at most 4% and the search costs
at most 1%, the observation is matched to 5%. The bound to reality adds noise. -/
theorem fit_five_percent (cover : FitCover F G ρ) (scores : FitScores F y G score ε)
    (model : dist (F p) x ≤ δ) (noise : dist x y ≤ η)
    (dataBudget : δ + η ≤ 4 / 100) (searchBudget : ρ + ε ≤ 1 / 100) :
    ∃ a ∈ G, firstFit score (5 / 100) G = some a ∧
      dist (F a) y ≤ 5 / 100 ∧ dist (F a) x ≤ 5 / 100 + η := by
  have h : δ + η + ρ + ε ≤ ((5 / 100 : ℚ) : ℝ) := by
    push_cast
    linarith
  simpa only [Rat.cast_div, Rat.cast_ofNat] using fit_replication cover scores model noise h

/-- A separated discrete label, such as a speed class, is recoverable. -/
theorem fit_label {L : Type*} (label : P → L)
    (upper : ∀ a ∈ G, dist (F a) y ≤ (score a : ℝ))
    (hit : firstFit score b G = some q) (trueFit : dist (F p) y ≤ η)
    (separated : ∀ a, label a ≠ label p → (b : ℝ) + η < dist (F a) (F p)) :
    label q = label p := by
  by_contra ne
  have h := (fit_sound upper hit).2
  have ht : dist y (F p) ≤ η := (dist_comm y (F p)).le.trans trueFit
  exact (not_lt_of_ge ((dist_triangle (F q) y (F p)).trans (add_le_add h ht))) (separated q ne)

/-- Two compatible settings with different labels defeat every single-valued
decoder required to be right for all settings at that observation. -/
theorem fit_label_collision {L : Type*} (label : P → L)
    (hp : dist (F p) y ≤ η) (hq : dist (F q) y ≤ η) (hne : label p ≠ label q) :
    ¬ ∃ decode : Y → L, ∀ a, dist (F a) y ≤ η → decode y = label a := by
  rintro ⟨decode, h⟩
  exact hne ((h p hp).symm.trans (h q hq))

/-- Total boundedness suffices for a finite list at every positive resolution.
The list contains actual settings. No continuity or compactness of P is needed. -/
theorem fit_cover_exists (hF : TotallyBounded (Set.range F)) (hρ : 0 < ρ) :
    ∃ G, FitCover F G ρ := by
  obtain ⟨t, ht, fin, hcov⟩ := Metric.finite_approx_of_totallyBounded hF ρ hρ
  have hs : t ⊆ F '' Set.univ := by simpa only [Set.image_univ] using ht
  obtain ⟨u, _, fu, hu⟩ := fin.exists_subset_finite_image_eq hs
  refine ⟨fu.toFinset.toList, fun a => ?_⟩
  obtain ⟨z, hz⟩ := Set.mem_iUnion.mp (hcov (Set.mem_range_self a))
  obtain ⟨hzt, hb⟩ := Set.mem_iUnion.mp hz
  rw [← hu] at hzt
  obtain ⟨c, hc, rfl⟩ := hzt
  exact ⟨c, Finset.mem_toList.mpr (fu.mem_toFinset.mpr hc),
    (dist_comm (F c) (F a)).le.trans (Metric.mem_ball.mp hb).le⟩

/-- For each positive error allowance rational upper scores exist.
This classical existence argument supplies no implementation of the score. -/
theorem fit_scores_exist (F : P → Y) (y : Y) (G : List P) (hε : 0 < ε) :
    ∃ score, FitScores F y G score ε := by
  have h : ∀ a, ∃ r : ℚ, dist (F a) y < (r : ℝ) ∧ (r : ℝ) < dist (F a) y + ε :=
    fun _ => exists_rat_btwn (lt_add_of_pos_right _ hε)
  choose score hs using h
  exact ⟨score, fun a _ => ⟨(hs a).1.le, (hs a).2.le⟩⟩

/-- Approximate model and observation by finite samples at respective
Hausdorff errors α and β, or use analogous bounds in any output metric.
Adding both radii to the upper enclosure at the sampled level gives sound
scores at the original level, with worst-case overestimate 2(α + β) + ε. -/
theorem fit_sampled_scores {F' : P → Y} {y' : Y} {α β : ℚ}
    (model : ∀ a ∈ G, dist (F a) (F' a) ≤ (α : ℝ))
    (data : dist y y' ≤ (β : ℝ)) (samples : FitScores F' y' G score ε) :
    FitScores F y G (fun a => score a + α + β) (2 * ((α : ℝ) + (β : ℝ)) + ε) := by
  intro a ha
  obtain ⟨low, high⟩ := samples a ha
  have hd := model a ha
  have hd' : dist (F' a) (F a) ≤ (α : ℝ) := (dist_comm _ _).le.trans hd
  have data' : dist y' y ≤ (β : ℝ) := (dist_comm _ _).le.trans data
  push_cast
  constructor
  · linarith only [low, hd, data', dist_triangle (F a) (F' a) y, dist_triangle (F' a) y' y]
  · linarith only [high, hd', data, dist_triangle (F' a) (F a) y', dist_triangle (F a) y y']

/-- For any desired positive error margin γ, one finite list suffices for every
observation and every rational threshold, with sound acceptance and guaranteed
acceptance of any instance with at least γ of slack. -/
theorem fit_uniform_search (hF : TotallyBounded (Set.range F)) {γ : ℝ} (hγ : 0 < γ) :
    ∃ G : List P, ∀ z : Y, ∃ s : P → ℚ, ∀ t : ℚ,
      (∀ a, firstFit s t G = some a → a ∈ G ∧ dist (F a) z ≤ (t : ℝ)) ∧
      (firstFit s t G = none → ∀ a, (t : ℝ) - γ < dist (F a) z) := by
  have half : 0 < γ / 2 := half_pos hγ
  obtain ⟨g, cov⟩ := fit_cover_exists hF half
  refine ⟨g, fun z => ?_⟩
  obtain ⟨s, hs⟩ := fit_scores_exist F z g half
  refine ⟨s, fun t => ⟨fun _ hit => fit_sound (fun a ha => (hs a ha).1) hit, ?_⟩⟩
  intro miss a
  linarith only [fit_miss cov hs miss a]

section Scans

variable {D : Type*} [MetricSpace D]

/-- Mutual pointwise coverage controls the output metric over entire shapes.
Both directions are needed. There is no assumption of matching timestamps. -/
theorem fit_scan_distance {A B : NonemptyCompacts D} (hr : 0 ≤ ρ)
    (forward : ∀ a ∈ (A : Set D), ∃ c ∈ (B : Set D), dist a c ≤ ρ)
    (reverse : ∀ c ∈ (B : Set D), ∃ a ∈ (A : Set D), dist c a ≤ ρ) :
    dist A B ≤ ρ := by
  rw [Metric.NonemptyCompacts.dist_eq]
  exact Metric.hausdorffDist_le_of_mem_dist hr forward reverse

variable [CompactSpace D]

/-- All nonempty compact scans in a compact detector form a compact metric
space for Hausdorff distance. This covers arbitrary families of such scans,
including discontinuous forward maps and unlimited parameter sets. -/
theorem fit_scan_bounded (A : P → NonemptyCompacts D) :
    TotallyBounded (Set.range A) :=
  TotallyBounded.subset (Set.subset_univ _) isCompact_univ.totallyBounded

/-- Uniform replication in a compact detector for any positive tolerance T.
An admissible model must match the true scan within δ. Noise η is counted
twice because it affects both candidate selection and the transfer back to
reality. The list is independent of the true scan and observation. The score
depends only on the observation. Existence supplies no feasible cost bound. -/
theorem fit_scan_uniform (A : P → NonemptyCompacts D) {T : ℝ}
    (margin : δ + 2 * η < T) :
    ∃ (G : List P) (t : ℚ), ∀ z : NonemptyCompacts D, ∃ s : P → ℚ,
      ∀ X : NonemptyCompacts D, (∃ a, dist (A a) X ≤ δ) → dist X z ≤ η →
      ∃ c ∈ G, firstFit s t G = some c ∧ dist (A c) z ≤ T ∧ dist (A c) X ≤ T := by
  have ht : δ + η < T - η := by linarith only [margin]
  obtain ⟨t, hlo, hhi⟩ := exists_rat_btwn ht
  have hγ : 0 < (t : ℝ) - (δ + η) := sub_pos.mpr hlo
  obtain ⟨g, hg⟩ := fit_uniform_search (fit_scan_bounded A) hγ
  refine ⟨g, t, fun z => ?_⟩
  obtain ⟨s, hs⟩ := hg z
  refine ⟨s, ?_⟩
  rintro X ⟨a, ha⟩ hn
  cases h : firstFit s t g with
  | none =>
    exfalso
    linarith only [(hs t).2 h a, ha, hn, dist_triangle (A a) X z]
  | some c =>
    obtain ⟨hc, hcz⟩ := (hs t).1 c h
    refine ⟨c, hc, rfl, ?_, ?_⟩
    · linarith only [hcz, hhi, hn, dist_nonneg (x := X) (y := z)]
    · have hzx := (dist_comm z X).le.trans hn
      linarith only [hcz, hhi, hzx, dist_triangle (A c) z X]

end Scans

/-- The noise coefficient in the uniform bound is sharp for arbitrary families.
Two settings produce points at ±(δ + η) on a compact line detector. One
observation at zero is consistent with either true point at ±η. Whichever
admissible setting is chosen, the opposite truth incurs δ + 2η error. -/
theorem fit_scan_sharp (hδ : 0 ≤ δ) (hη : 0 ≤ η) :
    ∃ (A : Bool → NonemptyCompacts (Set.Icc (-(δ + η)) (δ + η)))
      (z : NonemptyCompacts (Set.Icc (-(δ + η)) (δ + η))),
      ∀ c : Bool, ∃ X, (∃ a, dist (A a) X ≤ δ) ∧ dist X z ≤ η ∧
        dist (A c) X = δ + 2 * η := by
  let D := Set.Icc (-(δ + η)) (δ + η)
  let lo : D := ⟨-(δ + η), le_rfl, by linarith⟩
  let hi : D := ⟨δ + η, by linarith, le_rfl⟩
  let zero : D := ⟨0, by linarith, by linarith⟩
  let plus : D := ⟨η, by linarith, by linarith⟩
  let minus : D := ⟨-η, by linarith, by linarith⟩
  let A : Bool → NonemptyCompacts D := fun c => if c then {hi} else {lo}
  have pointDist (u v : D) : dist ({u} : NonemptyCompacts D) {v} = |u.val - v.val| := by
    rw [Metric.NonemptyCompacts.dist_eq, NonemptyCompacts.coe_singleton,
      NonemptyCompacts.coe_singleton, Metric.hausdorffDist_singleton, Subtype.dist_eq, Real.dist_eq]
  refine ⟨A, {zero}, ?_⟩
  rintro (_ | _)
  · refine ⟨{plus}, ⟨true, ?_⟩, ?_, ?_⟩
    all_goals simp only [A, Bool.false_eq_true, ↓reduceIte, pointDist, hi, lo, plus, zero]
    · rw [abs_of_nonneg (by linarith)]
      linarith
    · rw [abs_of_nonneg (by linarith)]
      linarith
    · rw [abs_of_nonpos (by linarith)]
      linarith
  · refine ⟨{minus}, ⟨false, ?_⟩, ?_, ?_⟩
    all_goals simp only [A, Bool.false_eq_true, ↓reduceIte, pointDist, hi, lo, minus, zero]
    · rw [abs_of_nonpos (by linarith)]
      linarith
    · rw [abs_of_nonpos (by linarith)]
      linarith
    · rw [abs_of_nonneg (by linarith)]
      linarith

section Waypoints

variable {D : Type*} [MetricSpace D]

/-- A path starts at a, visits the list in order and ends at c. Every jump
has length at most r. Repeated points and a stationary scan are permitted. -/
def fitWalk (r : ℝ) (a : D) : List D → D → Prop
  | [], c => a = c
  | b :: tail, c => dist a b ≤ r ∧ fitWalk r b tail c

private theorem fit_walk_append {a b c : D} {u v : List D}
    (hu : fitWalk ρ a u b) (hv : fitWalk ρ b v c) : fitWalk ρ a (u ++ v) c := by
  induction u generalizing a with
  | nil =>
    rw [fitWalk] at hu
    subst a
    exact hv
  | cons d tail ih =>
    rw [fitWalk] at hu
    rw [List.cons_append, fitWalk]
    exact ⟨hu.1, ih hu.2⟩

/-- A positive step size connects every two points of a connected space
by finitely many jumps, even without a continuous path in that space. -/
theorem fit_chain [PreconnectedSpace D] (hρ : 0 < ρ) (a b : D) :
    ∃ u, fitWalk ρ a u b := by
  let S : Set D := {c | ∃ u, fitWalk ρ a u c}
  have extend : ∀ x ∈ S, ∀ y, dist x y ≤ ρ → y ∈ S := by
    rintro x ⟨u, hu⟩ y h
    have step : fitWalk ρ x [y] y := by simp only [fitWalk, h, and_self]
    exact ⟨u ++ [y], fit_walk_append hu step⟩
  have ho : IsOpen S := by
    refine Metric.isOpen_iff.mpr (fun x hx => ⟨ρ, hρ, fun y hy => ?_⟩)
    exact extend x hx y ((dist_comm x y).le.trans (Metric.mem_ball.mp hy).le)
  have hc : IsClosed S := by
    refine isOpen_compl_iff.mp (Metric.isOpen_iff.mpr (fun x hx => ⟨ρ, hρ, fun y hy h => ?_⟩))
    exact hx (extend y h x (Metric.mem_ball.mp hy).le)
  have hcl : IsClopen S := ⟨by assumption, by assumption⟩
  have hne : S.Nonempty := ⟨a, [], by rw [fitWalk]⟩
  change b ∈ S
  rw [hcl.eq_univ hne]
  exact Set.mem_univ b

/-- Concatenate round trips in any connected threshold graph. -/
theorem fit_visit (hρ : 0 ≤ ρ) (chain : ∀ a b : D, ∃ u, fitWalk ρ a u b)
    (a : D) (L : List D) :
    ∃ u : List D, fitWalk ρ a u a ∧ ∀ c ∈ L, c ∈ u := by
  induction L with
  | nil => exact ⟨[], by rw [fitWalk], by simp⟩
  | cons b tail ih =>
    obtain ⟨u, hu, hv⟩ := ih
    obtain ⟨out, hout⟩ := chain a b
    obtain ⟨back, hback⟩ := chain b a
    have step : fitWalk ρ b (b :: back) a := by
      rw [fitWalk]
      exact ⟨(dist_self b).le.trans hρ, hback⟩
    refine ⟨(out ++ b :: back) ++ u, fit_walk_append (fit_walk_append hout step) hu, ?_⟩
    intro c hc
    rcases List.mem_cons.mp hc with rfl | hc
    · simp
    · exact List.mem_append.mpr (Or.inr (hv c hc))

/-- A finite closed tour with independently chosen step size and covering
radius. It visits every region of a compact connected target. -/
theorem fit_waypoints [PreconnectedSpace D] [CompactSpace D] (a : D)
    (hρ : 0 < ρ) (hε : 0 < ε) :
    ∃ u : List D, fitWalk ρ a u a ∧ ∀ x, ∃ c ∈ a :: u, dist x c ≤ ε := by
  have hb : TotallyBounded (Set.range (id : D → D)) :=
    TotallyBounded.subset (Set.subset_univ _) isCompact_univ.totallyBounded
  obtain ⟨g, hg⟩ := fit_cover_exists hb hε
  obtain ⟨u, hu, hit⟩ := fit_visit hρ.le (fit_chain hρ) a g
  refine ⟨u, hu, fun x => ?_⟩
  obtain ⟨c, hc, hxc⟩ := hg x
  exact ⟨c, List.mem_cons_of_mem a (hit c hc), (dist_comm x c).le.trans hxc⟩

/-- Union of successive physical arc images, including the final endpoint.
The list stores destinations. The starting point is supplied separately. -/
def fitTrace {K : Set D} (arc : K → K → Set D) (a : K) : List K → Set D
  | [] => {a.val}
  | b :: tail => arc a b ∪ fitTrace arc b tail

/-- A walk through valid local arcs visits all vertices and obeys the same
excursion bound on the complete trace. -/
theorem fit_walk_transfer {K : Set D} (a : K) (hδ : 0 ≤ δ) (arc : K → K → Set D)
    (start : ∀ a b, dist a b ≤ ρ → a.val ∈ arc a b)
    (drift : ∀ a b, dist a b ≤ ρ → ∀ z ∈ arc a b, dist z a.val ≤ δ ∨ dist z b.val ≤ δ) :
    ∀ (v : List K) (b : K), fitWalk ρ b v a →
      (∀ c ∈ b :: v, c.val ∈ fitTrace arc b v) ∧
      (∀ z ∈ fitTrace arc b v, ∃ w ∈ K, dist z w ≤ δ) := by
  intro v
  induction v with
  | nil =>
    intro b _
    constructor
    · simp [fitTrace]
    · intro z hz
      rw [fitTrace, Set.mem_singleton_iff] at hz
      exact ⟨b.val, b.property, by simpa only [hz, dist_self] using hδ⟩
  | cons c tail ih =>
    intro b hv
    rw [fitWalk] at hv
    obtain ⟨vertices, excursion⟩ := ih c hv.2
    rw [fitTrace]
    constructor
    · intro d hd
      rcases List.mem_cons.mp hd with rfl | hd
      · exact Or.inl (start d c hv.1)
      · exact Or.inr (vertices d hd)
    · intro z hz
      rcases hz with he | he
      · rcases drift b c hv.1 z he with h | h
        · exact ⟨b.val, b.property, h⟩
        · exact ⟨c.val, c.property, h⟩
      · exact excursion z he

/-- Transfer from controlled local arcs to a global scan. Each arc must
include its starting point and remain within δ of one of its endpoints.
No convexity, smoothness or path connectedness of K is assumed. -/
theorem fit_connected_replication {K : Set D} (compact : IsCompact K)
    (connected : IsConnected K) (hρ : 0 < ρ) (hε : 0 < ε) (hδ : 0 ≤ δ)
    (arc : K → K → Set D)
    (start : ∀ a b, dist a b ≤ ρ → a.val ∈ arc a b)
    (drift : ∀ a b, dist a b ≤ ρ → ∀ z ∈ arc a b, dist z a.val ≤ δ ∨ dist z b.val ≤ δ) :
    ∃ (a : K) (u : List K), fitWalk ρ a u a ∧
      (∀ x ∈ K, ∃ z ∈ fitTrace arc a u, dist x z ≤ ε) ∧
      (∀ z ∈ fitTrace arc a u, ∃ x ∈ K, dist z x ≤ δ) ∧
      Metric.hausdorffDist K (fitTrace arc a u) ≤ max ε δ := by
  let : CompactSpace K := isCompact_iff_compactSpace.mp compact
  let : ConnectedSpace K := isConnected_iff_connectedSpace.mp connected
  obtain ⟨x, hx⟩ := connected.nonempty
  let a : K := ⟨x, hx⟩
  obtain ⟨u, hu, cover⟩ := fit_waypoints a hρ hε
  obtain ⟨vertices, reverse⟩ := fit_walk_transfer a hδ arc start drift u a hu
  have forward : ∀ y ∈ K, ∃ z ∈ fitTrace arc a u, dist y z ≤ ε := by
    intro y hy
    obtain ⟨c, hc, hdist⟩ := cover ⟨y, hy⟩
    exact ⟨c.val, vertices c hc, hdist⟩
  refine ⟨a, u, hu, forward, reverse, ?_⟩
  apply Metric.hausdorffDist_le_of_mem_dist (hε.le.trans (le_max_left ε δ))
  · intro y hy
    obtain ⟨z, hz, hd⟩ := forward y hy
    exact ⟨z, hz, hd.trans (le_max_left _ _)⟩
  · intro z hz
    obtain ⟨y, hy, hd⟩ := reverse z hz
    exact ⟨y, hy, hd.trans (le_max_right _ _)⟩

/-- Necessity of the 2ε graph threshold for a finite cloud. A connected trace
within the two directed tolerances forces the graph to be connected, including
at equality. This implication uses no model of the hardware. -/
theorem fit_graph_necessary {K S : Set D} (fin : K.Finite) (cont : IsPreconnected S)
    (coverage : ∀ x ∈ K, ∃ z ∈ S, dist x z ≤ ε)
    (excursion : ∀ z ∈ S, ∃ x ∈ K, dist z x ≤ ε) (a b : K) :
    ∃ u, fitWalk (2 * ε) a u b := by
  let reach : Set K := {c | ∃ u, fitWalk (2 * ε) a u c}
  let tube := fun C : Set K => ⋃ c ∈ C, Metric.closedBall c.val ε
  let : Finite K := fin.to_subtype
  have closed (C : Set K) : IsClosed (tube C) :=
    (Set.toFinite C).isClosed_biUnion (fun _ _ => Metric.isClosed_closedBall)
  have cover : S ⊆ tube reach ∪ tube reachᶜ := by
    intro z hz
    obtain ⟨x, hx, hd⟩ := excursion z hz
    let c : K := ⟨x, hx⟩
    by_cases h : c ∈ reach
    · exact Or.inl (Set.mem_iUnion₂.mpr ⟨c, h, Metric.mem_closedBall.mpr hd⟩)
    · exact Or.inr (Set.mem_iUnion₂.mpr ⟨c, h, Metric.mem_closedBall.mpr hd⟩)
  have touch (C : Set K) (c : K) (hc : c ∈ C) : (S ∩ tube C).Nonempty := by
    obtain ⟨z, hz, hd⟩ := coverage c.val c.property
    exact ⟨z, hz, Set.mem_iUnion₂.mpr
      ⟨c, hc, Metric.mem_closedBall.mpr ((dist_comm _ _).le.trans hd)⟩⟩
  change b ∈ reach
  by_contra hb
  have ha : a ∈ reach := ⟨[], by rw [fitWalk]⟩
  obtain ⟨z, _, hl, hr⟩ := isPreconnected_closed_iff.mp cont _ _ (closed reach)
    (closed reachᶜ) cover (touch reach a ha) (touch reachᶜ b hb)
  obtain ⟨c, hc, hcz⟩ := Set.mem_iUnion₂.mp hl
  obtain ⟨d, hd, hdz⟩ := Set.mem_iUnion₂.mp hr
  have hcd : dist c d ≤ 2 * ε := by
    rw [Subtype.dist_eq]
    linarith only [Metric.mem_closedBall.mp hcz, Metric.mem_closedBall.mp hdz,
      dist_comm z c.val, dist_triangle c.val z d.val]
  obtain ⟨u, hu⟩ := hc
  have edge : fitWalk (2 * ε) c [d] d := by simp only [fitWalk, hcd, and_self]
  exact hd ⟨u ++ [d], fit_walk_append hu edge⟩

section Polygon

variable {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V] {K : Set V}

/-- Straight interpolation along the walk, with a point for a stationary scan. -/
def fitPolygon (a : K) (u : List K) : Set V :=
  fitTrace (fun b c => segment ℝ b.val c.val) a u

theorem fit_polygon_trace (a : K) (u : List K) :
    a.val ∈ fitPolygon a u ∧ IsCompact (fitPolygon a u) ∧ IsConnected (fitPolygon a u) := by
  unfold fitPolygon
  induction u generalizing a with
  | nil =>
    rw [fitTrace]
    exact ⟨Set.mem_singleton _, isCompact_singleton, isConnected_singleton⟩
  | cons b tail ih =>
    obtain ⟨hb, hk, hc⟩ := ih b
    have hs : IsCompact (segment ℝ a.val b.val) := by
      rw [segment_eq_image]
      exact isCompact_Icc.image (((continuous_const.sub continuous_id).smul continuous_const).add
        (continuous_id.smul continuous_const))
    have hseg := (convex_segment a.val b.val).isConnected ⟨a.val, left_mem_segment ℝ _ _⟩
    rw [fitTrace]
    exact ⟨Or.inl (left_mem_segment ℝ _ _), hs.union hk,
      hseg.union ⟨b.val, right_mem_segment ℝ _ _, hb⟩ hc⟩

/-- A straight segment of length at most 2ε stays in the two closed ε-balls. -/
theorem fit_segment {a b z : V} (h : dist a b ≤ 2 * ε) (hz : z ∈ segment ℝ a b) :
    dist z a ≤ ε ∨ dist z b ≤ ε := by
  have hr := (mem_segment_iff_sameRay.mp hz).norm_add
  rw [add_comm (z - a), sub_add_sub_cancel] at hr
  have sum : dist z a + dist z b = dist a b := by
    rw [dist_comm z b, dist_comm a b, dist_eq_norm, dist_eq_norm, dist_eq_norm]
    exact hr.symm
  by_cases ht : dist z a ≤ ε
  · exact Or.inl ht
  · right
    linarith only [sum, h, ht]

/-- A connected threshold graph gives a finite polygonal loop visiting all
points exactly. The whole loop remains within ε of the finite target. -/
theorem fit_graph_polygon (fin : K.Finite) (hne : K.Nonempty) (hε : 0 ≤ ε)
    (chain : ∀ a b : K, ∃ u, fitWalk (2 * ε) a u b) :
    ∃ (a : K) (u : List K), fitWalk (2 * ε) a u a ∧ K ⊆ fitPolygon a u ∧
      (∀ z ∈ fitPolygon a u, ∃ x ∈ K, dist z x ≤ ε) ∧
      Metric.hausdorffDist K (fitPolygon a u) ≤ ε := by
  let : Finite K := fin.to_subtype
  obtain ⟨x, hx⟩ := hne
  let a : K := ⟨x, hx⟩
  have allK : (Set.univ : Set K).Finite := Set.finite_univ
  obtain ⟨u, hu, visit⟩ := fit_visit (by linarith only [hε]) chain a allK.toFinset.toList
  obtain ⟨vertices, excursion⟩ := fit_walk_transfer a hε
    (fun b c => segment ℝ b.val c.val)
    (fun _ _ _ => left_mem_segment ℝ _ _) (ρ := 2 * ε)
    (fun _ _ edge _ hz => fit_segment edge hz) u a hu
  have sub : K ⊆ fitPolygon a u := by
    intro z hz
    let c : K := ⟨z, hz⟩
    have hv := visit c (Finset.mem_toList.mpr (allK.mem_toFinset.mpr (Set.mem_univ c)))
    exact vertices c (List.mem_cons_of_mem a hv)
  refine ⟨a, u, hu, sub, excursion, ?_⟩
  exact Metric.hausdorffDist_le_of_mem_dist hε
    (fun y hy => ⟨y, sub hy, (dist_self y).le.trans hε⟩) excursion

/-- Exact feasibility at tolerance ε for finite targets in real normed spaces.
The scan can be any nonempty compact connected set. A closed polygon suffices.
There are no speed, acceleration, aperture or optical constraints here. -/
theorem fit_graph_iff (fin : K.Finite) (hne : K.Nonempty) (hε : 0 ≤ ε) :
    (∃ S : Set V, IsCompact S ∧ IsConnected S ∧ Metric.hausdorffDist K S ≤ ε) ↔
      ∀ a b : K, ∃ u, fitWalk (2 * ε) a u b := by
  constructor
  · rintro ⟨S, hk, hc, hd⟩
    have bound := Metric.hausdorffEDist_ne_top_of_nonempty_of_bounded hne hc.nonempty
      fin.isCompact.isBounded hk.isBounded
    apply fit_graph_necessary fin hc.isPreconnected
    · intro x hx
      obtain ⟨z, hz, h⟩ := hk.exists_infDist_eq_dist hc.nonempty x
      exact ⟨z, hz, h.ge.trans ((Metric.infDist_le_hausdorffDist_of_mem hx bound).trans hd)⟩
    · intro z hz
      obtain ⟨x, hx, h⟩ := fin.isCompact.exists_infDist_eq_dist hne z
      rw [Metric.hausdorffEDist_comm] at bound
      rw [Metric.hausdorffDist_comm] at hd
      exact ⟨x, hx, h.ge.trans ((Metric.infDist_le_hausdorffDist_of_mem hz bound).trans hd)⟩
  · intro chain
    obtain ⟨a, u, _, _, _, hd⟩ := fit_graph_polygon fin hne hε chain
    obtain ⟨_, hk, hc⟩ := fit_polygon_trace a u
    exact ⟨fitPolygon a u, hk, hc, hd⟩

end Polygon

end Waypoints

end PhaseScan

#print axioms PhaseScan.firstFit_some
#print axioms PhaseScan.firstFit_none
#print axioms PhaseScan.fit_sound
#print axioms PhaseScan.fit_miss
#print axioms PhaseScan.fit_replication
#print axioms PhaseScan.fit_five_percent
#print axioms PhaseScan.fit_label
#print axioms PhaseScan.fit_label_collision
#print axioms PhaseScan.fit_cover_exists
#print axioms PhaseScan.fit_scores_exist
#print axioms PhaseScan.fit_sampled_scores
#print axioms PhaseScan.fit_uniform_search
#print axioms PhaseScan.fit_scan_distance
#print axioms PhaseScan.fit_scan_bounded
#print axioms PhaseScan.fit_scan_uniform
#print axioms PhaseScan.fit_scan_sharp
#print axioms PhaseScan.fit_chain
#print axioms PhaseScan.fit_visit
#print axioms PhaseScan.fit_waypoints
#print axioms PhaseScan.fit_walk_transfer
#print axioms PhaseScan.fit_connected_replication
#print axioms PhaseScan.fit_graph_necessary
#print axioms PhaseScan.fit_polygon_trace
#print axioms PhaseScan.fit_segment
#print axioms PhaseScan.fit_graph_polygon
#print axioms PhaseScan.fit_graph_iff
