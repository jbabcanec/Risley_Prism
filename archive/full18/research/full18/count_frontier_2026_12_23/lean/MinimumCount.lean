import Mathlib.Topology.Instances.Real.Lemmas
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum

/-!
Minimum active count from sound gap decisions. A scanner family includes
all optical, registration, trajectory and visibility restrictions. Its
admissibility and error may be propositions over real numbers. The search
below only evaluates rational arithmetic, natural counts and oracle replies.
No implementation of optical ray tracing is assumed verified here.
-/
namespace PhaseScan

structure ScannerModel (P : Type*) where
  admissible : P → Prop
  count : P → ℕ
  error : P → ℝ
  nonneg : ∀ p, admissible p → 0 ≤ error p
  limits : ∀ p, admissible p → 1 ≤ count p ∧ count p ≤ 3

variable {P : Type*} (M : ScannerModel P)

abbrev CountQuery (P : Type*) := ℕ → ℚ → ℚ → Option P

def FitsAt (t : ℝ) (p : P) : Prop := M.admissible p ∧ M.error p ≤ t

def Achievable (k : ℕ) (t : ℝ) : Prop := ∃ p, FitsAt M t p ∧ M.count p ≤ k

def CountContract (oracle : CountQuery P) : Prop :=
  ∀ k : ℕ, 1 ≤ k → k ≤ 3 → ∀ t d : ℚ, 0 ≤ t → 0 < d →
    match oracle k t d with
    | none => ¬Achievable M k t
    | some p => FitsAt M ((t : ℝ) + d) p ∧ M.count p ≤ k

/-- Code 4 is the sentinel for no scanner through three. -/
def countCode (C : P → ℕ) : Option P → ℕ
  | none => 4
  | some p => C p

def CountUpper (t : ℝ) : Option P → Prop
  | none => True
  | some p => FitsAt M t p

def CountLower (t : ℝ) (k : ℕ) : Prop :=
  ∀ p, FitsAt M t p → k ≤ M.count p

/-- Every smaller count is excluded at t. A scanner, if returned, fits at u. -/
def CountResult (t u : ℝ) (q : Option P) : Prop :=
  CountLower M t (countCode M.count q) ∧ CountUpper M u q

/-- Three ascending cap tests. No hidden scan of the hardware space. -/
def countSweep (oracle : CountQuery P) (t d : ℚ) : Option P :=
  match oracle 1 t d with
  | some p => some p
  | none => match oracle 2 t d with
    | some p => some p
    | none => oracle 3 t d

variable {M} {oracle : CountQuery P} {t d : ℚ} {u v : ℝ} {k : ℕ} {p : P}

theorem lower_of_rejection (h : ¬Achievable M k u) : CountLower M u (k+1) := by
  intro x hx
  exact Nat.lt_of_not_ge (fun hle => h ⟨x,hx,hle⟩)

private theorem stage_success (h : CountLower M u k)
    (hx : FitsAt M v p ∧ M.count p ≤ k) : CountResult M u v (some p) := by
  exact ⟨fun x hm => hx.2.trans (h x hm),hx.1⟩

theorem countSweep_result (h : CountContract M oracle) (ht : 0 ≤ t) (hd : 0 < d) :
    CountResult M t ((t : ℝ) + d) (countSweep oracle t d) := by
  have h₁ := h 1 (by decide) (by decide) t d ht hd
  have h₂ := h 2 (by decide) (by decide) t d ht hd
  have h₃ := h 3 (by decide) (by decide) t d ht hd
  unfold countSweep
  cases e₁ : oracle 1 t d with
  | some p =>
    rw [e₁] at h₁
    exact stage_success (fun x hx => (M.limits x hx.1).1) h₁
  | none =>
    rw [e₁] at h₁
    cases e₂ : oracle 2 t d with
    | some p =>
      rw [e₂] at h₂
      exact stage_success (lower_of_rejection h₁) h₂
    | none =>
      rw [e₂] at h₂
      cases e₃ : oracle 3 t d with
      | some p =>
        rw [e₃] at h₃
        exact stage_success (lower_of_rejection h₂) h₃
      | none =>
        rw [e₃] at h₃
        exact ⟨lower_of_rejection h₃,True.intro⟩

variable {q a b : Option P}

theorem count_no_iff :
    CountResult M u u none ↔ ¬Achievable M 3 u := by
  constructor
  · rintro h ⟨x,hx,hc⟩
    have : 4 ≤ M.count x := h.1 x hx
    omega
  · exact fun h => ⟨lower_of_rejection h,True.intro⟩

theorem count_minimum_iff :
    CountResult M u u (some p) ↔
      FitsAt M u p ∧ ∀ x, FitsAt M u x → M.count p ≤ M.count x := by
  exact ⟨fun h => ⟨h.2,h.1⟩,fun h => ⟨h.2,h.1⟩⟩

theorem countResult_code_le (ha : CountResult M u v a) (hb : CountResult M v v b) :
    countCode M.count b ≤ countCode M.count a := by
  cases a with
  | some x => exact hb.1 x ha.2
  | none =>
    cases b with
    | none => exact le_rfl
    | some x => exact (M.limits x (show FitsAt M v x from hb.2).1).2.trans (by decide : 3 ≤ 4)

theorem countSweep_sandwich (h : CountContract M oracle) (ht : 0 ≤ t) (hd : 0 < d)
    (ha : CountResult M t t a) (hb : CountResult M ((t : ℝ)+d) ((t : ℝ)+d) b) :
    countCode M.count b ≤ countCode M.count (countSweep oracle t d) ∧
    countCode M.count (countSweep oracle t d) ≤ countCode M.count a := by
  have hs := countSweep_result h ht hd
  refine ⟨countResult_code_le hs hb,?_⟩
  cases a with
  | some x => exact hs.1 x ha.2
  | none =>
    cases e : countSweep oracle t d with
    | none => exact le_rfl
    | some x =>
      rw [e] at hs
      exact (M.limits x (show FitsAt M ((t : ℝ)+d) x from hs.2).1).2.trans (by decide : 3 ≤ 4)

/-- If the counts agree, the inside witness and outside exclusion apply at
exactly the same t. Outer none means unresolved. Some none is impossibility. -/
def countResolve (C : P → ℕ) (o : CountQuery P) (t d : ℚ) : Option (Option P) :=
  let outside := countSweep o t d
  let inside := countSweep o (t - d) d
  if countCode C outside = countCode C inside then some inside else none

private theorem inside_sweep (h : CountContract M oracle) (hd : 0 < d) (hs : d ≤ t) :
    CountResult M ((t : ℝ)-d) t (countSweep oracle (t - d) d) := by
  have hi := countSweep_result h (sub_nonneg.mpr hs) hd
  rw [Rat.cast_sub,sub_add_cancel] at hi
  exact hi

theorem countResolve_result (h : CountContract M oracle) (hd : 0 < d) (hs : d ≤ t)
    (hr : countResolve M.count oracle t d = some q) : CountResult M t t q := by
  have ho := countSweep_result h (hd.le.trans hs) hd
  have hi := inside_sweep h hd hs
  unfold countResolve at hr
  dsimp only at hr
  split at hr
  · rename_i he
    have hl := ho.1
    rw [he] at hl
    cases Option.some.inj hr
    exact ⟨hl,hi.2⟩
  · contradiction

def countErrors (A : ScannerModel P) (k : ℕ) : Set ℝ :=
  {r | ∃ x, A.admissible x ∧ A.count x ≤ k ∧ A.error x = r}

private theorem unresolved_cap {t d : ℝ}
    (ho : CountResult M t (t+d) a) (hi : CountResult M (t-d) t b)
    (hne : countCode M.count a ≠ countCode M.count b) :
    ∃ k : ℕ, 1 ≤ k ∧ k ≤ 3 ∧ (countErrors M k).Nonempty ∧
      |sInf (countErrors M k) - t| ≤ d := by
  have lt : countCode M.count a < countCode M.count b := by
    apply lt_of_le_of_ne _ hne
    cases b with
    | some y => exact ho.1 y hi.2
    | none =>
      cases a with
      | none => exact le_rfl
      | some x => exact (M.limits x (show FitsAt M (t+d) x from ho.2).1).2.trans (by decide : 3 ≤ 4)
  cases a with
  | none =>
    have hl : 4 < countCode M.count b := lt
    cases b with
    | none => exact (lt_irrefl 4 hl).elim
    | some x =>
      have he := (M.limits x (show FitsAt M t x from hi.2).1).2
      change 4 < M.count x at hl
      omega
  | some x =>
    have hx : FitsAt M (t+d) x := ho.2
    have lim := M.limits x hx.1
    have mem : M.error x ∈ countErrors M (M.count x) := ⟨x,hx.1,le_rfl,rfl⟩
    have hn : (countErrors M (M.count x)).Nonempty := ⟨_,mem⟩
    have lower : t - d ≤ sInf (countErrors M (M.count x)) := by
      apply le_csInf hn
      rintro _ ⟨y,ay,cy,rfl⟩
      by_contra! hy
      have hb := hi.1 y ⟨ay,hy.le⟩
      exact (not_le_of_gt lt) (hb.trans cy)
    have bounded : BddBelow (countErrors M (M.count x)) := by
      refine ⟨0,?_⟩
      rintro _ ⟨y,ay,_,rfl⟩
      exact M.nonneg y ay
    have upper := (csInf_le bounded mem).trans hx.2
    refine ⟨_,lim.1,lim.2,hn,abs_le.mpr ⟨?_,?_⟩⟩ <;> linarith

/-- Every unresolved bracket localizes some nonempty cap's infimum.
No attainment or compactness hypothesis is used. -/
theorem countResolve_uncertainty (h : CountContract M oracle) (hd : 0 < d) (hs : d ≤ t)
    (hr : countResolve M.count oracle t d = none) :
    ∃ k : ℕ, 1 ≤ k ∧ k ≤ 3 ∧ (countErrors M k).Nonempty ∧
      |sInf (countErrors M k) - (t : ℝ)| ≤ (d : ℝ) := by
  have ho := countSweep_result h (hd.le.trans hs) hd
  have hi := inside_sweep h hd hs
  unfold countResolve at hr
  dsimp only at hr
  split at hr
  · contradiction
  · rename_i he
    exact unresolved_cap ho hi he

/-- Each dyadic round consists of at most two sweeps of three caps. -/
def countStep (t : ℚ) (n : ℕ) : ℚ := t / 2 ^ n

def countSearch (C : P → ℕ) (o : CountQuery P) (t : ℚ) : ℕ → Option (Option P)
  | 0 => countResolve C o t (countStep t 0)
  | n+1 =>
    match countSearch C o t n with
    | none => countResolve C o t (countStep t (n+1))
    | some q => some q

private theorem countStep_bounds (ht : 0 < t) (n : ℕ) :
    0 < countStep t n ∧ countStep t n ≤ t := by
  exact ⟨div_pos ht (pow_pos (by norm_num) n),
    div_le_self ht.le (one_le_pow₀ (by norm_num))⟩

theorem countSearch_result (h : CountContract M oracle) (ht : 0 < t) {n : ℕ}
    (hr : countSearch M.count oracle t n = some q) : CountResult M t t q := by
  induction n with
  | zero =>
    exact countResolve_result h (countStep_bounds ht 0).1 (countStep_bounds ht 0).2 hr
  | succ n ih =>
    rw [countSearch] at hr
    cases e : countSearch M.count oracle t n with
    | none =>
      rw [e] at hr
      exact countResolve_result h (countStep_bounds ht (n+1)).1 (countStep_bounds ht (n+1)).2 hr
    | some x =>
      rw [e] at hr
      cases Option.some.inj hr
      exact ih e

theorem countSearch_uncertainty (h : CountContract M oracle) (ht : 0 < t) {n : ℕ}
    (hr : countSearch M.count oracle t n = none) :
    ∃ k : ℕ, 1 ≤ k ∧ k ≤ 3 ∧ (countErrors M k).Nonempty ∧
      |sInf (countErrors M k) - (t : ℝ)| ≤ (t : ℝ) / 2^n := by
  have hn : countResolve M.count oracle t (countStep t n) = none := by
    cases n with
    | zero => exact hr
    | succ n =>
      rw [countSearch] at hr
      split at hr
      · exact hr
      · contradiction
  have hz := countResolve_uncertainty h (countStep_bounds ht n).1 (countStep_bounds ht n).2 hn
  simpa only [countStep,Rat.cast_div,Rat.cast_pow,Rat.cast_ofNat] using hz

/-- For any positive separation δ, at most 6(n+1) oracle calls suffice if
t < δ·2^n. A call may cost arbitrarily much. The code does not need δ. -/
theorem countSearch_bound (h : CountContract M oracle) (ht : 0 < t)
    {δ : ℝ} {n : ℕ}
    (sep : ∀ k : ℕ, 1 ≤ k → k ≤ 3 → (countErrors M k).Nonempty →
      δ ≤ |sInf (countErrors M k) - (t : ℝ)|)
    (steps : (t : ℝ) < δ * 2^n) :
    ∃ q, countSearch M.count oracle t n = some q ∧ CountResult M t t q := by
  cases hr : countSearch M.count oracle t n with
  | none =>
    obtain ⟨k,lo,hi,ne,dist⟩ := countSearch_uncertainty h ht hr
    have bad := (sep k lo hi ne).trans dist
    exact (not_le_of_gt ((div_lt_iff₀ (pow_pos (by norm_num) n)).mpr steps) bad).elim
  | some q => exact ⟨q,rfl,countSearch_result h ht hr⟩

/-- This works even for empty caps and for scanner classes where some
infima are only limits of strictly physical scans. -/
theorem countSearch_terminates (h : CountContract M oracle) (ht : 0 < t)
    (away : ∀ k : ℕ, 1 ≤ k → k ≤ 3 → (countErrors M k).Nonempty →
      sInf (countErrors M k) ≠ (t : ℝ)) :
    ∃ n q, countSearch M.count oracle t n = some q ∧ CountResult M t t q := by
  classical
  let r : ℕ → ℝ := fun k =>
    if (countErrors M k).Nonempty then |sInf (countErrors M k) - (t : ℝ)| else 1
  have pos : ∀ k, 1 ≤ k → k ≤ 3 → 0 < r k := by
    intro k lo hi
    unfold r
    split
    · rename_i hn
      exact abs_pos.mpr (sub_ne_zero.mpr (away k lo hi hn))
    · norm_num
  let δ := min (r 1) (min (r 2) (r 3))
  have hδ : 0 < δ :=
    lt_min (pos 1 (by decide) (by decide))
      (lt_min (pos 2 (by decide) (by decide)) (pos 3 (by decide) (by decide)))
  have sep : ∀ k : ℕ, 1 ≤ k → k ≤ 3 → (countErrors M k).Nonempty →
      δ ≤ |sInf (countErrors M k) - (t : ℝ)| := by
    intro k lo hi hn
    have hh : δ ≤ r k := by
      have cases3 : k = 1 ∨ k = 2 ∨ k = 3 := by omega
      rcases cases3 with rfl | rfl | rfl
      · exact min_le_left _ _
      · exact (min_le_right _ _).trans (min_le_left _ _)
      · exact (min_le_right _ _).trans (min_le_right _ _)
    simpa only [r,if_pos hn] using hh
  obtain ⟨n,hn⟩ := pow_unbounded_of_one_lt ((t : ℝ)/δ) (by norm_num : (1 : ℝ) < 2)
  refine ⟨n,countSearch_bound h ht sep ?_⟩
  rw [mul_comm]
  exact (div_lt_iff₀ hδ).mp hn

private theorem error_bounded (A : ScannerModel P) (j : ℕ) : BddBelow (countErrors A j) := by
  refine ⟨0,?_⟩
  rintro _ ⟨y,ay,_,rfl⟩
  exact A.nonneg y ay

/-- Exact feasibility depends on attainment only when the infimum equals
the tolerance. The empty-set case is kept explicit. -/
theorem count_threshold_iff :
    Achievable M k u ↔ (countErrors M k).Nonempty ∧
      (sInf (countErrors M k) < u ∨
        (sInf (countErrors M k) = u ∧ u ∈ countErrors M k)) := by
  constructor
  · rintro ⟨x,⟨hx,hxu⟩,hc⟩
    have mem : M.error x ∈ countErrors M k := ⟨x,hx,hc,rfl⟩
    have low := csInf_le (error_bounded M k) mem
    refine ⟨⟨_,mem⟩,?_⟩
    rcases (low.trans hxu).lt_or_eq with hl|he
    · exact Or.inl hl
    · exact Or.inr ⟨he,⟨x,hx,hc,hxu.antisymm (he ▸ low)⟩⟩
  · rintro ⟨ne,lt|⟨_,x,hx,hc,he⟩⟩
    · by_contra h
      apply (not_le_of_gt lt)
      apply le_csInf ne
      rintro _ ⟨x,hx,hc,rfl⟩
      exact le_of_not_gt (fun hs => h ⟨x,⟨hx,hs.le⟩,hc⟩)
    · exact ⟨x,⟨hx,he.le⟩,hc⟩

/-- A witness at the target plus an exclusion through the predecessor is
a complete minimum certificate, including threshold contact. -/
theorem count_certificate_iff :
    CountResult M u u (some p) ↔
      FitsAt M u p ∧ ¬Achievable M (M.count p - 1) u := by
  rw [count_minimum_iff]
  constructor
  · rintro ⟨hp,h⟩
    refine ⟨hp,?_⟩
    rintro ⟨x,hx,hc⟩
    have lo := (M.limits p hp.1).1
    have hl := h x hx
    omega
  · rintro ⟨hp,h⟩
    refine ⟨hp,?_⟩
    intro x hx
    by_contra! hc
    exact h ⟨x,hx,by omega⟩

/-!
A pair of gap-oracle models. The abstract count function and errors are
identical. One model includes the endpoint of a family of settings. The
other omits it. A fallback setting of count two is always feasible.
These examples test the *information in the gap contract*. They do not
assert that two specific Snell instruments are indistinguishable.
-/
def contactModel (closed : Bool) : ScannerModel ℚ where
  admissible x := 0 < x ∨ (x = 0 ∧ closed = true)
  count x := if x < 1 then 1 else 2
  error x := if x < 1 then 1 + (x : ℝ) else 0
  nonneg := by
    intro x hx
    have hq : 0 ≤ x := by
      rcases hx with h|⟨h,_⟩
      · exact h.le
      · exact h.ge
    split
    · exact add_nonneg zero_le_one (Rat.cast_nonneg.mpr hq)
    · exact le_rfl
  limits := by
    intro x _
    split <;> decide

def contactReply (k : ℕ) (t d : ℚ) : Option ℚ :=
  if 1 ≤ t then some (min d 1 / 2) else if k = 1 then none else some 1

private theorem contact_offset {x : ℚ} (hx : 0 < x) :
    0 < min x 1 / 2 ∧ min x 1 / 2 < 1 ∧ min x 1 / 2 ≤ x := by
  have h₁ := min_le_left x 1
  have h₂ := min_le_right x 1
  have h₃ := lt_min hx (by norm_num : (0 : ℚ) < 1)
  exact ⟨by linarith,by linarith,by linarith⟩

theorem contactReply_valid (closed : Bool) :
    CountContract (contactModel closed) contactReply := by
  intro j hj _ a r ha hr
  unfold contactReply
  by_cases ht : 1 ≤ a
  · rw [if_pos ht]
    obtain ⟨p,q,s⟩ := contact_offset hr
    refine ⟨⟨Or.inl p,?_⟩,?_⟩
    · change (if min r 1 / 2 < 1 then (1 : ℝ) + ↑(min r 1 / 2) else 0) ≤ _
      rw [if_pos q]
      exact add_le_add (by exact_mod_cast ht) (by exact_mod_cast s)
    · change (if min r 1 / 2 < 1 then 1 else 2) ≤ j
      rwa [if_pos q]
  · rw [if_neg ht]
    by_cases he : j = 1
    · rw [if_pos he]
      rintro ⟨x,⟨hx,hxe⟩,hc⟩
      have hq : 0 ≤ x := by
        rcases hx with h|⟨h,_⟩
        · exact h.le
        · exact h.ge
      change (if x < 1 then (1 : ℕ) else 2) ≤ j at hc
      have hlt : x < 1 := by
        by_contra bad
        rw [if_neg bad] at hc
        omega
      change (if x < 1 then (1 : ℝ) + ↑x else 0) ≤ _ at hxe
      rw [if_pos hlt] at hxe
      have : (1 : ℝ) ≤ ↑a := le_trans (le_add_of_nonneg_right (Rat.cast_nonneg.mpr hq)) hxe
      exact ht (by exact_mod_cast this)
    · rw [if_neg he]
      have a0 : (0 : ℝ) ≤ a := Rat.cast_nonneg.mpr ha
      have r0 : (0 : ℝ) ≤ r := Rat.cast_nonneg.mpr hr.le
      refine ⟨⟨Or.inl (by norm_num),?_⟩,?_⟩
      · simpa [contactModel] using add_nonneg a0 r0
      · have h2 : 2 ≤ j := by omega
        simpa [contactModel] using h2

theorem contact_closed : CountResult (contactModel true) 1 1 (some 0) := by
  rw [count_minimum_iff]
  constructor
  · norm_num [FitsAt,contactModel]
  · intro x hx
    have h1 := ((contactModel true).limits x hx.1).1
    simpa [contactModel] using h1

theorem contact_open : CountResult (contactModel false) 1 1 (some 1) := by
  rw [count_minimum_iff]
  constructor
  · norm_num [FitsAt,contactModel]
  · intro x hx
    have hq : 0 < x := by
      simpa [contactModel] using hx.1
    have hxt : ¬x < 1 := by
      intro bad
      have h := hx.2
      change (if x < 1 then (1 : ℝ) + ↑x else 0) ≤ 1 at h
      rw [if_pos bad] at h
      have hx0 : (0 : ℝ) < ↑x := by exact_mod_cast hq
      linarith
    simp [contactModel,hxt]

/-- Even unlimited access to one valid total gap oracle plus all hardware
counts does not determine the exact answer at tolerance 1 in general. -/
theorem count_no_oracle_only_algorithm :
    ¬∃ F : (ℚ → ℕ) → CountQuery ℚ → ℕ,
      ∀ (A : ScannerModel ℚ) (o : CountQuery ℚ), CountContract A o →
        ∀ z, CountResult A 1 1 z → F A.count o = countCode A.count z := by
  rintro ⟨F,h⟩
  have h1 := h _ _ (contactReply_valid true) _ contact_closed
  have h2 := h _ _ (contactReply_valid false) _ contact_open
  have eq : countCode (contactModel true).count (some 0) =
      countCode (contactModel false).count (some 1) := h1.symm.trans h2
  norm_num [countCode,contactModel] at eq

private theorem countResolve_contact (b : Bool) (hd : 0 < d) :
    countResolve (contactModel b).count contactReply 1 d = none := by
  have h : ¬(1 : ℚ) ≤ 1 - d := by linarith
  have off := (contact_offset hd).2.1
  simp [countResolve,countSweep,contactReply,contactModel,countCode,h,off]

theorem countSearch_contact (b : Bool) (n : ℕ) :
    countSearch (contactModel b).count contactReply 1 n = none := by
  induction n with
  | zero => exact countResolve_contact b (countStep_bounds zero_lt_one 0).1
  | succ n ih =>
    rw [countSearch,ih]
    exact countResolve_contact b (countStep_bounds zero_lt_one (n+1)).1

end PhaseScan

#print axioms PhaseScan.lower_of_rejection
#print axioms PhaseScan.countSweep_result
#print axioms PhaseScan.count_no_iff
#print axioms PhaseScan.count_minimum_iff
#print axioms PhaseScan.countResult_code_le
#print axioms PhaseScan.countSweep_sandwich
#print axioms PhaseScan.countResolve_result
#print axioms PhaseScan.countResolve_uncertainty
#print axioms PhaseScan.countSearch_result
#print axioms PhaseScan.countSearch_uncertainty
#print axioms PhaseScan.countSearch_bound
#print axioms PhaseScan.countSearch_terminates
#print axioms PhaseScan.count_threshold_iff
#print axioms PhaseScan.count_certificate_iff
#print axioms PhaseScan.contactReply_valid
#print axioms PhaseScan.contact_closed
#print axioms PhaseScan.contact_open
#print axioms PhaseScan.count_no_oracle_only_algorithm
#print axioms PhaseScan.countSearch_contact
