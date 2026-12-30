import ActiveWedges
/-! A unit-index stage has no refractive effect on a strict ray. -/
noncomputable section
namespace Wedge.Candidates
open Wedge.AnalyticOptics Wedge.Witness Wedge.Sampling Wedge.Terminal
open Filter Topology
set_option maxHeartbeats 1200000

theorem transparent_stage (a : StageInput) (h : a.Strict) (n : a.n = 1) :
    a.out = (advance a.p (3+a.ell) a.r,a.q) := by
  have e : a.E = a.P := by
    simp only [StageInput.E,StageInput.discr,n,one_pow,sub_self,mul_zero,sub_zero,
      ← pow_two,Real.sqrt_sq h.entry.le]
  have z : a.Z = a.H := by simp [StageInput.Z,e]
  have q : a.Q = a.q := by simp [StageInput.Q,z,advance]
  unfold StageInput.out StageInput.y
  rw [z,q]
  simp only [StageInput.exitPoint,StageInput.innerLength,StageInput.outerLength,
    StageInput.r,advance]
  congr 2 <;> ring

private theorem compare_stage {a b : StageInput} (ha : a.Strict) (hb : b.Strict)
    (p : a.p = b.p) (q : a.q = b.q) (n : a.n = b.n) (d : a.ell = b.ell)
    (u : a.u = b.u ∨ b.n = 1) : a.out = b.out := by
  rcases u with eq | one
  · have : a = b := by cases a; cases b; simp_all
    exact congrArg StageInput.out this
  · rw [transparent_stage a ha (n.trans one),transparent_stage b hb one]
    simp only [StageInput.r,StageInput.H,StageInput.glass,p,q,n,d]

variable {y x : Record.Parameters} {s : ℝ} {m : ℕ} {i : Fin 3}

theorem transparent_snapshot (one : ((Record.unpack y).rotor i).glass = 1)
    (φ t : ℝ)
    (ha : (Record.snapshot (Record.unpack (setPhase y i φ)) t).Strict)
    (hb : (Record.snapshot (Record.unpack y) t).Strict) :
    (Record.snapshot (Record.unpack (setPhase y i φ)) t).screen =
      (Record.snapshot (Record.unpack y) t).screen := by
  have u (j : Fin 3) : Record.face ((Record.unpack (setPhase y i φ)).rotor j) t =
      Record.face ((Record.unpack y).rotor j) t ∨ ((Record.unpack y).rotor j).glass = 1 := by
    by_cases e : j = i
    · exact Or.inr (e.symm ▸ one)
    left
    have ne : phaseSlot j ≠ phaseSlot i :=
      (by decide : ∀ k l : Fin 3, k ≠ l → phaseSlot k ≠ phaseSlot l) j i e
    have h0 : Fin.castLE (by decide : 3 ≤ 18) j ≠ phaseSlot i := by
      clear e ne one ha
      revert i j
      decide
    have h3 : Fin.castLE (by decide : 3 ≤ 18) j + 3 ≠ phaseSlot i := by
      clear e ne one ha
      revert i j
      decide
    change Fin.castLE (by decide : 3 ≤ 18) j + 6 ≠ phaseSlot i at ne
    simp only [Record.face,Record.angle,Record.unpack,setPhase,Function.update_of_ne h0,
      Function.update_of_ne h3,Function.update_of_ne ne]
  have n (j : Fin 3) : ((Record.unpack (setPhase y i φ)).rotor j).glass =
      ((Record.unpack y).rotor j).glass := by
    have ne : Fin.castLE (by decide : 3 ≤ 18) j + 9 ≠ phaseSlot i := by
      clear one ha u
      revert i j
      decide
    exact Function.update_of_ne ne _ _
  have d : 12 ≠ phaseSlot i := (by decide : ∀ k, 12 ≠ phaseSlot k) i
  have g : 13 ≠ phaseSlot i := (by decide : ∀ k, 13 ≠ phaseSlot k) i
  have v : 14 ≠ phaseSlot i := (by decide : ∀ k, 14 ≠ phaseSlot k) i
  have w : 15 ≠ phaseSlot i := (by decide : ∀ k, 15 ≠ phaseSlot k) i
  have p : 16 ≠ phaseSlot i := (by decide : ∀ k, 16 ≠ phaseSlot k) i
  have q : 17 ≠ phaseSlot i := (by decide : ∀ k, 17 ≠ phaseSlot k) i
  have pos : Record.entry (Record.unpack (setPhase y i φ)) = Record.entry (Record.unpack y) := by
    simp only [Record.entry,Record.slope,Record.unpack,setPhase,Function.update_of_ne v,
      Function.update_of_ne w,Function.update_of_ne p,Function.update_of_ne q]
  have mom : Record.momentum (Record.unpack (setPhase y i φ)) = Record.momentum (Record.unpack y) := by
    simp only [Record.momentum,Record.lengthSq,Record.slope,Record.unpack,setPhase,
      Function.update_of_ne v,Function.update_of_ne w]
  have gap : (Record.unpack (setPhase y i φ)).gap = (Record.unpack y).gap :=
    Function.update_of_ne g _ _
  have dist : (Record.unpack (setPhase y i φ)).distance = (Record.unpack y).distance :=
    Function.update_of_ne d _ _
  have a := compare_stage ha.v₁ hb.v₁ pos mom (n 0) gap (u 0)
  have b := compare_stage ha.v₂ hb.v₂ (congrArg Prod.fst a) (congrArg Prod.snd a)
    (n 1) gap (u 1)
  exact congrArg Prod.fst (compare_stage ha.v₃ hb.v₃ (congrArg Prod.fst b)
    (congrArg Prod.snd b) (n 2) dist (u 2))

#print axioms transparent_stage
#print axioms transparent_snapshot

theorem transparent_infinite (h : y ∈ fiber s 9 x)
    (one : ((Record.unpack y).rotor i).glass = 1) :
    Set.Infinite (fiber s 9 x) := by
  intro fin
  obtain ⟨hy,idx,w,same⟩ := h
  let p := y (phaseSlot i)
  have hp : Wedge.Readout.RealClock.full p := by
    have h := w (⟨i.val+6,by omega⟩ : Fin 11)
    have e : turnIndex (⟨i.val+6,by omega⟩ : Fin 11) = phaseSlot i := by
      fin_cases i <;> rfl
    simp only [e,if_neg (by omega : ¬ i.val + 6 < 3),
      if_pos (by omega : 6 ≤ i.val+6 ∧ i.val+6 < 9)] at h
    exact h
  have ct : Continuous (setPhase y i) := by
    apply continuous_pi
    intro j
    by_cases e : j = phaseSlot i
    · subst j
      simp only [setPhase,Function.update_self]
      exact continuous_id
    · simp only [setPhase,Function.update_of_ne e]
      exact continuous_const
  have e : setPhase y i p = y := by simp [p,setPhase]
  have good : ∀ᶠ t in 𝓝 p, setPhase y i t ∈ Record.domain (Sampling.clock s 17) :=
    ct.continuousAt.eventually ((Record.finiteChart _).1.eventually_mem (by rwa [e]))
  obtain ⟨ε,pos,sub⟩ := Metric.mem_nhds_iff.mp good
  apply Set.Ioo_infinite (show p < min (p+ε) (2*Real.pi) from
    lt_min (lt_add_of_pos_right _ pos) hp.2)
  apply (fin.image (fun z => z (phaseSlot i))).subset
  intro φ ht
  have lt := lt_min_iff.mp ht.2
  have full : Wedge.Readout.RealClock.full φ := ⟨hp.1.trans ht.1.le,lt.2⟩
  have hy' : setPhase y i φ ∈ Record.domain (Sampling.clock s 17) := by
    apply sub
    rw [Metric.mem_ball,Real.dist_eq,abs_of_pos (sub_pos.mpr ht.1)]
    linarith only [lt.1]
  refine ⟨setPhase y i φ,⟨hy',?_,?_,?_⟩,Function.update_self _ _ _⟩
  · intro j
    have ne : Fin.castLE (by decide : 3 ≤ 18) j + 9 ≠ phaseSlot i := by
      fin_cases i <;> fin_cases j <;> decide
    simpa only [Record.unpack,setPhase,Function.update_of_ne ne] using idx j
  · intro j
    by_cases eq : turnIndex j = phaseSlot i
    · have a := (by decide : ∀ k : Fin 11, ∀ l : Fin 3, turnIndex k = phaseSlot l →
        ¬ k.val < 3 ∧ (6 ≤ k.val ∧ k.val < 9)) j i eq
      simpa only [if_neg a.1,if_pos a.2,setPhase,eq,Function.update_self] using full
    · simpa only [setPhase,Function.update_of_ne eq] using w j
  · rw [same]
    funext j
    exact (transparent_snapshot one φ _ (hy'.strict (Fin.castLE (by decide : 9 ≤ 17) j))
      (hy.strict (Fin.castLE (by decide : 9 ≤ 17) j))).symm

theorem generic_active_wedges (s : ℝ) (hs : 0 < s) :
    ∃ G : Set Record.Parameters, IsOpen G ∧ G ⊆ allowedAt s ∧
      allowedAt s ⊆ closure G ∧
        ∀ x ∈ G, ∀ m : ℕ, 9 ≤ m → Set.Finite (fiber s m x) ∧
          ∀ y ∈ fiber s m x, ∀ i : Fin 3,
            ((Record.unpack y).rotor i).wedge ≠ 0 ∧ 1 < ((Record.unpack y).rotor i).glass := by
  obtain ⟨G,op,sub,dense,active⟩ := generic_nonzero_wedges s hs
  refine ⟨G,op,sub,dense,?_⟩
  intro x hx m hm
  refine ⟨(active x hx m hm).1,?_⟩
  intro y h i
  refine ⟨(active x hx m hm).2 y h i,lt_of_le_of_ne (h.2.1 i) ?_⟩
  intro e
  exact transparent_infinite (fewer_candidates x hm h) e.symm (active x hx 9 le_rfl).1

#print axioms transparent_infinite
#print axioms generic_active_wedges

end Wedge.Candidates
end
