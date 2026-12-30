import SpatialRecovery

/-! Recovering the first two angular stages over a common field of
germs. The maps defining phase slices and the existence of their simple places
remain external hypotheses. -/
namespace Wedge.Angular
open Lean.Grind Wedge.Terminal Wedge.LastAxis Wedge.Radicals Wedge.Spatial

variable {K : Type} [Field K]

def out (a : Stage K) := advance a.q (a.H-a.Z) a.u
def indexSq (a : Stage K) := a.H*a.H + dot a.q a.q
def unitOut (a : Stage K) : Prop := dot (out a) (out a) + a.Z*a.Z = 1

private theorem cancel0 {x y : K} (h : x ≠ 0) (e : x*y = 0) : y = 0 :=
  (Field.of_mul_eq_zero e).resolve_left h

private theorem sign_ne {s : K} (hs : s*s = 1) : s ≠ 0 := by
  intro h
  exact Field.zero_ne_one (α := K) (by grind only)

theorem sign_mem (F : Base K) {s : K} (hs : s*s = 1) : F.mem s := by
  have h : (s-1)*(s+1) = 0 := by grind only
  cases Field.of_mul_eq_zero h with
  | inl h₁ => rw [show s = 1 by grind only]; exact F.one
  | inr h₂ => rw [show s = 0-1 by grind only]; exact F.sub F.zero F.one

/-- On a slice rational in F, the true exit radical E = P-D(H-Z)
is outside F. These conditions do not involve the alternate stage. -/
structure ExitSlice (a : Stage K) (F : Base K) : Prop where
  q : F.vec a.q
  u : F.vec a.u
  H : F.mem a.H
  irrational : ¬ F.mem (a.P - a.D*(a.H-a.Z))

theorem ExitSlice.ofOdd {a : Stage K} {F : Base K}
    (hq : F.vec a.q) (hu : F.vec a.u) (hh : F.mem a.H)
    {N E : K} (roots : SnellRoots a N E) (dn : a.D ≠ 0) (en : E ≠ 0)
    (v : OrderAt F) (odd : ∃ k : Int, v.ord (a.P*a.P-a.D*(N-1)) = 2*k+1) :
    ExitSlice a F := by
  have h : a.P - a.D*(a.H-a.Z) = E := by
    rw [roots.axial, Field.div_eq_mul_inv]
    have h := Field.mul_inv_cancel dn
    grind only
  refine ⟨hq,hu,hh,?_⟩
  rw [h]
  exact v.excludes roots.exitRoot (by
    rw [← roots.exitRoot]; exact fun eq => en (cancel0 en eq)) odd

theorem ExitSlice.axial {a : Stage K} {F : Base K} (s : ExitSlice a F) :
    ¬ F.mem a.Z := by
  intro z
  exact s.irrational (F.sub (F.sub s.H (F.dot_mem s.u s.q))
    (F.mul (F.add F.one (F.dot_mem s.u s.u)) (F.sub s.H z)))

private theorem extract {a : Stage K} {F : Base K} {v k : K × K} {τ : K}
    (s : ExitSlice a F) (hv : F.vec v) (hk : F.vec k) (ht : τ*τ = 1)
    (eq : τ*det (out a) v = det k v) : det a.u v = 0 := by
  have tm := sign_mem F ht
  have uv := F.det_mem s.u hv
  have h := F.separate s.axial
    (F.sub (F.det_mem hk hv) (F.mul tm (F.add (F.det_mem s.q hv) (F.mul s.H uv))))
    (F.mul tm uv) (by
      simp only [det, out, advance] at eq ⊢
      grind only)
  exact cancel0 (sign_ne ht) h.2

/-- Move the second alternate rotor only. If the first true rotor
also moves with the two genuine exit radicals, its face must be
parallel to the second true face. -/
theorem secondAxis {a₁ a₂ b₂ : Stage K} {F L : Base K} {τ : K}
    (s₁ : ExitSlice a₁ F) (s₂ : ExitSlice a₂ L)
    (frozen₁ : F.vec b₂.q) (u₂ : F.vec a₂.u)
    (frozen₂ : L.vec b₂.q) (v₂ : L.vec b₂.u)
    (nw : b₂.u.1 ≠ 0 ∨ b₂.u.2 ≠ 0) (ht : τ*τ = 1)
    (chain : a₂.q = out a₁) (same : out b₂ = scale τ (out a₂)) :
    det a₁.u a₂.u = 0 := by
  have h : τ * det (out a₂) b₂.u = det b₂.q b₂.u := by
    have d := congrArg (fun x => det x b₂.u) same
    simp only [out, det, scale, advance] at d ⊢
    grind only
  have par := extract s₂ v₂ frozen₂ ht h
  let diff := (τ*a₂.q.1 - b₂.q.1, τ*a₂.q.2 - b₂.q.2)
  have hdiff : det diff b₂.u = 0 := by
    simp only [out, det, advance, diff] at par h ⊢
    grind only
  have col := sharedDirection diff a₂.u b₂.u nw hdiff par
  apply extract s₁ u₂ frozen₁ ht
  simp only [det, diff, chain] at col ⊢
  grind only

#print axioms ExitSlice.ofOdd
#print axioms secondAxis

/-- C is the constant field on this one-rotor slice. The rational phase
field F contains C and both face slopes; one true coordinate varies. -/
structure RotorSlice (a b : Stage K) (C F : Base K) : Prop where
  up : ∀ {x}, C.mem x → F.mem x
  va : a.Valid
  vb : b.Valid
  ua : unitOut a
  ub : unitOut b
  exitA : ExitSlice a F
  frozenA : C.vec a.q
  frozenB : C.vec b.q
  glassA : C.mem a.H
  glassB : C.mem b.H
  alternate : F.vec b.u
  varies : ¬ C.mem a.u.1 ∨ ¬ C.mem a.u.2

private theorem axialSign {a b : Stage K} {τ : K} (ht : τ*τ = 1)
    (ua : unitOut a) (ub : unitOut b) (same : out b = scale τ (out a)) :
    ∃ δ : K, δ*δ = 1 ∧ b.Z = δ*a.Z := by
  unfold unitOut at ua ub
  rw [same] at ub
  have eq : (b.Z-a.Z)*(b.Z+a.Z) = 0 := by
    simp only [dot, scale] at ua ub
    grind only
  cases Field.of_mul_eq_zero eq with
  | inl h => exact ⟨1, by grind only, by grind only⟩
  | inr h => exact ⟨0-1, by grind only, by grind only⟩

/-- Each coordinate separates into a rational coefficient and its
multiple by Z. The former subsequently separates along the rotor. -/
private theorem separateCoord {F : Base K} {x y u v H J Z τ δ : K}
    (hx : F.mem x) (hy : F.mem y) (hu : F.mem u) (hv : F.mem v)
    (hh : F.mem H) (hj : F.mem J) (irr : ¬ F.mem Z)
    (ht : τ*τ = 1) (hd : δ*δ = 1)
    (eq : y + (J-δ*Z)*v = τ*(x+(H-Z)*u)) :
    v = (τ*δ)*u ∧ (y-τ*x) + u*((τ*δ)*J-τ*H) = 0 := by
  have tm := sign_mem F ht
  have dm := sign_mem F hd
  have ⟨c,z⟩ := F.separate irr
    (F.sub (F.add hy (F.mul hj hv)) (F.mul tm (F.add hx (F.mul hh hu))))
    (F.sub (F.mul tm hu) (F.mul dm hv)) (by grind only)
  have face : v = (τ*δ)*u := by
    have h := congrArg (fun r => r*δ) z
    grind only
  exact ⟨face, by grind only⟩

private theorem ratio_eq {x y u v s : K}
    (_ny : y ≠ 0) (nv : v ≠ 0) (hu : u = s*x) (hv : v = s*y) :
    u/v = x/y := by
  have hi : s*v⁻¹ = y⁻¹ := by
    apply Field.eq_inv_of_mul_eq_one
    have k := Field.mul_inv_cancel nv
    grind only
  rw [Field.div_eq_mul_inv, Field.div_eq_mul_inv, hu,
      CommSemiring.mul_comm s x, Semiring.mul_assoc, hi]

private theorem slope_eq {x y H J τ δ : K}
    (nh : H ≠ 0) (nj : J ≠ 0) (hd : δ*δ = 1)
    (eq : y = τ*x) (ee : J = δ*H) :
    y/J = (τ*δ)*(x/H) := by
  have hm : (τ*δ*x)/H = y/J := by
    apply ratio_eq nj nh (s := δ)
    · grind only
    · grind only
  rw [← hm, Field.mul_div]

/-- Recover all signed angular quantities needed by the spatial proof,
plus the original incident direction up to the SAME sign τ. -/
structure Result (a b : Stage K) (τ s : K) : Prop where
  matchStage : Match a b s
  incident : b.q = scale τ a.q
  glass : indexSq b = indexSq a
  Hsign : b.H = (τ*s)*a.H
  Zsign : b.Z = (τ*s)*a.Z

theorem angularStage {a b : Stage K} {C F : Base K} {τ : K}
    (r : RotorSlice a b C F) (ht : τ*τ = 1) (same : out b = scale τ (out a)) :
    ∃ s : K, Result a b τ s := by
  obtain ⟨δ,hd,hz⟩ := axialSign ht r.ua r.ub same
  simp only [out, advance, scale, hz, Prod.mk.injEq] at same
  obtain ⟨ux,ex⟩ := separateCoord r.exitA.q.1 (r.up r.frozenB.1)
    r.exitA.u.1 r.alternate.1 r.exitA.H (r.up r.glassB) r.exitA.axial ht hd same.1
  obtain ⟨uy,ey⟩ := separateCoord r.exitA.q.2 (r.up r.frozenB.2)
    r.exitA.u.2 r.alternate.2 r.exitA.H (r.up r.glassB) r.exitA.axial ht hd same.2
  have tm := sign_mem C ht
  have dm := sign_mem C hd
  have m := C.sub (C.mul (C.mul tm dm) r.glassB) (C.mul tm r.glassA)
  have coeff : τ*δ*b.H - τ*a.H = 0 := by
    cases r.varies with
    | inl h => exact (C.separate h (C.sub r.frozenB.1 (C.mul tm r.frozenA.1)) m ex).2
    | inr h => exact (C.separate h (C.sub r.frozenB.2 (C.mul tm r.frozenA.2)) m ey).2
  rw [coeff, Semiring.mul_zero] at ex ey
  have hh : b.H = δ*a.H := by
    have h := congrArg (fun x => τ*δ*x) coeff
    grind only
  have hq : b.q = scale τ a.q := by
    apply Prod.ext <;> simp only [scale] <;> grind only
  have sign : (τ*δ)*(τ*δ) = 1 := by grind only
  have kick : a.H / a.Z - 1 ≠ 0 := by
    intro h
    apply r.exitA.axial
    have inv := Field.mul_inv_cancel r.va.hZ
    rw [Field.div_eq_mul_inv] at h
    have eq : a.Z = a.H := by grind only
    rw [eq]
    exact r.exitA.H
  refine ⟨τ*δ, ⟨⟨r.va,r.vb,sign,?_,Prod.ext ux uy,ratio_eq r.va.hZ r.vb.hZ hh hz,kick⟩,
    hq,?_,by grind only,by grind only⟩⟩
  · apply Prod.ext
    · exact slope_eq r.va.hH r.vb.hH hd (congrArg Prod.fst hq) hh
    · exact slope_eq r.va.hH r.vb.hH hd (congrArg Prod.snd hq) hh
  · simp only [indexSq, hq, dot, scale]
    grind only

#print axioms angularStage

/-- Two calls in physical reverse order. The upstream direction sign τ
survives both stages. Each rotor may use its own constant and phase fields. -/
theorem firstTwo {a₁ a₂ a₃ b₁ b₂ b₃ : Stage K} {C₁ F₁ C₂ F₂ : Base K} {τ : K}
    (A : Stack a₁ a₂ a₃) (B : Stack b₁ b₂ b₃)
    (r₁ : RotorSlice a₁ b₁ C₁ F₁) (r₂ : RotorSlice a₂ b₂ C₂ F₂)
    (ht : τ*τ = 1) (incoming : b₃.q = scale τ a₃.q) :
    ∃ s₁ s₂ : K, Result a₁ b₁ τ s₁ ∧ Result a₂ b₂ τ s₂ := by
  have q₂ : out b₂ = scale τ (out a₂) :=
    B.air3.symm.trans (incoming.trans (congrArg (scale τ) A.air3))
  obtain ⟨s₂,h₂⟩ := angularStage r₂ ht q₂
  have q₁ : out b₁ = scale τ (out a₁) :=
    B.air2.symm.trans (h₂.incident.trans (congrArg (scale τ) A.air2))
  obtain ⟨s₁,h₁⟩ := angularStage r₁ ht q₁
  exact ⟨s₁,s₂,h₁,h₂⟩

private theorem scaled_in (a : Stage K) (v : a.Valid) :
    a.q = scale a.H a.r := by
  have hi := Field.mul_inv_cancel v.hH
  apply Prod.ext <;> simp only [scale, Stage.r, inside, Field.div_eq_mul_inv] <;> grind only

private theorem glass_factor (a : Stage K) (v : a.Valid) :
    indexSq a = (1 + dot a.r a.r)*(a.H*a.H) := by
  unfold indexSq
  rw [scaled_in a v]
  simp only [scale, dot]
  grind only

/-- A terminal slope match and equal squared glass indices determine the
signed incoming direction, with no separately assumed sign. -/
theorem terminalInput {a b : Stage K} {s : K} (m : Match a b s)
    (eq : indexSq b = indexSq a) (active : indexSq a ≠ 0) :
    ∃ τ : K, τ*τ = 1 ∧ b.q = scale τ a.q := by
  have rr : dot b.r b.r = dot a.r a.r := by
    have hs := m.sign
    simp only [dot, m.slope, scale]
    grind only
  rw [glass_factor a m.va] at active
  have nc : 1 + dot a.r a.r ≠ 0 := by
    intro h
    apply active
    rw [h, Semiring.zero_mul]
  rw [glass_factor b m.vb, glass_factor a m.va, rr] at eq
  have z : (b.H-a.H)*(b.H+a.H) = 0 := by
    apply cancel0 nc
    grind only
  have hsign : ∃ δ : K, δ*δ = 1 ∧ b.H = δ*a.H := by
    cases Field.of_mul_eq_zero z with
    | inl h => exact ⟨1, by grind only, by grind only⟩
    | inr h => exact ⟨0-1, by grind only, by grind only⟩
  obtain ⟨δ,hd,he⟩ := hsign
  have hs := m.sign
  refine ⟨δ*s, by grind only, ?_⟩
  rw [scaled_in b m.vb, scaled_in a m.va, m.slope, he]
  apply Prod.ext <;> simp only [scale] <;> grind only

/-- Supply the first two spatial matches from the terminal angular match
and its squared index. No signed incident directions are required. -/
theorem fromTerminal {a₁ a₂ a₃ b₁ b₂ b₃ : Stage K} {C₁ F₁ C₂ F₂ : Base K} {s₃ : K}
    (A : Stack a₁ a₂ a₃) (B : Stack b₁ b₂ b₃)
    (r₁ : RotorSlice a₁ b₁ C₁ F₁) (r₂ : RotorSlice a₂ b₂ C₂ F₂)
    (m : Match a₃ b₃ s₃) (eq : indexSq b₃ = indexSq a₃) (active : indexSq a₃ ≠ 0) :
    ∃ τ s₁ s₂ : K, τ*τ = 1 ∧ Result a₁ b₁ τ s₁ ∧ Result a₂ b₂ τ s₂ := by
  obtain ⟨τ,ht,hi⟩ := terminalInput m eq active
  obtain ⟨s₁,s₂,h₁,h₂⟩ := firstTwo A B r₁ r₂ ht hi
  exact ⟨τ,s₁,s₂,ht,h₁,h₂⟩

#print axioms firstTwo
#print axioms terminalInput
#print axioms fromTerminal

end Wedge.Angular
