import WitnessTheorem

/-! Radial contraction on the nine-tick chart. This is the argument of
NativePersistence applied to the nine strict exposures only. The ray
contraction lemmas concern individual ticks and impose no conditions
at later times. -/
noncomputable section
namespace Wedge.Nine
open Wedge.Witness Wedge.AnalyticOptics Filter Topology
set_option maxHeartbeats 1800000
set_option maxRecDepth 4000

abbrev domainNine := Record.domain (Record.clock20 9)
def openNine : Set Record.Parameters :=
  {x ∈ domainNine | ∀ i, 1 < ((Record.unpack x).rotor i).glass}

theorem subsetNine : allowed ⊆ openNine := by
  intro x hx
  exact ⟨⟨hx.1.chart,fun k => hx.1.strict (Fin.castLE (by decide : 9 ≤ 17) k)⟩,hx.2⟩

theorem openNine_open : IsOpen openNine := by
  apply isOpen_iff_mem_nhds.mpr
  intro x hx
  have near : ∀ᶠ y in 𝓝 x, ∀ i, 1 < ((Record.unpack y).rotor i).glass := by
    apply Filter.eventually_all.mpr
    intro i
    exact continuousAt_const.eventually_lt
      ((Record.unpackAnalytic x).index i).continuousAt (hx.2 i)
  exact (((Record.chart20 9).1.eventually_mem hx.1).and near)

theorem flat_of_openNine {x : Record.Parameters} (h : x ∈ openNine)
    (flat : ∀ i, x (tilt i) = 0) : x ∈ FlatState := by
  have strict := h.1.strict 0
  exact ⟨flat,h.2,strict.v₁.spacing,strict.v₃.spacing,h.1.chart.ax,h.1.chart.ay⟩

def FlatRule : Prop := ∀ {x : Record.Parameters}, Record.Chart (Record.unpack x) →
  (∀ i, 1 < ((Record.unpack x).rotor i).glass) → 0 < (Record.unpack x).gap →
  0 < (Record.unpack x).distance → (∀ i, x (tilt i) = 0) → x ∈ openNine

def RadialRule : Prop := ∀ {x : Record.Parameters}, x ∈ openNine →
  ∀ i : Fin 3, (∀ j : Fin 3, i < j → x (tilt j) = 0) →
  ∀ {r : ℝ}, r ∈ Set.Icc (0:ℝ) 1 → shrink x i r ∈ openNine

theorem flat_subset (rule : FlatRule) : FlatState ⊆ openNine := by
  rintro x ⟨f,n,g,d,a,b⟩
  refine rule ⟨?_,a,b⟩ n g d f
  intro i
  change Record.Principal (x (tilt i))
  rw [f]
  exact ⟨by linarith [Real.pi_pos],by linarith [Real.pi_pos]⟩

theorem one_step (rule : RadialRule) {x : Record.Parameters} (h : x ∈ openNine)
    (i : Fin 3) (flat : ∀ j, i < j → x (tilt j) = 0) :
    JoinedIn openNine x (shrink x i 0) := by
  have cont : Continuous (fun r : unitInterval => shrink x i r.val) := by
    apply continuous_pi
    intro j
    by_cases eq : j = tilt i
    · subst j
      simp only [shrink,Function.update_self]
      exact Real.continuous_arctan.comp (continuous_subtype_val.mul continuous_const)
    · simp only [shrink, Function.update_of_ne eq]
      exact continuous_const
  have at1 : shrink x i 1 = x := by
    have p : Record.Principal (x (tilt i)) := h.1.chart.wedge i
    change Function.update x (tilt i) (Real.arctan (1*Real.tan (x (tilt i)))) = x
    rw [one_mul,Real.arctan_tan p.1 p.2,Function.update_eq_self]
  apply JoinedIn.symm
  exact ⟨⟨⟨_,cont⟩,rfl,at1⟩,fun r => rule h i flat r.property⟩

theorem reaches_flat (rule : RadialRule) {x : Record.Parameters} (h : x ∈ openNine) :
    ∃ z ∈ FlatState, JoinedIn openNine x z := by
  have zero (v : Record.Parameters) (i : Fin 3) : shrink v i 0 (tilt i) = 0 := by
    simp [shrink]
  have last : ∀ j : Fin 3, 2 < j → x (tilt j) = 0 := fun j hj => by omega
  let a := shrink x 2 0
  let b := shrink a 1 0
  let c := shrink b 0 0
  have ha : a ∈ openNine := rule h 2 last ⟨le_rfl,zero_le_one⟩
  have second : ∀ j : Fin 3, 1 < j → a (tilt j) = 0 := by
    intro j hj
    rw [show j = 2 by omega]
    exact zero _ _
  have hb : b ∈ openNine := rule ha 1 second ⟨le_rfl,zero_le_one⟩
  have first : ∀ j : Fin 3, 0 < j → b (tilt j) = 0 := by
    intro j hj
    have e : j = 1 ∨ j = 2 := by omega
    rcases e with rfl|rfl
    · exact zero _ _
    · simp only [b,shrink, Function.update_of_ne (show tilt 2 ≠ tilt 1 by decide)]
      exact second 2 (by decide)
  have hc : c ∈ openNine := rule hb 0 first ⟨le_rfl,zero_le_one⟩
  refine ⟨c,flat_of_openNine hc ?_,((one_step rule h 2 last).trans
    (one_step rule ha 1 second)).trans (one_step rule hb 0 first)⟩
  intro j
  fin_cases j
  · exact zero _ _
  · change c (tilt 1) = 0
    simp only [c,shrink,Function.update_of_ne (show tilt 1 ≠ tilt 0 by decide)]
    exact first 1 (by decide)
  · change c (tilt 2) = 0
    simp only [c,shrink,Function.update_of_ne (show tilt 2 ≠ tilt 0 by decide)]
    exact first 2 (by decide)

theorem connected (f : FlatRule) (s : RadialRule) (ne : openNine.Nonempty) :
    IsPreconnected openNine := by
  obtain ⟨x,hx⟩ := ne
  obtain ⟨z,hz,_⟩ := reaches_flat s hx
  have pc : IsPathConnected openNine := by
    refine ⟨z,flat_subset f hz,?_⟩
    intro y hy
    obtain ⟨w,hw,r⟩ := reaches_flat s hy
    obtain ⟨u,_,paths⟩ := flat_convex.isPathConnected ⟨z,hz⟩
    obtain ⟨γ,hγ⟩ := (paths hz).symm.trans (paths hw)
    have j : JoinedIn openNine z w := ⟨γ,fun t => flat_subset f (hγ t)⟩
    exact j.trans r.symm
  exact pc.isConnected.isPreconnected

private def damp (u : Plane) (r : ℝ) : Plane := (r*u.1,r*u.2)

private theorem adjustFace (v : Record.Native) (i j : Fin 3) (r t : ℝ) :
    Record.face ((adjusted v i r).rotor j) t =
    if j=i then damp (Record.face (v.rotor j) t) r else Record.face (v.rotor j) t := by
  by_cases h : j = i
  · subst j
    simp only [adjusted,Record.face,Record.angle,if_true,Real.tan_arctan,damp,mul_assoc]
  · simp only [adjusted,Record.face,Record.angle,if_neg h]

private theorem zeroFace (x : Record.Parameters) (j : Fin 3)
    (flat : x (tilt j) = 0) (t : ℝ) :
    Record.face ((Record.unpack x).rotor j) t = (0,0) := by
  have h : ((Record.unpack x).rotor j).wedge = 0 := flat
  simp [Record.face,h]

private theorem airPositive (v : Record.Native) :
    0 < 1 - Wedge.Terminal.dot (Record.momentum v) (Record.momentum v) := by
  let z := Real.sqrt (Record.lengthSq v)
  have pos : 0 < z := Real.sqrt_pos.mpr (Record.lengthPos v)
  have eq : z^2 = 1 + Wedge.Terminal.dot (Record.slope v) (Record.slope v) :=
    Real.sq_sqrt (Record.lengthPos v).le
  have id : 1 - Wedge.Terminal.dot (Record.momentum v) (Record.momentum v) = 1/z^2 := by
    change 1 - Wedge.Terminal.dot (Wedge.Terminal.inside (Record.slope v) z)
      (Wedge.Terminal.inside (Record.slope v) z) = 1/z^2
    simp only [Wedge.Terminal.dot,Wedge.Terminal.inside] at eq ⊢
    field_simp
    linarith only [eq]
  rw [id]
  positivity

private theorem plate (a : StageInput) (f : a.u = (0,0))
    (n : 1 < a.n) (d : 0 < a.ell) (air : 0 < a.air) : a.Strict := by
  have h : a = (⟨a.p,a.q,(0,0),a.n,a.ell⟩ : StageInput) := by
    rw [← f]
  rw [h]
  exact StageInput.flatStrict a.p a.q a.n a.ell n d air

/-- After changing the first wedge the two following plates are
rechecked using the new Q at each stage. -/
private theorem firstContract (a : Scanner) (ha : a.Strict)
    (n₁ : 1 < a.n₁) (n₂ : 1 < a.n₂) (n₃ : 1 < a.n₃)
    (f₂ : a.u₂ = (0,0)) (f₃ : a.u₃ = (0,0))
    {r : ℝ} (hr : r ∈ Set.Icc (0:ℝ) 1) :
    ({a with u₁ := damp a.u₁ r} : Scanner).Strict := by
  let b : Scanner := {a with u₁ := damp a.u₁ r}
  have h₁ : b.one.Strict := a.one.contract ha.v₁ n₁ hr
  have h₂ : b.two.Strict := plate _ f₂ n₂ ha.v₂.spacing (b.one.outgoing h₁)
  have h₃ : b.three.Strict := plate _ f₃ n₃ ha.v₃.spacing (b.two.outgoing h₂)
  exact ⟨h₁,h₂,h₃⟩

private theorem secondContract (a : Scanner) (ha : a.Strict)
    (n₂ : 1 < a.n₂) (n₃ : 1 < a.n₃) (f₃ : a.u₃ = (0,0))
    {r : ℝ} (hr : r ∈ Set.Icc (0:ℝ) 1) :
    ({a with u₂ := damp a.u₂ r} : Scanner).Strict := by
  let b : Scanner := {a with u₂ := damp a.u₂ r}
  have h₂ : b.two.Strict := a.two.contract ha.v₂ n₂ hr
  have h₃ : b.three.Strict := plate _ f₃ n₃ ha.v₃.spacing (b.two.outgoing h₂)
  exact ⟨ha.v₁,h₂,h₃⟩

private theorem thirdContract (a : Scanner) (ha : a.Strict)
    (n₃ : 1 < a.n₃) {r : ℝ} (hr : r ∈ Set.Icc (0:ℝ) 1) :
    ({a with u₃ := damp a.u₃ r} : Scanner).Strict :=
  ⟨ha.v₁,ha.v₂,a.three.contract ha.v₃ n₃ hr⟩

private theorem adjustedStrict (x : Record.Parameters) (i : Fin 3) (t : ℝ)
    (ha : (Record.snapshot (Record.unpack x) t).Strict)
    (index : ∀ j, 1 < ((Record.unpack x).rotor j).glass)
    (flat : ∀ j : Fin 3, i < j → x (tilt j) = 0)
    {r : ℝ} (hr : r ∈ Set.Icc (0:ℝ) 1) :
    (Record.snapshot (adjusted (Record.unpack x) i r) t).Strict := by
  let a := Record.snapshot (Record.unpack x) t
  rw [Record.snapshot,adjustFace,adjustFace,adjustFace]
  by_cases h₀ : i = 0
  · subst i
    rw [if_pos rfl, if_neg (by decide : (1:Fin 3) ≠ 0), if_neg (by decide : (2:Fin 3) ≠ 0)]
    exact firstContract a ha (index 0) (index 1) (index 2)
      (zeroFace x 1 (flat 1 (by decide)) t) (zeroFace x 2 (flat 2 (by decide)) t) hr
  by_cases h₁ : i = 1
  · subst i
    rw [if_neg (by decide : (0:Fin 3) ≠ 1),if_pos rfl,if_neg (by decide : (2:Fin 3) ≠ 1)]
    exact secondContract a ha (index 1) (index 2) (zeroFace x 2 (flat 2 (by decide)) t) hr
  have h₂ : i = 2 := by omega
  subst i
  rw [if_neg (by decide : (0:Fin 3) ≠ 2),if_neg (by decide : (1:Fin 3) ≠ 2),if_pos rfl]
  exact thirdContract a ha (index 2) hr

theorem shrink_openNine {x : Record.Parameters} (hx : x ∈ openNine) (i : Fin 3)
    (flat : ∀ j : Fin 3, i < j → x (tilt j) = 0)
    {r : ℝ} (hr : r ∈ Set.Icc (0:ℝ) 1) : shrink x i r ∈ openNine := by
  change Record.Admissible (Record.clock20 9) (Record.unpack (shrink x i r)) ∧
    ∀ j, 1 < ((Record.unpack (shrink x i r)).rotor j).glass
  rw [unpack_shrink]
  refine ⟨⟨⟨?_,hx.1.chart.ax,hx.1.chart.ay⟩,?_⟩,hx.2⟩
  · intro j
    simp only [adjusted]
    split
    · exact Real.arctan_mem_Ioo _
    · exact hx.1.chart.wedge j
  · intro k
    exact adjustedStrict x i _ (hx.1.strict k) hx.2 flat hr

theorem flat_openNine {x : Record.Parameters}
    (chart : Record.Chart (Record.unpack x))
    (index : ∀ i, 1 < ((Record.unpack x).rotor i).glass)
    (gap : 0 < (Record.unpack x).gap) (dist : 0 < (Record.unpack x).distance)
    (flat : ∀ i, x (tilt i) = 0) : x ∈ openNine := by
  refine ⟨⟨chart,?_⟩,index⟩
  intro k
  let t := Record.clock20 9 k
  let a := Record.snapshot (Record.unpack x) t
  have h₁ : a.one.Strict := plate _ (zeroFace x 0 (flat 0) t) (index 0) gap
    (airPositive (Record.unpack x))
  have h₂ : a.two.Strict := plate _ (zeroFace x 1 (flat 1) t) (index 1) gap (a.one.outgoing h₁)
  have h₃ : a.three.Strict := plate _ (zeroFace x 2 (flat 2) t) (index 2) dist (a.two.outgoing h₂)
  exact ⟨h₁,h₂,h₃⟩


theorem preconnected : IsPreconnected openNine :=
  connected (fun {_} => flat_openNine) (fun {_} => shrink_openNine)
    (by obtain ⟨t,h⟩ := center_inside.exists; exact ⟨center t,subsetNine h⟩)

#print axioms subsetNine
#print axioms openNine_open
#print axioms preconnected
end Wedge.Nine
