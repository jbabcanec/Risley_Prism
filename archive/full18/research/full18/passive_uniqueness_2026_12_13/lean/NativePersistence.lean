import NativeJacobian
import Mathlib.Analysis.Calculus.FDeriv.Analytic
import Mathlib.Analysis.Analytic.Linear
import FiniteChart
import Mathlib.Analysis.Convex.PathConnected
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Arctan
import Mathlib.Tactic.FinCases
import AnalyticStage
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity

/-! Analyticity and generic rank for the actual clocked native
Jacobian on open connected parameter regions. -/
noncomputable section
open Filter Topology Matrix
namespace Wedge.NativeRank
open Wedge.AnalyticOptics Wedge.Witness
set_option maxHeartbeats 1200000

abbrev PhysicalDomain := Record.domain (Record.clock20 17)

theorem output_analytic {x : Record.Parameters} (hx : x ∈ PhysicalDomain) (i : Fin 34) :
    AnalyticAt ℝ (output i) x := by
  let p (y : Record.Parameters) :=
    (Record.snapshot (Record.unpack y) (WitnessClock.tick (i.val/2))).screen
  have h := Record.snapshotAnalytic (Record.unpackAnalytic x) hx.chart (WitnessClock.tick (i.val/2))
  have strict : (Record.snapshot (Record.unpack x) (WitnessClock.tick (i.val/2))).Strict :=
    hx.strict ⟨i.val/2,by omega⟩
  have a : AnalyticAt ℝ p x := Scanner.screenAnalytic h strict
  by_cases e : axis i.val = true
  · rw [show output i = fun y => (p y).2 by funext y; simp only [output,e,if_true,p]]
    exact (analyticAt_snd (p := p x) (𝕜 := ℝ)).comp (f := p) a
  · rw [show output i = fun y => (p y).1 by funext y; simp only [output,if_neg e,p]]
    exact (analyticAt_fst (p := p x) (𝕜 := ℝ)).comp (f := p) a

theorem jacobian_analytic {U : Set Record.Parameters} (inChart : U ⊆ PhysicalDomain)
    (i : Fin 34) (j : Fin 18) :
    AnalyticOnNhd ℝ (fun x => jacobian x i j) U := by
  intro x hx
  have h := (output_analytic (inChart hx) i).fderiv
  let eval := ContinuousLinearMap.apply ℝ ℝ (Pi.single j 1 : Record.Parameters)
  exact (eval.analyticAt (fderiv ℝ (output i) x)).comp (f := fderiv ℝ (output i)) h

theorem lifted_analytic {U : Set Record.Parameters} (inChart : U ⊆ PhysicalDomain)
    (i : Fin 34) (j : Pair) :
    AnalyticOnNhd ℝ (fun x => Lifted (jacobian x) i j) U := by
  cases j with
  | inl l => exact jacobian_analytic inChart i l
  | inr r =>
    simp only [Lifted,fromCols_apply_inr,ticks_apply]
    exact analyticOnNhd_const.mul (jacobian_analytic inChart i r)

theorem square_analytic {n : ℕ} {ι : Type} [Fintype ι]
    {U : Set Record.Parameters} (hn : n ≤ 34)
    {M : Record.Parameters → Matrix (Fin 34) ι ℝ}
    (entries : ∀ i j, AnalyticOnNhd ℝ (fun x => M x i j) U)
    (C : Matrix ι (Fin n) ℝ) (i j : Fin n) :
    AnalyticOnNhd ℝ (fun x => (firstRows n * M x * C) i j) U := by
  let f (a : ι) (x : Record.Parameters) := M x (Fin.castLE hn i) a * C a j
  have eq : (fun x => (firstRows n * M x * C) i j) = ∑ a, f a := by
    funext x
    rw [Matrix.mul_apply]
    simp only [firstRows_apply hn, Finset.sum_apply, f]
  rw [eq]
  exact Finset.analyticOnNhd_sum _ fun a _ =>
    (entries (Fin.castLE hn i) a).mul analyticOnNhd_const

def CorrectRanks (x : Record.Parameters) : Prop :=
  (jacobian x).rank = 18 ∧ (Lifted (jacobian x)).rank = 33

/-- The same two fixed column combinations suffice on an open dense
subset of the connected chart. In particular they do not have to be
rediscovered for each scanner. -/
theorem generic_from_factors {U : Set Record.Parameters}
    (op : IsOpen U) (conn : IsPreconnected U) (inChart : U ⊆ PhysicalDomain)
    (C18 : Matrix (Fin 18) (Fin 18) ℝ) (C33 : Matrix Pair (Fin 33) ℝ)
    (witness : ∃ z ∈ U,
      Function.Injective (firstRows 18 * jacobian z * C18).mulVec ∧
      Function.Injective (firstRows 33 * Lifted (jacobian z) * C33).mulVec) :
    ∃ G : Set Record.Parameters, IsOpen G ∧ G ⊆ U ∧ U ⊆ closure G ∧
      ∀ x ∈ G, CorrectRanks x := by
  obtain ⟨z,hz,e₁,e₂⟩ := witness
  let M (x : Record.Parameters) := firstRows 18 * jacobian x * C18
  let N (x : Record.Parameters) := firstRows 33 * Lifted (jacobian x) * C33
  let A := {x ∈ U | Function.Injective (M x).mulVec}
  let B := {x ∈ U | Function.Injective (N x).mulVec}
  obtain ⟨oa,da⟩ : IsOpen A ∧ U ⊆ closure A :=
    Persistence.generic_rank op conn M
      (square_analytic (M := jacobian) (by decide) (jacobian_analytic inChart) C18)
      ⟨z,hz,e₁⟩
  obtain ⟨ob,db⟩ : IsOpen B ∧ U ⊆ closure B :=
    Persistence.generic_rank op conn N
      (square_analytic (M := fun y => Lifted (jacobian y)) (by decide)
        (lifted_analytic inChart) C33) ⟨z,hz,e₂⟩
  refine ⟨A ∩ B, oa.inter ob, fun _ hx => hx.1.1, ?_, ?_⟩
  · have sub : A ⊆ closure (A ∩ B) :=
      fun _ h => oa.inter_closure ⟨h,db h.1⟩
    exact da.trans (closure_minimal sub isClosed_closure)
  · intro x hx
    exact native20 (clock_law (inChart hx.1.1)) C18 C33 hx.1.2 hx.2.2 rfl rfl

theorem generic_from_directions {U : Set Record.Parameters}
    (op : IsOpen U) (conn : IsPreconnected U) (inChart : U ⊆ PhysicalDomain)
    {z : Record.Parameters} (hz : z ∈ U) {t : ℝ}
    (u : Directions t (jacobian z)) (p : Phases t (jacobian z))
    (inj33 : Function.Injective (measured 33 t).mulVec)
    (inj18 : Function.Injective (measured 18 t).mulVec) :
    ∃ G : Set Record.Parameters, IsOpen G ∧ G ⊆ U ∧ U ⊆ closure G ∧
      ∀ x ∈ G, CorrectRanks x := by
  obtain ⟨C18,h18⟩ := factor18 u p
  obtain ⟨C33,h33⟩ := factor33 u p
  exact generic_from_factors op conn inChart C18 C33
    ⟨z,hz,h18 ▸ inj18,h33 ▸ inj33⟩

#print axioms jacobian_analytic
#print axioms lifted_analytic
#print axioms generic_from_factors
#print axioms generic_from_directions

private theorem fullSquare {n : ℕ} (A : Matrix (Fin n) (Fin n) ℝ) :
    Function.Injective A.mulVec ↔ A.rank = n := by
  constructor
  · intro h
    simpa only [Fintype.card_fin] using A.rank_of_isUnit
      (Matrix.mulVec_injective_iff_isUnit.mp h)
  · intro h
    have top : LinearMap.range A.mulVecLin = ⊤ := by
      apply Submodule.eq_top_of_finrank_eq
      rw [Module.finrank_pi, Fintype.card_fin]
      exact h
    exact (LinearMap.injective_iff_surjective (f := A.mulVecLin)).mpr
      (LinearMap.range_eq_top.mp top)

private theorem thinRank {J : Native} (law : ClockLaw J ticks (2*Real.pi/20)) :
    (thin J ticks).rank = (Lifted J).rank := by
  have a : (Lifted J).rank ≤ (thin J ticks).rank := by
    rw [Lifted, full_factor _ _ _ law]
    exact Matrix.rank_mul_le_left _ _
  have b : (thin J ticks).rank ≤ (Lifted J).rank := by
    let take : Reduced → Pair := Sum.map retained id
    have eq : thin J ticks = (Lifted J).submatrix id take := by
      ext i j
      cases j <;> rfl
    rw [eq]
    exact Matrix.rank_submatrix_le _ _ _
  exact Nat.le_antisymm b a

private theorem allOfWidth {n : ℕ} {U : Set Record.Parameters}
    (op : IsOpen U) (conn : IsPreconnected U)
    {M : Record.Parameters → Matrix (Fin 34) (Fin n) ℝ}
    (entries : ∀ i j, AnalyticOnNhd ℝ (fun x => M x i j) U)
    (w : ∃ z ∈ U, (M z).rank = n) :
    IsOpen {x ∈ U | (M x).rank = n} ∧ U ⊆ closure {x ∈ U | (M x).rank = n} := by
  let G := fun x => (M x)ᵀ * M x
  have eq (x) : Function.Injective (G x).mulVec ↔ (M x).rank = n := by
    rw [fullSquare,show (G x).rank = (M x).rank from Matrix.rank_transpose_mul_self _]
  have ag (i j) : AnalyticOnNhd ℝ (fun x => G x i j) U := by
    let f := fun l x => M x l i * M x l j
    have e : (fun x => G x i j) = ∑ l, f l := by
      funext x
      simp only [G, Matrix.mul_apply,transpose_apply,Finset.sum_apply,f]
    rw [e]
    exact Finset.analyticOnNhd_sum _ fun l _ => (entries l i).mul (entries l j)
  obtain ⟨x,hx,r⟩ := w
  simpa only [eq] using Persistence.generic_rank op conn G ag ⟨x,hx,(eq x).mpr r⟩

private def ridx : Fin 33 ≃ Reduced :=
  (Fintype.equivFinOfCardEq (α := Reduced) (n := 33)
    (by simp [Reduced,Fintype.card_sum])).symm

private def reducedMatrix (x : Record.Parameters) : Matrix (Fin 34) (Fin 33) ℝ :=
  (thin (jacobian x) ticks).submatrix (Equiv.refl _) ridx

private theorem reducedRank {x : Record.Parameters} (h : x ∈ PhysicalDomain) :
    (reducedMatrix x).rank = (Lifted (jacobian x)).rank :=
  (Matrix.rank_submatrix _ _ _).trans (thinRank (clock_law h))

private theorem reducedAnalytic {U : Set Record.Parameters} (inChart : U ⊆ PhysicalDomain)
    (i : Fin 34) (j : Fin 33) :
    AnalyticOnNhd ℝ (fun x => reducedMatrix x i j) U := by
  change AnalyticOnNhd ℝ (fun x => thin (jacobian x) ticks i (ridx j)) U
  cases h : ridx j with
  | inl l => exact jacobian_analytic inChart i (retained l)
  | inr r => exact lifted_analytic inChart i (.inr r)

/-- The exact locus with both ranks is open and dense in U. Only
one point of U with both ranks is required. The ordinary and lifted
rank tests use Gram matrices, hence need no choice of minors. -/
theorem generic_native {U : Set Record.Parameters}
    (op : IsOpen U) (conn : IsPreconnected U) (inChart : U ⊆ PhysicalDomain)
    (w : ∃ x ∈ U, (jacobian x).rank = 18 ∧ (Lifted (jacobian x)).rank = 33) :
    IsOpen {x ∈ U | CorrectRanks x} ∧ U ⊆ closure {x ∈ U | CorrectRanks x} := by
  obtain ⟨z,hz,j,r⟩ := w
  let A := {x ∈ U | (jacobian x).rank = 18}
  let B := {x ∈ U | (reducedMatrix x).rank = 33}
  have rz : (reducedMatrix z).rank = 33 := (reducedRank (inChart hz)).trans r
  obtain ⟨oa,da⟩ : IsOpen A ∧ U ⊆ closure A :=
    allOfWidth op conn (M := jacobian) (jacobian_analytic inChart) ⟨z,hz,j⟩
  obtain ⟨ob,db⟩ : IsOpen B ∧ U ⊆ closure B :=
    allOfWidth op conn (M := reducedMatrix) (reducedAnalytic inChart) ⟨z,hz,rz⟩
  have eq : {x ∈ U | CorrectRanks x} = A ∩ B := by
    ext x
    constructor
    · intro h
      exact ⟨⟨h.1,h.2.1⟩,h.1,(reducedRank (inChart h.1)).trans h.2.2⟩
    · intro h
      exact ⟨h.1.1,h.1.2,(reducedRank (inChart h.1.1)).symm.trans h.2.2⟩
  rw [eq]
  have sub : A ⊆ closure (A ∩ B) :=
    fun _ h => oa.inter_closure ⟨h,db h.1⟩
  exact ⟨oa.inter ob,da.trans (closure_minimal sub isClosed_closure)⟩

#print axioms generic_native

/-- Convenience form for a witness constructed as a punctured
positive-scale limit. -/
theorem generic_from_path {U : Set Record.Parameters}
    (op : IsOpen U) (conn : IsPreconnected U) (inChart : U ⊆ PhysicalDomain)
    (path : ℝ → Record.Parameters)
    (inside : ∀ᶠ t in 𝓝[>] (0:ℝ), path t ∈ U)
    (ranks : ∀ᶠ t in 𝓝[>] (0:ℝ),
      (jacobian (path t)).rank = 18 ∧ (Lifted (jacobian (path t))).rank = 33) :
    IsOpen {x ∈ U | CorrectRanks x} ∧ U ⊆ closure {x ∈ U | CorrectRanks x} := by
  obtain ⟨t,ht,r⟩ := (inside.and ranks).exists
  exact generic_native op conn inChart ⟨path t,ht,r⟩

#print axioms generic_from_path

end Wedge.NativeRank
end

/-! Signed chart for the strict three-prism problem, with indices
above the ambient value and all 17 exposures admissible. -/
noncomputable section
namespace Wedge.Witness
open Wedge.AnalyticOptics

def tilt (i : Fin 3) : Fin 18 := (Fin.castLE (by decide : 3 ≤ 18) i)+3

def allowed : Set Record.Parameters :=
  {x ∈ Record.domain (Record.clock20 17) | ∀ i : Fin 3, 1 < ((Record.unpack x).rotor i).glass}

def shrink (x : Record.Parameters) (i : Fin 3) (r : ℝ) : Record.Parameters :=
  Function.update x (tilt i)
    (Real.arctan (r * Real.tan (((Record.unpack x).rotor i).wedge)))

end Wedge.Witness
end

noncomputable section
open Filter Topology
namespace Wedge.Witness
open Wedge.AnalyticOptics
set_option maxHeartbeats 1600000

/-- The open chart is larger than the hardware box. It allows the
signed wedge paths to pass through zero, without changing a phase. -/
theorem allowed_open : IsOpen allowed := by
  apply isOpen_iff_mem_nhds.mpr
  intro x hx
  have near : ∀ᶠ y in 𝓝 x, ∀ i, 1 < ((Record.unpack y).rotor i).glass := by
    apply Filter.eventually_all.mpr
    intro i
    exact continuousAt_const.eventually_lt
      ((Record.unpackAnalytic x).index i).continuousAt (hx.2 i)
  exact ((Record.chart17.1.eventually_mem hx.1).and near)

def FlatState : Set Record.Parameters := {x |
  (∀ i, x (tilt i) = 0) ∧ (∀ i, 1 < ((Record.unpack x).rotor i).glass) ∧
  0 < x 13 ∧ 0 < x 12 ∧ Record.Principal (x 14) ∧ Record.Principal (x 15)}

theorem flat_convex : Convex ℝ FlatState := by
  intro x hx y hy a b ha hb hab
  obtain ⟨fx,nx,gx,dx,ax,bx⟩ := hx
  obtain ⟨fy,ny,gy,dy,ay',by'⟩ := hy
  refine ⟨?_,?_,(convex_Ioi (𝕜:=ℝ) (0:ℝ)) gx gy ha hb hab,
    (convex_Ioi (𝕜:=ℝ) (0:ℝ)) dx dy ha hb hab,
    (convex_Ioo (𝕜:=ℝ) _ _) ax ay' ha hb hab,
    (convex_Ioo (𝕜:=ℝ) _ _) bx by' ha hb hab⟩
  · intro i
    simp [fx,fy]
  · intro i
    exact (convex_Ioi (𝕜:=ℝ) (1:ℝ)) (nx i) (ny i) ha hb hab

theorem flat_of_allowed {x : Record.Parameters} (h : x ∈ allowed)
    (flat : ∀ i, x (tilt i) = 0) : x ∈ FlatState := by
  have strict := h.1.strict 0
  exact ⟨flat,h.2,strict.v₁.spacing,strict.v₃.spacing,h.1.chart.ax,h.1.chart.ay⟩

def FlatRule : Prop := ∀ {x : Record.Parameters}, Record.Chart (Record.unpack x) →
  (∀ i, 1 < ((Record.unpack x).rotor i).glass) → 0 < (Record.unpack x).gap →
  0 < (Record.unpack x).distance → (∀ i, x (tilt i) = 0) → x ∈ allowed

def RadialRule : Prop := ∀ {x : Record.Parameters}, x ∈ allowed →
  ∀ i : Fin 3, (∀ j : Fin 3, i < j → x (tilt j) = 0) →
  ∀ {r : ℝ}, r ∈ Set.Icc (0:ℝ) 1 → shrink x i r ∈ allowed

theorem flat_subset (rule : FlatRule) : FlatState ⊆ allowed := by
  rintro x ⟨f,n,g,d,a,b⟩
  refine rule ⟨?_,a,b⟩ n g d f
  intro i
  change Record.Principal (x (tilt i))
  rw [f]
  exact ⟨by linarith [Real.pi_pos],by linarith [Real.pi_pos]⟩

theorem one_step (rule : RadialRule) {x : Record.Parameters} (h : x ∈ allowed)
    (i : Fin 3) (flat : ∀ j, i < j → x (tilt j) = 0) :
    JoinedIn allowed x (shrink x i 0) := by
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

theorem reaches_flat (rule : RadialRule) {x : Record.Parameters} (h : x ∈ allowed) :
    ∃ z ∈ FlatState, JoinedIn allowed x z := by
  have zero (v : Record.Parameters) (i : Fin 3) : shrink v i 0 (tilt i) = 0 := by
    simp [shrink]
  have last : ∀ j : Fin 3, 2 < j → x (tilt j) = 0 := fun j hj => by omega
  let a := shrink x 2 0
  let b := shrink a 1 0
  let c := shrink b 0 0
  have ha : a ∈ allowed := rule h 2 last ⟨le_rfl,zero_le_one⟩
  have second : ∀ j : Fin 3, 1 < j → a (tilt j) = 0 := by
    intro j hj
    rw [show j = 2 by omega]
    exact zero _ _
  have hb : b ∈ allowed := rule ha 1 second ⟨le_rfl,zero_le_one⟩
  have first : ∀ j : Fin 3, 0 < j → b (tilt j) = 0 := by
    intro j hj
    have e : j = 1 ∨ j = 2 := by omega
    rcases e with rfl|rfl
    · exact zero _ _
    · simp only [b,shrink, Function.update_of_ne (show tilt 2 ≠ tilt 1 by decide)]
      exact second 2 (by decide)
  have hc : c ∈ allowed := rule hb 0 first ⟨le_rfl,zero_le_one⟩
  refine ⟨c,flat_of_allowed hc ?_,((one_step rule h 2 last).trans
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

theorem connected (f : FlatRule) (s : RadialRule) (ne : allowed.Nonempty) :
    IsPreconnected allowed := by
  obtain ⟨x,hx⟩ := ne
  obtain ⟨z,hz,_⟩ := reaches_flat s hx
  have pc : IsPathConnected allowed := by
    refine ⟨z,flat_subset f hz,?_⟩
    intro y hy
    obtain ⟨w,hw,r⟩ := reaches_flat s hy
    obtain ⟨u,_,paths⟩ := flat_convex.isPathConnected ⟨z,hz⟩
    obtain ⟨γ,hγ⟩ := (paths hz).symm.trans (paths hw)
    have j : JoinedIn allowed z w := ⟨γ,fun t => flat_subset f (hγ t)⟩
    exact j.trans r.symm
  exact pc.isConnected.isPreconnected

#print axioms allowed_open
#print axioms connected
end Wedge.Witness
end

/-! Contract one actual tilted exit toward a flat face, with all
entrance data fixed. Only the sampled orientation is considered. -/
noncomputable section
namespace Wedge.AnalyticOptics.StageInput
open Wedge.Terminal
set_option maxHeartbeats 1500000

private theorem blend {x y r : ℝ} (hx : 0 < x) (hy : 0 < y)
    (hr : r ∈ Set.Icc (0:ℝ) 1) : 0 < (1-r)*x + r*y := by
  rcases eq_or_lt_of_le hr.1 with e | h
  · rw [← e]
    simpa using hx
  · exact add_pos_of_nonneg_of_pos (mul_nonneg (sub_nonneg.mpr hr.2) hx.le) (mul_pos h hy)

private theorem crossPositive {h p v : ℝ} (hh : 0 < h) (hp : 0 < p)
    (a : v < h*h) (b : v < p*p) : 0 < h*p-v := by
  apply sub_pos.mpr
  rcases le_total h p with le | le
  · exact a.trans_le (mul_le_mul_of_nonneg_left le hh.le)
  · exact b.trans_le (mul_le_mul_of_nonneg_right le hp.le)

private theorem normLower (a : StageInput) : 1 ≤ a.D := by
  unfold D dot
  nlinarith [sq_nonneg a.u.1, sq_nonneg a.u.2]

/-- From positive incidence and the transmitted discriminant the
outgoing axial component is positive on the plus-root branch. -/
private theorem axialPositive (a : StageInput) (hn : 1 < a.n)
    (ha : 0 < a.air) (hg : 0 < a.glass)
    (hp : 0 < a.P) (he : 0 < a.discr) : 0 < a.Z := by
  have positive : 0 < a.H := Real.sqrt_pos.mpr hg
  have hh : a.H*a.H = a.glass := by rw [← pow_two]; exact Real.sq_sqrt hg.le
  have ee : a.E*a.E = a.P*a.P - a.D*(a.n*a.n-1) := by
    rw [← pow_two]; exact Real.sq_sqrt he.le
  have epos : 0 < a.E := Real.sqrt_pos.mpr he
  have nn : 0 < a.n*a.n-1 := by nlinarith
  have ek : a.E ≤ a.P := by nlinarith only [ee, mul_pos a.Dpos nn, hp, epos]
  have bound : (a.P-a.E)*(a.P-a.E) ≤ a.D*(a.n*a.n-1) := by
    linarith only [ee, mul_nonneg epos.le (sub_nonneg.mpr ek)]
  have z : a.n*a.n-1 < a.H*a.H := by
    unfold air at ha
    rw [hh,glass]
    linarith only [ha]
  have high : a.D*(a.n*a.n-1) < (a.H*a.D)*(a.H*a.D) := by
    calc
      _ < a.D*(a.H*a.H) := mul_lt_mul_of_pos_left z a.Dpos
      _ ≤ a.D*(a.H*a.H)*a.D := le_mul_of_one_le_right
        (mul_nonneg a.Dpos.le (mul_self_nonneg a.H)) (normLower a)
      _ = _ := by ring
  unfold Z
  apply sub_pos.mpr
  apply (div_lt_iff₀ a.Dpos).mpr
  by_contra! neg
  exact (not_le_of_gt (lt_of_le_of_lt bound high))
    (mul_self_le_mul_self (mul_pos positive a.Dpos).le neg)

theorem flatStrict (p q : Plane) (n ell : ℝ) (hn : 1 < n) (hd : 0 < ell)
    (ha : 0 < 1 - dot q q) : (⟨p,q,(0,0),n,ell⟩ : StageInput).Strict := by
  let a : StageInput := ⟨p,q,(0,0),n,ell⟩
  have hg : 0 < a.glass := by
    change 0 < n*n-dot q q
    nlinarith
  have hh : a.H*a.H = a.glass := by rw [← pow_two]; exact Real.sq_sqrt hg.le
  have ep : a.P = a.H := by simp [P,a,dot]
  have hp : 0 < a.P := ep.symm ▸ (show 0 < a.H from Real.sqrt_pos.mpr hg)
  have ed : a.D = 1 := by simp [D,a,dot]
  have he : 0 < a.discr := by
    rw [discr,ep,ed,hh,glass]
    change 0 < n*n-dot q q-1*(n*n-1)
    linarith only [ha]
  have et : a.t = 0 := by simp [t,a,dot]
  refine ⟨lt_trans zero_lt_one hn,hd,ha,hg,hp,he,axialPositive a hn ha hg hp he,?_,?_⟩
  · change 0 < 3+a.t
    rw [et]
    norm_num
  · change 0 < ell-a.t
    simpa [et] using hd

/-- The entire closed slope segment stays strictly admissible. The
entrance state, wedge index and distance do not change. -/
theorem contract (a : StageInput) (h : a.Strict) (index : 1 < a.n)
    {r : ℝ} (hr : r ∈ Set.Icc (0:ℝ) 1) :
    ({a with u := (r*a.u.1, r*a.u.2)} : StageInput).Strict := by
  let b := {a with u := (r*a.u.1,r*a.u.2)}
  have linP : b.P = (1-r)*a.H + r*a.P := by
    change a.H - (r*a.u.1*a.q.1 + r*a.u.2*a.q.2) = _
    unfold P dot
    ring
  have bp : 0 < b.P := by rw [linP]; exact blend (a.Hpos h) h.entry hr
  have nn : 0 < a.n*a.n - 1 := by nlinarith only [index]
  have hlarge : a.n*a.n-1 < a.H*a.H := by
    rw [a.Hsquare h]
    have e := h.incident
    unfold air at e
    linarith only [e]
  have plarge : a.n*a.n-1 < a.P*a.P := by
    have e := h.transmitted
    unfold discr at e
    exact lt_of_le_of_lt (le_mul_of_one_le_left nn.le (normLower a)) (sub_pos.mp e)
  have cross := crossPositive (a.Hpos h) h.entry hlarge plarge
  have quad : b.D = 1 + r*r*(a.D-1) := by
    simp only [b,D,dot]
    ring
  have expand : b.discr = (1-r)^2 * a.air +
      2*r*(1-r)*(a.H*a.P-(a.n*a.n-1)) + r^2*a.discr := by
    have airEq : a.air = a.H*a.H - (a.n*a.n-1) := by
      rw [a.Hsquare h,air]
      ring
    rw [discr,linP,quad,airEq]
    change _ - _ * (a.n*a.n-1) = _ + r^2*a.discr
    rw [discr]
    ring
  have be : 0 < b.discr := by
    rw [expand]
    rcases eq_or_lt_of_le hr.1 with e | pos
    · rw [← e]; simpa using h.incident
    exact add_pos_of_nonneg_of_pos
      (add_nonneg (mul_nonneg (sq_nonneg _) h.incident.le)
        (mul_nonneg (mul_nonneg (mul_nonneg (by norm_num) pos.le)
          (sub_nonneg.mpr hr.2)) cross.le))
      (mul_pos (pow_pos pos _) h.transmitted)
  have linDen : b.den = (1-r)*1 + r*a.den := by
    change 1-(r*a.u.1*a.r.1+r*a.u.2*a.r.2) = _
    unfold den dot
    ring
  have bd : 0 < b.den := by rw [linDen]; exact blend zero_lt_one (a.denpos h) hr
  have height : b.t*b.den = r*(a.t*a.den) := by
    have ea : a.t*a.den = dot a.u (advance a.p 3 a.r) :=
      div_mul_cancel₀ _ (a.denpos h).ne'
    have eb : b.t*b.den = dot b.u (advance b.p 3 b.r) :=
      div_mul_cancel₀ _ bd.ne'
    rw [ea,eb]
    change dot (r*a.u.1,r*a.u.2) (advance a.p 3 a.r) = _
    unfold dot
    ring
  refine ⟨h.index,h.spacing,h.incident,h.inside,bp,be,
    axialPositive b index h.incident h.inside bp be,?_,?_⟩
  · change 0 < 3+b.t
    apply lt_of_mul_lt_mul_right _ bd.le
    rw [zero_mul]
    have eq : (3+b.t)*b.den = (1-r)*3+r*(a.innerLength*a.den) := by
      unfold innerLength
      linarith only [height,linDen]
    rw [eq]
    exact blend (by norm_num) (mul_pos h.interior (a.denpos h)) hr
  · change 0 < a.ell-b.t
    apply lt_of_mul_lt_mul_right _ bd.le
    rw [zero_mul]
    have eq : (a.ell-b.t)*b.den = (1-r)*a.ell+r*(a.outerLength*a.den) := by
      unfold outerLength
      linarith only [height,congrArg (fun w => a.ell*w) linDen]
    rw [eq]
    exact blend h.spacing (mul_pos h.exterior (a.denpos h)) hr

#print axioms flatStrict
#print axioms contract

end Wedge.AnalyticOptics.StageInput
end

/-! Reverse physical order is essential. Scaling the slope of the
current rotor changes its outgoing ray. All downstream plates are
already flat, and are checked using the new incoming ray. -/

noncomputable section
namespace Wedge.Witness
open Wedge.AnalyticOptics
set_option maxHeartbeats 1200000
set_option maxRecDepth 4000

def adjusted (v : Record.Native) (i : Fin 3) (r : ℝ) : Record.Native :=
  { v with rotor := fun j => ⟨(v.rotor j).speed,
      (if j = i then Real.arctan (r * Real.tan (v.rotor i).wedge) else (v.rotor j).wedge),
      (v.rotor j).phase, (v.rotor j).glass⟩ }

theorem unpack_shrink (x : Record.Parameters) (i : Fin 3) (r : ℝ) :
    Record.unpack (shrink x i r) = adjusted (Record.unpack x) i r := by
  have a : ∀ j i : Fin 3, Fin.castLE (by decide : 3 ≤ 18) j ≠ tilt i := by decide
  have b : ∀ j i : Fin 3, Fin.castLE (by decide : 3 ≤ 18) j + 6 ≠ tilt i := by decide
  have c : ∀ j i : Fin 3, Fin.castLE (by decide : 3 ≤ 18) j + 9 ≠ tilt i := by decide
  have d : ∀ i, (12:Fin 18) ≠ tilt i := by decide
  have e : ∀ i, (13:Fin 18) ≠ tilt i := by decide
  have f : ∀ i, (14:Fin 18) ≠ tilt i := by decide
  have g : ∀ i, (15:Fin 18) ≠ tilt i := by decide
  have h : ∀ i, (16:Fin 18) ≠ tilt i := by decide
  have k : ∀ i, (17:Fin 18) ≠ tilt i := by decide
  have lt : ∀ j i : Fin 3, (tilt j = tilt i ↔ j = i) := by decide
  have lw (j : Fin 3) : Fin.castLE (by decide : 3 ≤ 18) j + 3 = tilt j := rfl
  simp only [Record.unpack,shrink,adjusted,lw,Function.update_apply,lt,a,b,c,d,e,f,g,h,k,if_false]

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

theorem shrink_allowed {x : Record.Parameters} (hx : x ∈ allowed) (i : Fin 3)
    (flat : ∀ j : Fin 3, i < j → x (tilt j) = 0)
    {r : ℝ} (hr : r ∈ Set.Icc (0:ℝ) 1) : shrink x i r ∈ allowed := by
  change Record.Admissible (Record.clock20 17) (Record.unpack (shrink x i r)) ∧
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

theorem flat_allowed {x : Record.Parameters}
    (chart : Record.Chart (Record.unpack x))
    (index : ∀ i, 1 < ((Record.unpack x).rotor i).glass)
    (gap : 0 < (Record.unpack x).gap) (dist : 0 < (Record.unpack x).distance)
    (flat : ∀ i, x (tilt i) = 0) : x ∈ allowed := by
  refine ⟨⟨chart,?_⟩,index⟩
  intro k
  let t := Record.clock20 17 k
  let a := Record.snapshot (Record.unpack x) t
  have h₁ : a.one.Strict := plate _ (zeroFace x 0 (flat 0) t) (index 0) gap
    (airPositive (Record.unpack x))
  have h₂ : a.two.Strict := plate _ (zeroFace x 1 (flat 1) t) (index 1) gap (a.one.outgoing h₁)
  have h₃ : a.three.Strict := plate _ (zeroFace x 2 (flat 2) t) (index 2) dist (a.two.outgoing h₂)
  exact ⟨h₁,h₂,h₃⟩

#print axioms unpack_shrink
#print axioms shrink_allowed
#print axioms flat_allowed

end Wedge.Witness
end
