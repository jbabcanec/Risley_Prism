import NativePath

/-! All witness velocities start from a single native scanner.
The formulas use actual glass indices, distances, face inclinations
and speed conventions. -/
noncomputable section
open Real Filter Topology
namespace Wedge.Witness
open Wedge.Minor Wedge.GermJet Wedge.Jet Wedge.AnalyticOptics
set_option maxHeartbeats 1600000
set_option maxRecDepth 4000


/-- The central family written without formal velocities. The three
slope coefficients are exactly 1/((nᵢ-1)Lᵢ). -/
def centralPath (t : ℝ) : Record.Native where
  rotor i :=
    if i = 0 then ⟨WitnessClock.speed 0,arctan (t*(7/271)),0,4/3⟩
    else if i = 1 then ⟨WitnessClock.speed 1,arctan (t*(5/216)),0,7/5⟩
    else ⟨WitnessClock.speed 2,arctan (t*(1/50)),0,3/2⟩
  distance := 100
  gap := 6
  beam := (0,0)
  offset := (1,0)

private theorem lineZero (a b : ℚ) (t : ℝ) : ev (t,0) (line a b) = a := by
  change (a:ℝ) + (b:ℝ)*0 = a
  rw [mul_zero,add_zero]

private theorem evRecip {a : A} (p : 0 < ev 0 a) (v : T) :
    ev v (recip a) = (ev v a)⁻¹ := recip_val p v

private theorem middleRotor (i j : ℕ) (t : ℝ) (l n : A) :
    witnessRotor i j (t,0) l n =
      ⟨WitnessClock.speed i,arctan (t*ev (t,0) l),0,ev (t,0) n⟩ := by
  simp [witnessRotor,radial,lateral]

private theorem zeroDrift (d : Vec ℚ) (t : ℝ) :
    vec (ev (t,0)) (driftV d) = (0,0) := by
  simp only [vec,driftV,lineZero,Rat.cast_zero]

private theorem zeroLaunch (d : Vec ℚ) (t : ℝ) :
    launchAngles (driftV d) (t,0) = (0,0) := by
  simp [launchAngles,sourceQ,zeroDrift,scale]

private theorem originZero (j : ℕ) (t : ℝ) :
    vec (ev (t,0)) (family 0 j).origin = (1,0) := by
  have fx : vec (ev (t,0)) (fixed (family 0 j).b) = (1,0) := rfl
  rw [Column.origin,vec_sub,vec_add,fx,vec_scale,vec_scale]
  simp only [family,zeroDrift,scale,add,sub,mul_zero,add_zero,sub_zero]

theorem pathZero (j : ℕ) (t : ℝ) : nativePath j (t,0) = centralPath t := by
  let c := family 0 j
  have h : c.Regular := hardware 0 j
  have h1 : ev (t,0) c.n₁ = 4/3 := by norm_num [c,family,lineZero]
  have h2 : ev (t,0) c.n₂ = 7/5 := by norm_num [c,family,lineZero]
  have h3 : ev (t,0) c.n₃ = 3/2 := by norm_num [c,family,lineZero]
  have hg : ev (t,0) c.gap = 6 := by norm_num [c,family,lineZero]
  have hd : ev (t,0) c.dist = 100 := by norm_num [c,family,lineZero]
  have hs : ev (t,0) c.s = (7/5:ℝ)⁻¹ := by
    rw [Column.s,evRecip (lt_trans zero_lt_one h.n₂),h2]
  have ht : ev (t,0) c.t = (3/2:ℝ)⁻¹ := by
    rw [Column.t,evRecip (lt_trans zero_lt_one h.n₃),h3]
  have r₁ : ev (t,0) (c.l*c.i) = 7/271 := by
    have hl : 0 < ev 0 (c.n₁-1) := sub_pos.mpr h.n₁
    rw [map_mul,Column.l,evRecip hl,Column.i,evRecip (c.levers h).1,
      Column.L₁]
    norm_num [h1,hd,hg,hs,ht,map_ofNat]
  have r₂ : ev (t,0) (c.m*c.j) = 5/216 := by
    have hm : 0 < ev 0 (c.n₂-1) := sub_pos.mpr h.n₂
    rw [map_mul,Column.m,evRecip hm,Column.j,evRecip (c.levers h).2,
      Column.L₂]
    norm_num [h2,hd,hg,ht,map_ofNat]
  have r₃ : ev (t,0) (c.n*c.k) = 1/50 := by
    have hn : 0 < ev 0 (c.n₃-1) := sub_pos.mpr h.n₃
    rw [map_mul,Column.n,evRecip hn,Column.k,evRecip h.dist]
    norm_num [h3,hd]
  have x₀ : launchAngles c.x (t,0) = (0,0) := zeroLaunch _ _
  have b₀ : vec (ev (t,0)) c.origin = (1,0) := originZero j t
  unfold nativePath centralPath
  change Wedge.Readout.Native.mk
      (fun i => if i = 0 then witnessRotor 0 j (t,0) (c.l*c.i) c.n₁
        else if i = 1 then witnessRotor 1 j (t,0) (c.m*c.j) c.n₂
        else witnessRotor 2 j (t,0) (c.n*c.k) c.n₃)
      (ev (t,0) c.dist) (ev (t,0) c.gap) (launchAngles c.x (t,0))
      (vec (ev (t,0)) c.origin) = _
  simp only [middleRotor, h1,h2,h3,hg,hd,r₁,r₂,r₃,x₀,b₀]

theorem sourcePositive (x : Vec A) : ∀ᶠ v in 𝓝 (0:T), 0 < sourceRadicand x v := by
  have q : AnalyticAt ℝ (sourceQ x) 0 :=
    ((analytic eps).mul (analytic x.1)).prod ((analytic eps).mul (analytic x.2))
  have h : AnalyticAt ℝ (sourceRadicand x) 0 :=
    (analyticAt_const (v := (1:ℝ))).sub (dotAnalytic q q)
  have pos : 0 < sourceRadicand x 0 := by
    have h0 : ev 0 eps = 0 := rfl
    simp [sourceRadicand,sourceQ,dot,scale,h0]
  exact continuousAt_const.eventually_lt h.continuousAt pos

/-- One positive-root domain for the entire finite record.
Equality to the algebraic column realization holds at every natural
tick on this neighborhood, while the strict guards refer to the
m sampled exposures only. -/
theorem nativeNear (m j : ℕ) :
    ∀ᶠ v in 𝓝 (0:T), Record.Admissible (Record.clock20 m) (nativePath j v) ∧
      ∀ k : ℕ, Record.snapshot (nativePath j v) (WitnessClock.tick k) =
        (family k j).scanner v := by
  have r : ∀ᶠ v in 𝓝 (0:T), ∀ k : Fin m, ((family k.val j).scanner v).Strict :=
    Filter.eventually_all.mpr fun k => ((family k.val j).traceAnalytic (hardware k.val j)).2
  filter_upwards [sourcePositive (family 0 j).x,r] with v hv hr
  refine ⟨⟨pathPrincipal j v,?_⟩,fun k => pathSnapshot k j v hv⟩
  intro k
  change (Record.snapshot (nativePath j v) (WitnessClock.tick k.val)).Strict
  rw [pathSnapshot _ _ _ hv]
  exact hr k

theorem pathNear (m j : ℕ) :
    ∀ᶠ t in 𝓝[>] (0:ℝ), ∀ᶠ s in 𝓝 (0:ℝ),
      Record.Admissible (Record.clock20 m) (nativePath j (t,s)) ∧
      ∀ k : ℕ, Record.snapshot (nativePath j (t,s)) (WitnessClock.tick k) =
        (family k j).scanner (t,s) := by
  have r := nativeNear m j
  change ∀ᶠ v : T in 𝓝 ((0,0):T), _ at r
  rw [nhds_prod_eq] at r
  exact r.curry.filter_mono nhdsWithin_le_nhds

theorem centerAdmissible (m : ℕ) :
    ∀ᶠ t in 𝓝[>] (0:ℝ), Record.Admissible (Record.clock20 m) (centralPath t) := by
  filter_upwards [pathNear m 0] with t h
  rw [← pathZero 0]
  exact h.self_of_nhds.1

/-- A single neighborhood in the scale t works for the fifteen
directions. There is an open interval in each variation at that scale. -/
theorem witnessAdmissible :
    ∀ᶠ t in 𝓝[>] (0:ℝ), Record.Admissible (Record.clock20 17) (centralPath t) ∧
      ∀ j : Fin 15, ∀ᶠ s in 𝓝 (0:ℝ),
        Record.Admissible (Record.clock20 17) (nativePath j.val (t,s)) ∧
        ∀ k : ℕ, Record.snapshot (nativePath j.val (t,s)) (WitnessClock.tick k) =
          (family k j.val).scanner (t,s) :=
  (centerAdmissible 17).and (Filter.eventually_all.mpr (fun j => pathNear 17 j.val))

#print axioms pathZero
#print axioms nativeNear
#print axioms witnessAdmissible

end Wedge.Witness
end

