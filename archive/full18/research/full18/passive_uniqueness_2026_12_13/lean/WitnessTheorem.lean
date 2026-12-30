import NativeJacobian
import Mathlib.Analysis.Calculus.InverseFunctionTheorem.FDeriv
import Mathlib.Analysis.Calculus.InverseFunctionTheorem.ContDiff
import Mathlib.Analysis.Normed.Module.FiniteDimension
import PathVelocity
import SmoothPath
import InteriorPath
import WitnessBlocks
import NativePersistence
import Mathlib.Algebra.MvPolynomial.Funext
import Mathlib.Analysis.Complex.Basic

noncomputable section
open Filter Topology Matrix
namespace Wedge.NativeRank
open Wedge.AnalyticOptics Wedge.Witness
/-! Converting the 18-column minor into local uniqueness from nine
consecutive measured positions. This concerns a neighborhood of a
regular point, with no exclusion of a second distant solution. -/

set_option maxHeartbeats 1000000

def nine (x : Record.Parameters) : Record.Parameters :=
  fun i => output (Fin.castLE (by decide : 18 ≤ 34) i) x

variable {x : Record.Parameters}

theorem nine_analytic (hx : x ∈ Record.domain (Record.clock20 17)) :
    AnalyticAt ℝ nine x := by
  apply AnalyticAt.pi (f := fun (i : Fin 18) y => output (Fin.castLE (by decide : 18 ≤ 34) i) y)
  intro j
  let i := Fin.castLE (by decide : 18 ≤ 34) j
  have h := Record.snapshotAnalytic (Record.unpackAnalytic x) hx.chart (WitnessClock.tick (i.val/2))
  have strict : (Record.snapshot (Record.unpack x) (WitnessClock.tick (i.val/2))).Strict :=
    hx.strict ⟨i.val/2,by omega⟩
  have an := Scanner.screenAnalytic h strict
  change AnalyticAt ℝ (fun y => output i y) x
  by_cases e : axis i.val = true
  · simp only [output,e,if_true]
    exact analyticAt_snd.comp an
  · simp only [output,if_neg e]
    exact analyticAt_fst.comp an

theorem nine_trace {y z : Record.Parameters}
    (eq : Record.trace (Record.clock20 9) y = Record.trace (Record.clock20 9) z) :
    nine y = nine z := by
  funext j
  let i := Fin.castLE (by decide : 18 ≤ 34) j
  have ek := congrFun eq (⟨i.val/2,by dsimp [i]; omega⟩ : Fin 9)
  change (Record.snapshot (Record.unpack y) (WitnessClock.tick (i.val/2))).screen =
    (Record.snapshot (Record.unpack z) (WitnessClock.tick (i.val/2))).screen at ek
  change output i y = output i z
  simp only [output,ek]

theorem nine_D (hx : x ∈ Record.domain (Record.clock20 17)) (v : Record.Parameters) :
    fderiv ℝ nine x v = (firstRows 18 * jacobian x) *ᵥ v := by
  funext j
  have h := fderiv_apply (nine_analytic hx).differentiableAt j
  have e : fderiv ℝ nine x v j =
      fderiv ℝ (output (Fin.castLE (by decide : 18 ≤ 34) j)) x v :=
    (congrArg (fun f : Record.Parameters →L[ℝ] ℝ => f v) h).symm
  rw [e,← jacobian_apply]
  simp only [Matrix.mulVec,dotProduct,firstRows_apply (by decide : 18 ≤ 34)]

/-- Invertibility of a square certificate survives removal of its
right coordinate map. No inverse for that map needs to be supplied. -/
theorem nine_injective (hx : x ∈ Record.domain (Record.clock20 17))
    (C : Matrix (Fin 18) (Fin 18) ℝ)
    (inj : Function.Injective (firstRows 18 * jacobian x * C).mulVec) :
    Function.Injective (fderiv ℝ nine x) := by
  have det := (Matrix.isUnit_iff_isUnit_det _).mp (mulVec_injective_iff_isUnit.mp inj)
  rw [Matrix.det_mul,isUnit_iff_ne_zero] at det
  have nz : (firstRows 18 * jacobian x).det ≠ 0 := left_ne_zero_of_mul det
  have base := mulVec_injective_iff_isUnit.mpr
    ((Matrix.isUnit_iff_isUnit_det _).mpr (isUnit_iff_ne_zero.mpr nz))
  intro u v eq
  apply base
  rw [← nine_D hx,← nine_D hx]
  exact eq

/-- An actual local inverse in the 18 ordered scalar coordinates. -/
theorem nine_inverse (hx : x ∈ Record.domain (Record.clock20 17))
    (C : Matrix (Fin 18) (Fin 18) ℝ)
    (inj : Function.Injective (firstRows 18 * jacobian x * C).mulVec) :
    ∃ g : Record.Parameters → Record.Parameters, ∀ᶠ y in 𝓝 x, g (nine y) = y := by
  let L := (fderiv ℝ nine x).toLinearMap
  have one : Function.Injective L := nine_injective hx C inj
  have onto : Function.Surjective L := LinearMap.injective_iff_surjective.mp one
  let e := (LinearEquiv.ofBijective L ⟨one,onto⟩).toContinuousLinearEquiv
  have d : HasStrictFDerivAt nine (e : Record.Parameters →L[ℝ] Record.Parameters) x :=
    (nine_analytic hx).hasStrictFDerivAt
  exact ⟨_,d.eventually_left_inverse⟩

/-- The original, ordered nine-exposure record is injective on a
physical open neighborhood of the given point. -/
theorem local_nine (hx : x ∈ Record.domain (Record.clock20 17))
    (C : Matrix (Fin 18) (Fin 18) ℝ)
    (inj : Function.Injective (firstRows 18 * jacobian x * C).mulVec) :
    ∃ U : Set Record.Parameters, IsOpen U ∧ x ∈ U ∧
      U ⊆ Record.domain (Record.clock20 17) ∧ Set.InjOn (Record.trace (Record.clock20 9)) U := by
  obtain ⟨g,hg⟩ := nine_inverse hx C inj
  have domain := Record.chart17.1.mem_nhds hx
  have both : {y | g (nine y) = y} ∩ Record.domain (Record.clock20 17) ∈ 𝓝 x :=
    inter_mem hg domain
  obtain ⟨U,subset,op,mem⟩ := mem_nhds_iff.mp both
  refine ⟨U,op,mem,fun _ a => (subset a).2,?_⟩
  intro y hy z hz eq
  have a : g (nine y)=y := (subset hy).1
  have b : g (nine z)=z := (subset hz).1
  exact a.symm.trans ((congrArg g (nine_trace eq)).trans b)

#print axioms nine_analytic
#print axioms nine_trace
#print axioms nine_D
#print axioms nine_injective
#print axioms nine_inverse
#print axioms local_nine
end Wedge.NativeRank
end

/-! Native realization at the common physical witness.
Every rank and range assertion below refers to the Fréchet derivative
of the actual 17-exposure map on the full 18-dimensional chart.
-/
noncomputable section
open Filter Topology
namespace Wedge.Witness
open Wedge.AnalyticOptics Wedge.NativeRank
set_option maxHeartbeats 2500000
set_option maxRecDepth 5000

def center (t : ℝ) : Record.Parameters := packNative (centralPath t)
def curve (j : ℕ) (t s : ℝ) : Record.Parameters := packNative (nativePath j (t,s))

theorem center_start (j : ℕ) (t : ℝ) : curve j t 0 = center t := by
  rw [curve, pathZero, center]

theorem smooth_pack {w : ℝ → Record.Native} (h : SmoothNative w) :
    DifferentiableAt ℝ (fun s => packNative (w s)) 0 := by
  apply differentiableAt_pi.mpr
  intro i
  fin_cases i
  · exact (h.rot 0).speed
  · exact (h.rot 1).speed
  · exact (h.rot 2).speed
  · exact (h.rot 0).wedge
  · exact (h.rot 1).wedge
  · exact (h.rot 2).wedge
  · exact (h.rot 0).phase
  · exact (h.rot 1).phase
  · exact (h.rot 2).phase
  · exact (h.rot 0).glass
  · exact (h.rot 1).glass
  · exact (h.rot 2).glass
  · exact h.distance
  · exact h.gap
  · exact h.ax
  · exact h.ay
  · exact h.px
  · exact h.py

/-- The clock identity is exact at every admissible point. All fifteen
directions, including the three special phase columns, are realized at
one and the same hardware tuple. -/
theorem center_factors :
    ∀ᶠ t in 𝓝[>] (0:ℝ), center t ∈ Record.domain (Record.clock20 17) ∧
      Directions t (jacobian (center t)) ∧ Phases t (jacobian (center t)) := by
  have smooth : ∀ᶠ t in 𝓝[>] (0:ℝ), ∀ j : Fin 15,
      DifferentiableAt ℝ (curve j t) 0 :=
    Filter.eventually_all.mpr fun j => (smoothPath j.val).mono fun _ h => smooth_pack h
  filter_upwards [witnessAdmissible,smooth] with t ha hd
  have hx : center t ∈ Record.domain (Record.clock20 17) := by
    change Record.Admissible _ (Record.unpack (packNative (centralPath t)))
    rw [unpack_packNative]
    exact ha.1
  have hr : ∀ j : ℕ, j < 15 → Realizes t j (curve j t) := by
    intro j hj k
    filter_upwards [ha.2 ⟨j,hj⟩] with s hs
    rw [curve,unpack_packNative]
    exact hs.2 k.val
  refine ⟨hx,fun j hj => path_range hx (center_start j t) (hd ⟨j,hj⟩) (hr j hj),?_⟩
  apply phase_range (clock_law hx) (by positivity)
  intro j
  exact phase_column j hx (center_start _ _) (phaseVelocity t j) (hr _ (by omega))

theorem center_ranks :
    ∀ᶠ t in 𝓝[>] (0:ℝ), Interior (Record.unpack (center t)) ∧
      center t ∈ Record.domain (Record.clock20 17) ∧
      (jacobian (center t)).rank = 18 ∧ (Lifted (jacobian (center t))).rank = 33 := by
  have small : ∀ᶠ t in 𝓝 (0:ℝ), t < 1 := gt_mem_nhds zero_lt_one
  filter_upwards [center_factors,both_real,self_mem_nhdsWithin,
    small.filter_mono nhdsWithin_le_nhds]
    with t h m lo hi
  have inside : Interior (Record.unpack (center t)) := by
    rw [center,unpack_packNative]
    exact centerInterior lo hi
  exact ⟨inside,h.1,witness_ranks (clock_law h.1) h.2.1 h.2.2 m.1 m.2⟩

theorem exists_native_rank :
    ∃ x : Record.Parameters, Interior (Record.unpack x) ∧
      x ∈ Record.domain (Record.clock20 17) ∧
      (jacobian x).rank = 18 ∧ (Lifted (jacobian x)).rank = 33 := by
  obtain ⟨t,ht⟩ := center_ranks.exists
  exact ⟨center t,ht⟩

#print axioms center_factors
#print axioms center_ranks
#print axioms exists_native_rank
end Wedge.Witness
end

/-!
An open dense set of the strict native domain has both required ranks
and a local inverse from the first nine positions. All statements are
for exact data. They impose no bound on the number of distant solutions.
-/
noncomputable section
open Filter Topology
namespace Wedge.Witness
open Wedge.AnalyticOptics Wedge.NativeRank
set_option maxHeartbeats 1800000
set_option maxRecDepth 4000

theorem center_inside : ∀ᶠ t in 𝓝[>] (0:ℝ), center t ∈ allowed := by
  filter_upwards [center_ranks] with t h
  refine ⟨h.2.1,fun i => ?_⟩
  exact lt_trans (by norm_num : (1:ℝ) < 13/10) (h.1.indices i).1

theorem full_rank_locus (conn : IsPreconnected allowed) :
    IsOpen {x ∈ allowed | CorrectRanks x} ∧
    allowed ⊆ closure {x ∈ allowed | CorrectRanks x} :=
  generic_from_path allowed_open conn (fun _ h => h.1) center center_inside
    (center_ranks.mono fun _ h => h.2.2)

/-- Locally one-to-one on the original, untransformed positional record. -/
def LocallyNine (x : Record.Parameters) :=
  ∃ V : Set Record.Parameters, IsOpen V ∧ x ∈ V ∧
    V ⊆ Record.domain (Record.clock20 17) ∧ Set.InjOn (Record.trace (Record.clock20 9)) V

theorem local_at_witness :
    ∀ᶠ t in 𝓝[>] (0:ℝ), LocallyNine (center t) := by
  filter_upwards [center_factors,both_real] with t h m
  obtain ⟨C,eq⟩ := factor18 h.2.1 h.2.2
  exact local_nine h.1 C (eq ▸ m.2)

theorem local_on_chart (conn : IsPreconnected allowed) :
    ∃ G : Set Record.Parameters, IsOpen G ∧ G ⊆ allowed ∧ allowed ⊆ closure G ∧
      ∀ x ∈ G, CorrectRanks x ∧ LocallyNine x := by
  obtain ⟨t,ht,f,m⟩ := (center_inside.and (center_factors.and both_real)).exists
  obtain ⟨C,eq⟩ := factor18 f.2.1 f.2.2
  let M (x : Record.Parameters) := firstRows 18 * jacobian x * C
  let A := {x ∈ allowed | Function.Injective (M x).mulVec}
  let B := {x ∈ allowed | CorrectRanks x}
  have chart : allowed ⊆ PhysicalDomain := fun _ h => h.1
  obtain ⟨oa,da⟩ : IsOpen A ∧ allowed ⊆ closure A :=
    Persistence.generic_rank allowed_open conn M
      (square_analytic (M:=jacobian) (by decide) (jacobian_analytic chart) C)
      ⟨center t,ht,by rw [eq] at m; exact m.2⟩
  obtain ⟨ob,db⟩ : IsOpen B ∧ allowed ⊆ closure B := full_rank_locus conn
  refine ⟨A ∩ B, oa.inter ob,fun _ h => h.1.1,?_,?_⟩
  · have sub : A ⊆ closure (A ∩ B) := fun _ h => oa.inter_closure ⟨h,db h.1⟩
    exact da.trans (closure_minimal sub isClosed_closure)
  · intro x hx
    exact ⟨hx.2.2,local_nine hx.1.1.1 C hx.1.2⟩

#print axioms center_inside
#print axioms local_at_witness
#print axioms local_on_chart

end Wedge.Witness
end

namespace Wedge.Witness
open Wedge.AnalyticOptics Wedge.NativeRank

theorem allowed_connected : IsPreconnected allowed :=
  connected (fun {_} => flat_allowed) (fun {_} => shrink_allowed) (by obtain ⟨t,h⟩ := center_inside.exists; exact ⟨center t,h⟩)

/-- Rank statement for the signed, strict, above-air-index chart.
Both the witness and connectedness have been discharged. -/
theorem generic_ranks :
    IsOpen {x ∈ allowed | CorrectRanks x} ∧
      allowed ⊆ closure {x ∈ allowed | CorrectRanks x} :=
  full_rank_locus allowed_connected

/-- At a generic point of the exact 17-exposure chart the first
nine positions determine all eighteen coordinates locally. The
neighborhood may depend on the point. -/
theorem generic_local_nine :
    ∃ G : Set Record.Parameters, IsOpen G ∧ G ⊆ allowed ∧ allowed ⊆ closure G ∧
      ∀ x ∈ G, (jacobian x).rank = 18 ∧ (Lifted (jacobian x)).rank = 33 ∧
        ∃ V : Set Record.Parameters, IsOpen V ∧ x ∈ V ∧
          V ⊆ Record.domain (Record.clock20 17) ∧
          Set.InjOn (Record.trace (Record.clock20 9)) V := by
  obtain ⟨G,op,sub,dense,h⟩ := local_on_chart allowed_connected
  refine ⟨G,op,sub,dense,fun x hx => ?_⟩
  obtain ⟨⟨r,s⟩,localInv⟩ := h x hx
  exact ⟨r,s,localInv⟩

#print axioms allowed_connected
#print axioms generic_ranks
#print axioms generic_local_nine
end Wedge.Witness


/-! The physical observation graph has at least eighteen algebraically
independent coordinates. This uses the actual first nine positions. -/
noncomputable section
open Filter Topology
namespace Wedge.Witness
open Wedge.AnalyticOptics Wedge.NativeRank

theorem nine_interior :
    ∃ z ∈ allowed, Filter.map nine (𝓝 z) = 𝓝 (nine z) := by
  obtain ⟨t,ht,f,m⟩ := (center_inside.and (center_factors.and both_real)).exists
  obtain ⟨C,eq⟩ := factor18 f.2.1 f.2.2
  rw [eq] at m
  let L := (fderiv ℝ nine (center t)).toLinearMap
  have inj : Function.Injective L := nine_injective ht.1 C m.2
  have onto : Function.Surjective L := LinearMap.injective_iff_surjective.mp inj
  let e := (LinearEquiv.ofBijective L ⟨inj,onto⟩).toContinuousLinearEquiv
  have d : HasStrictFDerivAt nine (e : Record.Parameters →L[ℝ] Record.Parameters) (center t) :=
    (nine_analytic ht.1).hasStrictFDerivAt
  exact ⟨_,ht,d.map_nhds_eq_of_equiv⟩

theorem polynomial_analytic (p : MvPolynomial (Fin 18) ℝ) (z : Record.Parameters) :
    AnalyticAt ℝ (fun x => MvPolynomial.eval x p) z := by
  induction p using MvPolynomial.induction_on with
  | C a =>
    simp only [MvPolynomial.eval_C]
    exact analyticAt_const
  | add p q a b =>
    simp only [map_add]
    exact a.add b
  | mul_X p i a =>
    simp only [map_mul,MvPolynomial.eval_X]
    have v := (analyticAt_pi_iff (f := fun (j : Fin 18) (x : Record.Parameters) => x j)
      (e:=z) (𝕜:=ℝ)).mp analyticAt_id i
    exact a.mul v

/-- Even a relation on a nonempty open patch must vanish identically
as a polynomial on all eighteen freely varying scalar output slots. -/
theorem nine_independent (p : MvPolynomial (Fin 18) ℝ)
    {a : Record.Parameters} (ha : a ∈ allowed)
    (patch : ∀ᶠ x in 𝓝 a, MvPolynomial.eval (nine x) p = 0) : p = 0 := by
  have A : AnalyticOnNhd ℝ (fun x => MvPolynomial.eval (nine x) p) allowed :=
    fun x hx => (polynomial_analytic p (nine x)).comp (f:=nine) (nine_analytic hx.1)
  have eq : Set.EqOn (fun x => MvPolynomial.eval (nine x) p) (fun _ => 0) allowed :=
    A.eqOn_of_preconnected_of_eventuallyEq analyticOnNhd_const allowed_connected ha patch
  obtain ⟨z,hz,openMap⟩ := nine_interior
  have vanishes : ∀ᶠ y in 𝓝 (nine z), MvPolynomial.eval y p = 0 := by
    rw [← openMap, Filter.eventually_map]
    exact (allowed_open.eventually_mem hz).mono fun _ h => eq h
  have aa : AnalyticOnNhd ℝ (fun x => MvPolynomial.eval x p) Set.univ :=
    fun x _ => polynomial_analytic p x
  have allEq : Set.EqOn (fun x => MvPolynomial.eval x p) (fun _ => 0) Set.univ :=
    aa.eqOn_of_preconnected_of_eventuallyEq analyticOnNhd_const isPreconnected_univ
      (Set.mem_univ (nine z)) vanishes
  apply MvPolynomial.funext
  intro x
  rw [map_zero]
  exact allEq (Set.mem_univ x)

#print axioms nine_interior
#print axioms nine_independent
end Wedge.Witness
end

/-! Polynomial relations on the connected analytic chart. -/
noncomputable section
open Filter Topology
namespace Wedge.Witness
open Wedge.AnalyticOptics
variable {ι : Type}

def relations (f : Record.Parameters → ι → ℂ) : Ideal (MvPolynomial ι ℂ) where
  carrier := {p | ∀ x ∈ allowed, MvPolynomial.eval (f x) p = 0}
  zero_mem' := by intro x _; exact map_zero _
  add_mem' := by
    intro p q hp hq x hx
    rw [map_add, hp x hx, hq x hx, add_zero]
  smul_mem' := by
    intro a p hp x hx
    change MvPolynomial.eval (f x) (a*p) = 0
    rw [map_mul, hp x hx, mul_zero]

theorem relation_analytic (f : Record.Parameters → ι → ℂ)
    (ana : ∀ i, AnalyticOnNhd ℝ (fun x => f x i) allowed) (p : MvPolynomial ι ℂ) :
    AnalyticOnNhd ℝ (fun x => MvPolynomial.eval (f x) p) allowed := by
  apply MvPolynomial.induction_on p
  · intro a
    simp only [MvPolynomial.eval_C]
    exact analyticOnNhd_const
  · intro a b ha hb
    simp only [map_add]
    exact ha.add hb
  · intro a i ha
    simp only [map_mul,MvPolynomial.eval_X]
    exact ha.mul (ana i)

/-- A product vanishing on the whole chart has a factor vanishing
there. A nonzero value persists on a neighborhood and the analytic
identity theorem then propagates the other factor's zeros. -/
theorem analytic_relations_prime (f : Record.Parameters → ι → ℂ)
    (ana : ∀ i, AnalyticOnNhd ℝ (fun x => f x i) allowed) :
    (relations f).IsPrime := by
  constructor
  · intro e
    obtain ⟨t,ht⟩ := center_inside.exists
    have h : (1 : MvPolynomial ι ℂ) ∈ relations f := by rw [e]; exact Submodule.mem_top
    have z : MvPolynomial.eval (f (center t)) 1=0 := h (center t) ht
    exact one_ne_zero ((map_one (MvPolynomial.eval (f (center t)))).symm.trans z)
  · intro p q pq
    by_cases hp : p ∈ relations f
    · exact Or.inl hp
    right
    change ¬ ∀ x ∈ allowed, MvPolynomial.eval (f x) p=0 at hp
    obtain ⟨x,hx⟩ := not_forall.mp hp
    obtain ⟨inside,nz⟩ := Classical.not_imp.mp hx
    have near := (relation_analytic f ana p x inside).continuousAt.eventually_ne nz
    have germ : (fun z => MvPolynomial.eval (f z) q) =ᶠ[𝓝 x] (fun _ => (0:ℂ)) := by
      filter_upwards [near,allowed_open.mem_nhds inside] with z none hz
      have van : MvPolynomial.eval (f z) (p*q)=0 := pq z hz
      rw [map_mul] at van
      exact (mul_eq_zero.mp van).resolve_left none
    intro y hy
    exact (relation_analytic f ana q).eqOn_of_preconnected_of_eventuallyEq
      analyticOnNhd_const allowed_connected inside germ hy

#print axioms relation_analytic
#print axioms analytic_relations_prime
end Wedge.Witness
end

noncomputable section
namespace Wedge.Witness
open Wedge.AnalyticOptics Wedge.NativeRank

/-- Eleven circle coordinates, seven linear parameters and 34 scalar
observations. Frequencies are represented by the phase step per tick.
No bare angular variable is adjoined as a field generator. -/
inductive Slot where
  | turn (j : Fin 11) (sine : Bool)
  | linear (j : Fin 7)
  | spot (j : Fin 34)

def turnIndex (j : Fin 11) : Fin 18 :=
  if h : j.val < 9 then ⟨j.val,by omega⟩ else ⟨j.val+5,by omega⟩
def linearIndex (j : Fin 7) : Fin 18 :=
  if h : j.val < 5 then ⟨j.val+9,by omega⟩ else ⟨j.val+11,by omega⟩
def turnAngle (j : Fin 11) (x : Record.Parameters) :=
  (if j.val < 3 then 2*Real.pi/20 else 1) * x (turnIndex j)

def physicalGraph (x : Record.Parameters) : Slot → ℂ
  | .turn j b => if b then Real.sin (turnAngle j x) else (Real.cos (turnAngle j x) : ℝ)
  | .linear j => x (linearIndex j)
  | .spot j => output j x

theorem graph_prime : (relations physicalGraph).IsPrime := by
  apply analytic_relations_prime
  intro i x hx
  have coords := (analyticAt_pi_iff (f := fun (j : Fin 18) (x : Record.Parameters) => x j)
    (e:=x) (𝕜:=ℝ)).mp analyticAt_id
  have cast {f : Record.Parameters → ℝ} (d : AnalyticAt ℝ f x) :
      AnalyticAt ℝ (fun y => (f y : ℂ)) x :=
    (Complex.ofRealCLM.analyticAt (f x)).comp (f:=f) d
  cases i with
  | linear j => exact cast (coords (linearIndex j))
  | spot j => exact cast (output_analytic hx.1 j)
  | turn j b =>
    have d : AnalyticAt ℝ (turnAngle j) x := analyticAt_const.mul (coords (turnIndex j))
    cases b
    · exact cast (Real.analyticAt_cos.comp (f:=turnAngle j) d)
    · exact cast (Real.analyticAt_sin.comp (f:=turnAngle j) d)

#print axioms graph_prime
end Wedge.Witness
end
