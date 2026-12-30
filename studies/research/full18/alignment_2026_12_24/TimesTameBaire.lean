import TimesTameBound
import TimesTameSeparation

/-! A bad exposure time has a compact set of coincident pairs with
interior in projection, a uniform isolation bound, and a single
injective branch for the rival scanner. -/
noncomputable section
namespace Wedge.Tame
open Set Filter Topology TopologicalSpace Wedge.AnalyticOptics Wedge.AnalyticOptics.Record
open Wedge.Tenth Wedge.Arbitrary Wedge.Fold Wedge.GlobalReduction
set_option maxHeartbeats 2200000
set_option maxRecDepth 5000
variable {τ : Times} {P : Set Parameters}

def slice (P : Set Parameters) (τ : Times) (t : ℝ) (U : Set Parameters) (m n : ℕ) :=
  {p : Pair | p.2 ∈ U ∧ p.2 ∈ regular (flattened τ) (domain τ) ∧
    p.2 ∈ rivals P τ p.1 ∧ t ∈ matchAt p.1 p.2 ∧ p ∈ Guard t m n}

theorem slice_cover (prior : IsLocallyClosed P) (τ : Times) (t : ℝ)
    {U : Set Parameters} (op : IsOpen U) (m n : ℕ) :
    IsSigmaCompact (slice P τ t U m n) := by
  let lift (p : Pair) : Trials := (p.1,p.2,t)
  let D := lift ⁻¹' casesAt P τ ∩ Prod.snd ⁻¹' U ∩
    Prod.snd ⁻¹' regular (flattened τ) (domain τ) ∩ Guard t m n
  have cont : Continuous lift := continuous_fst.prodMk (continuous_snd.prodMk continuous_const)
  have lc : IsLocallyClosed D :=
    ((((localCases prior τ).preimage cont).inter
      (op.preimage continuous_snd).isLocallyClosed).inter
      ((regular_domain τ).preimage continuous_snd).isLocallyClosed).inter
      (guard_closed t m n).isLocallyClosed
  let f (p : Pair) := (trace τ p.1,posn p.1 t)
  let g (p : Pair) := (trace τ p.2,posn p.2 t)
  have e : slice P τ t U m n = {z | ∃ p ∈ D, f p = g p ∧ id p = z} := by
    ext z
    constructor
    · rintro ⟨zU,r,⟨hx,hy,d,dx,dy,same⟩,⟨vx,vy,v⟩,gd⟩
      exact ⟨z,⟨⟨⟨⟨hx,hy,d,dx,dy,vx,vy⟩,zU⟩,r⟩,gd⟩,Prod.ext same v,rfl⟩
    · rintro ⟨p,⟨⟨⟨⟨hx,hy,d,dx,dy,vx,vy⟩,zU⟩,r⟩,gd⟩,eq,rfl⟩
      exact ⟨zU,r,⟨hx,hy,d,dx,dy,congrArg Prod.fst eq⟩,⟨vx,vy,congrArg Prod.snd eq⟩,gd⟩
  rw [e]
  apply compactIncidence D lc f g _ _ id continuous_id
  · rintro p ⟨⟨⟨⟨_,_,_,dx,_,vx,_⟩,_⟩,_⟩,_⟩
    exact (((finiteChart τ).2 _ dx).continuousAt.comp (x:=p) (f:=Prod.fst) continuous_fst.continuousAt).prodMk
      ((localExposure.2 (p.1,t) vx).comp (f:=fun p : Pair => (p.1,t))
        (continuous_fst.prodMk continuous_const).continuousAt)
  · rintro p ⟨⟨⟨⟨_,_,_,_,dy,_,vy⟩,_⟩,_⟩,_⟩
    exact (((finiteChart τ).2 _ dy).continuousAt.comp (x:=p) (f:=Prod.snd) continuous_snd.continuousAt).prodMk
      ((localExposure.2 (p.2,t) vy).comp (f:=fun p : Pair => (p.2,t))
        (continuous_snd.prodMk continuous_const).continuousAt)

theorem patch (proof17 : GenericIdentification) (w : RankWitness τ)
    (prior : IsLocallyClosed P) (sub : P ⊆ unrestricted) {t : ℝ} (bad : t ∈ failures P τ) :
    ∃ U : Set Parameters, IsOpen U ∧ InjOn (flattened τ) U ∧
      ∃ m n : ℕ, ∃ K : Set Pair, IsCompact K ∧ K ⊆ slice P τ t U m n ∧
        (interior (Prod.fst '' K)).Nonempty := by
  obtain ⟨B,ct,_,base⟩ := exists_countable_basis Parameters
  let C := {U ∈ B | InjOn (flattened τ) U}
  have count : C.Countable := ct.mono fun _ h => h.1
  by_contra none
  have thin (U : Set Parameters) (hU : U ∈ C) (m n : ℕ) :
      IsMeagre (Prod.fst '' slice P τ t U m n) := by
    obtain ⟨K,compact,eq⟩ := slice_cover prior τ t (base.isOpen hU.1) m n
    have weak (i : ℕ) : IsMeagre (Prod.fst '' K i) := by
      apply small_closed ((compact i).image continuous_fst).isClosed
      apply eq_empty_iff_forall_notMem.mpr
      intro x hx
      exact none ⟨U,base.isOpen hU.1,hU.2,m,n,K i,compact i,
        (subset_iUnion K i).trans eq.subset,⟨x,hx⟩⟩
    rw [← eq,image_iUnion]
    exact isMeagre_iUnion weak
  have cover : IsMeagre (exceptions P τ t) := by
    have aux := isMeagre_biUnion count (fun U hu => isMeagre_iUnion fun m =>
      isMeagre_iUnion fun n => thin U hu m n)
    apply ((exceptional proof17 w).union aux).mono
    rintro x ⟨y,hy,mt⟩
    by_cases hx : suitable τ x
    · right
      obtain ⟨reg,empty⟩ := hx y ⟨sub hy.1,sub hy.2.1,hy.2.2⟩
      obtain ⟨m,n,gd⟩ := guard_exists mt empty
      have dy := hy.2.2.2.2.1
      obtain ⟨V,o,v,_,i⟩ := local_inverse (flatAnalytic τ y dy) reg
        ((finiteChart τ).1.mem_nhds dy)
      obtain ⟨U,b,u,s⟩ := base.exists_subset_of_mem_open v o
      exact mem_iUnion₂.mpr ⟨U,⟨b,i.mono s⟩,mem_iUnion.mpr ⟨m,mem_iUnion.mpr
        ⟨n,(x,y),⟨u,⟨dy,reg⟩,hy,mt,gd⟩,rfl⟩⟩⟩
    exact Or.inl hx
  exact (show (interior (exceptions P τ t)).Nonempty from bad).ne_empty (no_open cover)

#print axioms slice_cover
#print axioms patch
end Wedge.Tame
