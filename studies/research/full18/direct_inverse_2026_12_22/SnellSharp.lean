import SharpExamples

/-!
An exact last-face Snell witness in the three-slot chart.
Two flat slots followed by a centered, axially illuminated tilted exit.
The domain coordinates (u,v) have length unit √2 joint turns.
-/
namespace PhaseScan
open Real Set Filter Topology
noncomputable section

def axialDisc : ℝ := (3/2)^2 - (1+(64/261)^2)*((3/2)^2-1)
def axialKick : ℝ := ((3/2)^2-1)/(3/2+√axialDisc)
def axialRadius : ℝ := (255/2)*(64/261)*axialKick/(3/2-axialKick)

theorem axial_snell :
    0 < axialDisc ∧ √axialDisc = 251/261 ∧ axialKick = 261/514 ∧
    3/2-axialKick = 255/257 ∧ (64/261)*axialKick = 32/257 ∧ axialRadius = 16 := by
  have hd : 0 < axialDisc := by norm_num [axialDisc]
  have hs : √axialDisc = 251/261 := by
    rw [← sq_eq_sq₀ (Real.sqrt_nonneg _) (by norm_num), Real.sq_sqrt hd.le]
    norm_num [axialDisc]
  exact ⟨hd,hs,by norm_num [axialKick,hs],by norm_num [axialKick,hs],
    by norm_num [axialKick,hs],by norm_num [axialRadius,axialKick,hs]⟩

def slotEmbed (β : ℝ) (p : ℝ × ℝ) : ℝ × ℝ × ℝ :=
  (p.1-β*p.2, √(2*(1-β^2))*p.2, p.1+β*p.2)

def slotDist (x y : ℝ × ℝ × ℝ) : ℝ :=
  √((y.1-x.1)^2+(y.2.1-x.2.1)^2+(y.2.2-x.2.2)^2)

def slotSpot (β : ℝ) (p : ℝ × ℝ) : ℂ :=
  axialRadius • turnSpot (slotEmbed β p).2.2

theorem slot_restriction (β : ℝ) (p : ℝ × ℝ) :
    slotSpot β p = (16:ℝ) • cylSpot β p := by
  unfold slotSpot
  rw [axial_snell.2.2.2.2.2]
  rfl

theorem slot_isometry {β : ℝ} (hb : 0 < β) (hb' : β < 1) (p q : ℝ × ℝ) :
    slotDist (slotEmbed β p) (slotEmbed β q) = √2*cylDist p q := by
  simp only [slotDist,slotEmbed,cylDist]
  rw [← Real.sqrt_mul (by norm_num : (0:ℝ) ≤ 2)]
  congr 1
  rw [← mul_sub (√(2*(1-β^2))), mul_pow, Real.sq_sqrt (by nlinarith)]
  ring

theorem slot_no_return {β h : ℝ} (hb : 0 < β) (hh : 2*β*h < 1)
    {p q : ℝ × ℝ} (hp : p ∈ cylStrip h) (hq : q ∈ cylStrip h) :
    (∃ i j k : ℤ, slotEmbed β q = slotEmbed β p + ((i:ℝ),(j:ℝ),(k:ℝ))) ↔
    q.2 = p.2 ∧ ∃ i : ℤ, q.1 = p.1 + i := by
  constructor
  · rintro ⟨i,j,k,he⟩
    have hx : q.1-β*q.2 = p.1-β*p.2 + i := congrArg Prod.fst he
    have hz : q.1+β*q.2 = p.1+β*p.2 + k := congrArg (fun x => x.2.2) he
    change p.2 ∈ Icc 0 h at hp
    change q.2 ∈ Icc 0 h at hq
    have hl : (-1:ℝ) < ((k-i:ℤ):ℝ) := by
      push_cast
      linarith [mul_nonneg hb.le hq.1,mul_le_mul_of_nonneg_left hp.2 hb.le]
    have hu : ((k-i:ℤ):ℝ) < 1 := by
      push_cast
      linarith [mul_nonneg hb.le hp.1,mul_le_mul_of_nonneg_left hq.2 hb.le]
    have l : -1 < k-i := by exact_mod_cast hl
    have u : k-i < 1 := by exact_mod_cast hu
    have heq : k = i := by omega
    rw [heq] at hz
    exact ⟨mul_left_cancel₀ hb.ne' (by linarith : β*q.2 = β*p.2),i,by linarith⟩
  · rintro ⟨he,i,hi⟩
    refine ⟨i,0,i,?_⟩
    simp [slotEmbed,he,hi]
    constructor <;> ring

theorem slot_distance (β : ℝ) (p q : ℝ × ℝ) :
    dist (slotSpot β p) (slotSpot β q) = 16 * dist (cylSpot β p) (cylSpot β q) := by
  rw [slot_restriction,slot_restriction,dist_eq_norm_sub,← smul_sub,norm_smul,
      Real.norm_eq_abs,abs_of_pos (by norm_num : (0:ℝ) < 16),dist_eq_norm_sub]

theorem slot_lip {β : ℝ} (hb : 0 < β) (hb' : β < 1) (p q : ℝ × ℝ) :
    dist (slotSpot β p) (slotSpot β q) ≤
      (16*cylLip β/√2) * slotDist (slotEmbed β p) (slotEmbed β q) := by
  rw [slot_distance,slot_isometry hb hb',← mul_assoc,
    div_mul_cancel₀ _ (by positivity : √(2:ℝ) ≠ 0),mul_assoc]
  exact mul_le_mul_of_nonneg_left (cyl_lipschitz β p q) (by norm_num)

private theorem slot_covers (β : ℝ) (S T : Set (ℝ × ℝ)) :
    slotSpot β '' S = slotSpot β '' T ↔ cylSpot β '' S = cylSpot β '' T := by
  let f : ℂ → ℂ := fun x => (16:ℝ) • x
  have hi : Function.Injective f := by
    intro x y he
    change (16:ℝ) • x = (16:ℝ) • y at he
    simpa only [← mul_smul, show (1/16:ℝ)*16 = 1 by norm_num, one_smul] using
      congrArg (fun z : ℂ => (1/16:ℝ) • z) he
  have he : slotSpot β = f ∘ cylSpot β := funext (slot_restriction β)
  rw [he,Set.image_comp,Set.image_comp]
  exact hi.image_injective.eq_iff

theorem slot_minimum {h β : ℝ} (hb : 0 < β) (hb' : β < 1) (hf : β ≤ h) :
    IsLeast {l : ℝ | ∃ p ∈ cylStrip h, ∃ q ∈ cylStrip h,
        slotSpot β '' segment ℝ p q = slotSpot β '' cylStrip h ∧
        l = slotDist (slotEmbed β p) (slotEmbed β q)}
      (√2*cylLength β) := by
  obtain ⟨⟨p,hp,q,hq,full,hl⟩,minimal⟩ := cyl_minimum hb hf
  constructor
  · exact ⟨p,hp,q,hq,(slot_covers _ _ _).mpr full,by rw [slot_isometry hb hb',hl]⟩
  · rintro _ ⟨u,hu,v,hv,cover,rfl⟩
    rw [slot_isometry hb hb']
    exact mul_le_mul_of_nonneg_left
      (minimal ⟨u,hu,v,hv,(slot_covers _ _ _).mp cover,rfl⟩) (by positivity)

def slotRatio (h β : ℝ) : ℝ :=
  dist (slotSpot β (0,0)) (slotSpot β (0,h)) /
    ((16*cylLip β/√2) * (√2*cylDiameter h) * (√(1-(cylLength β)^2)/cylLength β))

theorem slot_ratio (h β : ℝ) : slotRatio h β = cylRatio h β := by
  rw [slotRatio,cylRatio,slot_distance,← mul_assoc,div_mul_cancel₀ _ (by positivity : √(2:ℝ) ≠ 0),
    mul_assoc 16, mul_assoc 16, mul_div_mul_left _ _ (by norm_num : (16:ℝ) ≠ 0)]

theorem slot_near {h K r₀ : ℝ} (hh : 0 < h) (hK : K < h/cylDiameter h)
    (hr : r₀ < 1) :
    ∃ β : ℝ, 0 < β ∧ β ≤ h ∧ β < 1 ∧ 2*β*h < 1 ∧ r₀ < cylLength β ∧
      cylLength β < 1 ∧ K < slotRatio h β := by
  have h₁ := (cyl_ratio_limit hh).eventually (Ioi_mem_nhds hK)
  have h₂ := (tendsto_nhdsWithin_iff.mp cyl_length_limit).1.eventually (Ioi_mem_nhds hr)
  obtain ⟨β,hb,hbh,hb1,hb2,h₁',h₂'⟩ := (show ∀ᶠ β in 𝓝[>] (0:ℝ), 0 < β ∧ β ≤ h ∧ β < 1 ∧ 2*β*h < 1 ∧
      K < cylRatio h β ∧ r₀ < cylLength β from by
    filter_upwards [self_mem_nhdsWithin,mem_nhdsWithin_of_mem_nhds (Iio_mem_nhds hh),
      mem_nhdsWithin_of_mem_nhds (Iio_mem_nhds zero_lt_one),
      mem_nhdsWithin_of_mem_nhds (Iio_mem_nhds (show 0 < 1/(2*h) by positivity)),
      h₁,h₂] with β hb hbh hb1 hb2 h₁' h₂'
    exact ⟨hb,le_of_lt (show β < h from hbh),hb1,by
      linarith [(lt_div_iff₀ (by positivity : 0 < 2*h)).mp (show β < 1/(2*h) from hb2)],h₁',h₂'⟩).exists
  exact ⟨β,hb,hbh,hb1,hb2,h₂',(cyl_deficit hb).2.1,by rw [slot_ratio]; exact h₁'⟩

theorem slot_fixed {c K r₀ : ℝ} (hc : 1/2 < c) (hr : r₀ < 1)
    (hK : K < √(1-1/(4*c^2))) :
    ∃ h β : ℝ, 0 < h ∧ cylDiameter h = c ∧ 0 < β ∧ β ≤ h ∧ β < 1 ∧ 2*β*h < 1 ∧
      r₀ < cylLength β ∧ cylLength β < 1 ∧ K < slotRatio h β := by
  obtain ⟨h,_,hh,hd,_⟩ := cyl_fixed_sharp hc hr hK
  have hc0 : 0 < c := by linarith
  have sq : h^2+1/4 = c^2 := by
    rw [← hd, cylDiameter,Real.sq_sqrt (by positivity)]
  have he : √(1-1/(4*c^2)) = h/cylDiameter h := by
    rw [hd,← sq_eq_sq₀ (Real.sqrt_nonneg _) (by positivity),
      Real.sq_sqrt (sub_nonneg.mpr (by rw [div_le_iff₀ (by positivity)]; nlinarith)),div_pow]
    field_simp
    nlinarith
  rw [he] at hK
  obtain ⟨β,hβ⟩ := slot_near hh hK hr
  exact ⟨h,β,hh,hd,hβ⟩

end
end PhaseScan

#print axioms PhaseScan.axial_snell
#print axioms PhaseScan.slot_restriction
#print axioms PhaseScan.slot_isometry
#print axioms PhaseScan.slot_no_return
#print axioms PhaseScan.slot_distance
#print axioms PhaseScan.slot_lip
#print axioms PhaseScan.slot_minimum
#print axioms PhaseScan.slot_ratio
#print axioms PhaseScan.slot_near
#print axioms PhaseScan.slot_fixed
