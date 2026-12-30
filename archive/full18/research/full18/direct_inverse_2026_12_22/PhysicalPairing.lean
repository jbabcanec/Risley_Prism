import Transmission
import SnellBridge

/-! Signed pairing for all three actual columns of the optical system. -/
namespace PhaseScan
open Real
noncomputable section

structure Hardware (a b c : Glass) (x : BeamState) : Prop where
  ha : a.admissible
  hb : b.admissible
  hc : c.admissible
  hp : len x.p ≤ 7.4
  hx : len x.q ≤ 0.05
  gap : a.G=b.G
  lo : 0.5 ≤ a.G
  hi : a.G ≤ 15
  screen : 20 ≤ c.G

theorem physical_pairing {a b c : Glass} {x : BeamState} (h : Hardware a b c x)
    (t : Motor) :
    let y := a.trace x t.1
    let z := b.trace y t.2.1
    let P := a.startP x t.1
    let T := a.startT x.q t.1
    let P' := b.propP y t.2.1 P T
    let T' := b.propT y.q t.2.1 T
    let U := b.startP y t.2.1
    let V := b.startT y.q t.2.1
    0 < dp (c.propP z t.2.2 P' T') (c.propT z.q t.2.2 T') ∧
    0 < dp (c.propP z t.2.2 U V) (c.propT z.q t.2.2 V) ∧
    0 < dp (c.startP z t.2.2) (c.startT z.q t.2.2) := by
  intro y z P T P' T' U V
  obtain ⟨ha,hb,hc,hp,hx,gap,lo,hi,sc⟩ := h
  obtain ⟨ga,m₁,gb,m₂,gc,m₃⟩ := snell_prior ha hb hc hx t
  change len y.q ≤ 0.238 at m₁
  change len z.q ≤ 0.445 at m₂
  change Guarded b y.q t.2.1 at gb
  change Guarded c z.q t.2.2 at gc
  change len (c.out z.q t.2.2) ≤ 0.6935 at m₃
  obtain ⟨⟨_,_,e₁⟩,_,⟨l₂,u₂,e₂⟩,_,⟨l₃,u₃,e₃⟩⟩ :=
    physical_signed_lengths ha hb hc hp hx gap lo hi t
  have h₁ := (ray_in_bounds ha (x := x) hx (Z := 0.998) (by norm_num) (by norm_num)).1
  obtain ⟨h₂,H₂,_⟩ := ray_in_bounds hb (x := y) m₁ (Z := 0.971) (by norm_num) (by norm_num)
  obtain ⟨h₃,H₃,_⟩ := ray_in_bounds hc (x := z) m₂ (Z := 0.895) (by norm_num) (by norm_num)
  have z₁ := (ray_out_bounds (x := x) ga m₁ (Z := 0.971) (by norm_num) (by norm_num)).1
  obtain ⟨z₂,Z₂,_⟩ := ray_out_bounds (x := y) gb m₂ (Z := 0.895) (by norm_num) (by norm_num)
  obtain ⟨z₃,Z₃,_⟩ := ray_out_bounds (x := z) gc m₃ (Z := 0.720) (by norm_num) (by norm_num)
  have s₁ : 0.893 ≤ √(a.disc x.q t.1) :=
    le_trans (by norm_num) (snell_angular_floor ha ga m₁ z₁)
  have s₂ : 0.750 ≤ √(b.disc y.q t.2.1) :=
    le_trans (by norm_num) (snell_angular_floor hb gb m₂ z₂)
  have s₃ : 0.494 ≤ √(c.disc z.q t.2.2) :=
    le_trans (by norm_num) (snell_angular_floor hc gc m₃ z₃)
  have g₂ := snell_gain_direct (x := y) (η := 0.974) gb m₁ (by norm_num) z₂
    (by norm_num) s₂ (by norm_num) (by norm_num)
  have g₃ := snell_gain_direct (x := z) (η := 0.817) gc m₂ (by norm_num) z₃
    (by norm_num) s₃ (by norm_num) (by norm_num)
  have d₂ : 0.5 ≤ b.G := lo.trans_eq gap
  have d₃ : 0.5 ≤ c.G := le_trans (by norm_num) sc
  have a₁ := (cv_source_bounds (x := x) ha ga lo).1 hx h₁ s₁ z₁ e₁
  have a₂ := (cv_source_bounds (x := y) hb gb d₂).2.1 m₁ h₂ s₂ z₂ e₂
  have a₃ := (cv_source_bounds (x := z) hc gc d₃).2.2 m₂ h₃ s₃ z₃ e₃ sc
  have hT := cv_signed_transfer (x := y) P T gb (by norm_num) h₂ H₂
    (snell_quadratic_budget m₁ (by norm_num)) (by norm_num) z₂ Z₂
    (snell_quadratic_budget m₂ (by norm_num)) l₂ u₂ d₂ g₂.1 g₂.2
  have hU := fun R W => cv_signed_transfer (x := z) R W gc (by norm_num) h₃ H₃
    (snell_quadratic_budget m₂ (by norm_num)) (by norm_num) z₃ Z₃
    (snell_quadratic_budget m₃ (by norm_num)) l₃ u₃ sc g₃.1 g₃.2
  refine ⟨(signed_pair_chain (sq_nonneg _) (sq_nonneg _) hT (hU P' T')).1 a₁,?_,a₃⟩
  have k := snell_last_transfer (sq_nonneg _) (hU U V)
  change -9.3 * len V ^ 2 < dp U V at a₂
  linarith only [a₂,k,sq_nonneg (len V)]

end
end PhaseScan

#print axioms PhaseScan.physical_pairing
