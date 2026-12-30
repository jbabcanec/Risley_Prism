import MinimumCount
import OvalSupport
import OvalBounds
import SingularBounds
import Mathlib.Analysis.Calculus.Deriv.Slope

/-!
A continuous-trajectory certificate from finite witnesses. The optical
enclosure for a whole time cell is a hypothesis. The proof tolerates
target-coordinate rounding, repeated visits and arbitrary witness indices.
The combined minimum theorem uses the one-active supporting-line property
as an explicit optical hypothesis, and applies the spectral theorem in
SingularBounds.lean to the same centered coordinates and tolerance.
-/

namespace PhaseScan

abbrev Spot := ℝ × ℝ

def Within (x y : Spot) (r : ℝ) : Prop :=
  (x.1-y.1)^2 + (x.2-y.2)^2 ≤ r^2

private theorem within_symm {a b : Spot} {r : ℝ} (h : Within a b r) : Within b a r := by
  unfold Within at *
  nlinarith only [h]

private theorem within_add {a b c : Spot} {r s : ℝ} (hr : 0 ≤ r) (hs : 0 ≤ s)
    (h : Within a b r) (g : Within b c s) : Within a c (r+s) := by
  unfold Within at *
  let u := a.1-b.1
  let v := a.2-b.2
  let x := b.1-c.1
  let y := b.2-c.2
  have h₁ : u^2+v^2 ≤ r^2 := h
  have h₂ : x^2+y^2 ≤ s^2 := g
  have hp : (u*x+v*y)^2 ≤ (r*s)^2 := by
    rw [mul_pow]
    apply le_trans _ (mul_le_mul h₁ h₂ (add_nonneg (sq_nonneg _) (sq_nonneg _)) (sq_nonneg _))
    nlinarith only [sq_nonneg (u*y-v*x)]
  have hdot : u*x+v*y ≤ r*s := by
    by_contra! bad
    have pos := mul_nonneg hr hs
    have hlt := mul_pos (sub_pos.mpr bad) (show 0 < u*x+v*y+r*s by linarith)
    nlinarith only [hlt,hp]
  dsimp [u,v,x,y] at hdot
  nlinarith only [h,g,hdot]

private theorem within_mono {a b : Spot} {r s : ℝ} (hr : 0 ≤ r)
    (hrs : r ≤ s) (h : Within a b r) : Within a b s := by
  exact le_trans h (pow_le_pow_left₀ hr hrs 2)

variable {m n : ℕ} {T P : Type*}

/-- A two-sided bound includes all intervening beam spots. -/
def ScanCovers (target : Fin m → Spot) (trace : T → Spot) (e : ℝ) : Prop :=
  (∀ i, ∃ t, Within (target i) (trace t) e) ∧
  (∀ t, ∃ i, Within (trace t) (target i) e)

/-- Each cell has a real visit. The cell map can group repeated knots.
For target to trace and trace to target the assignments can differ. -/
structure ScanCells (target : Fin m → Spot) (trace : T → Spot) (n : ℕ) (e : ℝ) where
  pixel : Fin m → Spot
  rep : Fin n → Spot
  owner : T → Fin n
  visit : Fin n → T
  atVisit : ∀ j, owner (visit j) = j
  forward : Fin m → Fin n
  backward : Fin n → Fin m
  rounding : ℝ
  pad : ℝ
  ahead : ℝ
  back : ℝ
  hround : 0 ≤ rounding
  hpad : 0 ≤ pad
  hahead : 0 ≤ ahead
  hback : 0 ≤ back
  pointBox : ∀ i, Within (target i) (pixel i) rounding
  cellBox : ∀ t, Within (trace t) (rep (owner t)) pad
  toCell : ∀ i, Within (pixel i) (rep (forward i)) ahead
  toPixel : ∀ j, Within (rep j) (pixel (backward j)) back
  forwardBudget : rounding + ahead + pad ≤ e
  backwardBudget : pad + back + rounding ≤ e

theorem cell_scan_covers {target : Fin m → Spot} {trace : T → Spot} {e : ℝ}
    (w : ScanCells target trace n e) : ScanCovers target trace e := by
  constructor
  · intro i
    refine ⟨w.visit (w.forward i),?_⟩
    have r := w.cellBox (w.visit (w.forward i))
    rw [w.atVisit] at r
    have a := within_add w.hround w.hahead (w.pointBox i) (w.toCell i)
    have b := within_add (add_nonneg w.hround w.hahead) w.hpad a (within_symm r)
    exact within_mono (add_nonneg (add_nonneg w.hround w.hahead) w.hpad) w.forwardBudget b
  · intro t
    refine ⟨w.backward (w.owner t),?_⟩
    have a := within_add w.hpad w.hback (w.cellBox t) (w.toPixel (w.owner t))
    have b := within_add (add_nonneg w.hpad w.hback) w.hround a
      (within_symm (w.pointBox (w.backward (w.owner t))))
    exact within_mono (add_nonneg (add_nonneg w.hpad w.hback) w.hround) w.backwardBudget b

/-- Existence of a supporting line at every point of the trajectory.
One-active Snell convexity is an input to this theorem. -/
def SupportedTrace (trace : T → Spot) : Prop :=
  ∀ t, ∃ u v : ℝ, u^2+v^2 = 1 ∧
    ∀ s, (trace s).1*u+(trace s).2*v ≤ (trace t).1*u+(trace t).2*v

structure SpectralCertificate (z : Fin m → Spot) (e : ℝ) where
  weight : Fin m → ℝ
  a : ℝ
  b : ℝ
  c : ℝ
  L : ℝ
  d : ℝ
  R : ℝ
  hw : ∀ i, 0 ≤ weight i
  sumOne : ∑ i, weight i = 1
  centerX : ∑ i, weight i * (z i).1 = 0
  centerY : ∑ i, weight i * (z i).2 = 0
  xx : ∑ i, weight i * (z i).1^2 = a
  xy : ∑ i, weight i * ((z i).1 * (z i).2) = b
  yy : ∑ i, weight i * (z i).2^2 = c
  Rpos : 0 ≤ R
  upper : (a-c)^2 + 4*b^2 ≤ R^2
  test : L*(d+2*e) < (a+c-R)/2
  Lpos : 0 ≤ L
  dpos : 0 ≤ d
  epos : 0 ≤ e
  outer : ∀ i, (z i).1^2+(z i).2^2 ≤ L^2
  inner : ∃ i, (z i).1^2+(z i).2^2 ≤ d^2

theorem spectral_no_support {z : Fin m → Spot} {trace : T → Spot} {e : ℝ}
    (sc : SpectralCertificate z e) (support : SupportedTrace trace) :
    ¬ScanCovers z trace e := by
  intro fit
  let image : ℝ → ℝ → Prop := fun p q => ∃ t, trace t = (p,q)
  have supporting : ∀ p q, image p q → ∃ u v : ℝ, u^2+v^2=1 ∧
      ∀ s t, image s t → s*u+t*v ≤ p*u+q*v := by
    rintro p q ⟨i,h⟩
    obtain ⟨u,v,unit,hline⟩ := support i
    refine ⟨u,v,unit,?_⟩
    rintro s t ⟨j,g⟩
    simpa only [h,g] using hline j
  apply svd_support_exclusion sc.weight sc.hw sc.sumOne (fun i => (z i).1)
    (fun i => (z i).2) sc.centerX sc.centerY sc.xx sc.xy sc.yy sc.Rpos sc.upper
    sc.test sc.Lpos sc.dpos sc.epos sc.outer sc.inner image supporting
  intro i
  obtain ⟨t,ht⟩ := fit.1 i
  exact ⟨(trace t).1,(trace t).2,⟨t,rfl⟩,ht⟩

/-- The same target and tolerance are used in the spectral exclusion
and the cell witness. Neither branch supplies assumptions to the other. -/
theorem spectral_minimum_two {z : Fin m → Spot} {e : ℝ} (M : ScannerModel P)
    (trace : P → T → Spot) (p : P)
    (fit : ∀ q, M.admissible q → (M.error q ≤ e ↔ ScanCovers z (trace q) e))
    (oval : ∀ q, M.admissible q → M.count q = 1 → SupportedTrace (trace q))
    (admissible : M.admissible p) (two : M.count p = 2)
    (sc : SpectralCertificate z e) (w : ScanCells z (trace p) n e) :
    CountResult M e e (some p) := by
  apply count_certificate_iff.mpr
  refine ⟨⟨admissible,(fit p admissible).mpr (cell_scan_covers w)⟩,?_⟩
  rintro ⟨q,⟨hq,herr⟩,hcount⟩
  have hmin := (M.limits q hq).1
  have one : M.count q = 1 := by omega
  exact spectral_no_support sc (oval q hq one) ((fit q hq).mp herr)

/-! The two controls share a lift in units of phase ticks. Let N be ticks
per turn, t be time in common turns, and σ = ±1 select the offset sign.
The smooth lift z must be nonexpanding in tick coordinates. -/

def UnitTick (z : ℝ → ℝ) : Prop := ∀ x y, |z x - z y| ≤ |x - y|

noncomputable def driveTurn (z : ℝ → ℝ) (N base σ t : ℝ) :=
  t + base + σ * z (N*t) / (5*N)

variable {z : ℝ → ℝ} {N base σ s t : ℝ}

theorem drive_delta (hN : 0 < N) (hz : UnitTick z) (hs : |σ| = 1) :
    |(driveTurn z N base σ t - driveTurn z N base σ s) - (t-s)| ≤
      (1/5 : ℝ)*|t-s| := by
  have h : |z (N*t)-z (N*s)| ≤ N*|t-s| := by
    simpa only [← mul_sub,abs_mul,abs_of_pos hN] using hz (N*t) (N*s)
  have eq : driveTurn z N base σ t - driveTurn z N base σ s - (t-s) =
      σ * (z (N*t)-z (N*s)) / (5*N) := by unfold driveTurn; ring
  rw [eq,abs_div,abs_mul,hs,one_mul,abs_of_pos (show 0 < 5*N by linarith)]
  apply (div_le_iff₀ (show 0 < 5*N by linarith)).mpr
  linarith only [h]

theorem drive_speed_envelope (hN : 0 < N) (hz : UnitTick z) (hs : |σ| = 1)
    (ne : t ≠ s) :
    4/5 ≤ slope (driveTurn z N base σ) s t ∧
      slope (driveTurn z N base σ) s t ≤ 6/5 := by
  have h := drive_delta (base := base) (s := s) (t := t) hN hz hs
  have nz := sub_ne_zero.mpr ne
  have bound : |slope (driveTurn z N base σ) s t - 1| ≤ 1/5 := by
    rw [slope_def_field,div_sub_one nz,abs_div]
    exact (div_le_iff₀ (abs_pos.mpr nz)).mpr h
  rw [abs_le] at bound
  constructor <;> linarith

theorem drive_instantaneous_speed (hN : 0 < N) (hz : UnitTick z) (hs : |σ| = 1)
    {v : ℝ} (dv : HasDerivAt (driveTurn z N base σ) v s) :
    4/5 ≤ v ∧ v ≤ 6/5 := by
  have hlim := hasDerivAt_iff_tendsto_slope.mp dv
  have he : ∀ᶠ t in nhdsWithin s {s}ᶜ, t ≠ s := self_mem_nhdsWithin
  exact ⟨ge_of_tendsto hlim (he.mono fun _ h => (drive_speed_envelope hN hz hs h).1),
    le_of_tendsto hlim (he.mono fun _ h => (drive_speed_envelope hN hz hs h).2)⟩

theorem drive_winding {D : ℝ} (per : ∀ x, z (x+N*D) = z x) :
    driveTurn z N base σ (t+D) - driveTurn z N base σ t = D := by
  unfold driveTurn
  rw [mul_add,per]
  ring

/-- At most 1/64 tick of smoothing plus half a tick to a nearest visit.
An interval tracer can use this radius around the raw offset sample. -/
theorem drive_cell_offset {g : ℝ → ℝ} {j : ℝ}
    (hN : 0 < N) (hg : UnitTick g) (hs : |σ| = 1)
    (smooth : ∀ x, |z x - g x| ≤ 1/64)
    (near : |N*t-j| ≤ 1/2) :
    |driveTurn z N base σ t - (t + base + σ*g j/(5*N))| ≤ 33/(64*5*N) := by
  have h : |z (N*t) - g j| ≤ 33/64 := by
    refine (abs_sub_le _ (g (N*t)) _).trans ?_
    linarith only [smooth (N*t),(hg (N*t) j).trans near]
  have eq : driveTurn z N base σ t - (t + base + σ*g j/(5*N)) =
      σ * (z (N*t)-g j) / (5*N) := by unfold driveTurn; ring
  rw [eq,abs_div,abs_mul,hs,one_mul,abs_of_pos (show 0 < 5*N by linarith),
    mul_assoc (64:ℝ),← div_div (33:ℝ) 64 (5*N)]
  exact div_le_div_of_nonneg_right h (show 0 ≤ 5*N by linarith)

/-- The averaging kernel is positive and of mass one, with support at
most 1/64 tick from the anchor. Only its action on differences is needed. -/
structure TickAverage where
  avg : (ℝ → ℝ) → ℝ
  constant : ∀ v, avg (fun _ => v) = v
  compare : ∀ f g d, UnitTick f → UnitTick g → (∀ x : ℝ, |x| ≤ 1/64 → f x ≤ g x + d) →
    avg f ≤ avg g + d

noncomputable def smoothTick (A : TickAverage) (g : ℝ → ℝ) (x : ℝ) :=
  A.avg fun u => g (x-u)

theorem smooth_tick_bounds (A : TickAverage) {g : ℝ → ℝ} (hg : UnitTick g) :
    UnitTick (smoothTick A g) ∧ ∀ x, |smoothTick A g x - g x| ≤ 1/64 := by
  have bound : ∀ f h d, UnitTick f → UnitTick h → (∀ x : ℝ, |x| ≤ 1/64 → |f x - h x| ≤ d) →
      |A.avg f - A.avg h| ≤ d := by
    intro f h d hf hv hh
    have hi := A.compare f h d hf hv (fun x hx => by linarith only [(abs_le.mp (hh x hx)).2])
    have lo := A.compare h f d hv hf (fun x hx => by linarith only [(abs_le.mp (hh x hx)).1])
    rw [abs_le]
    constructor <;> linarith only [hi,lo]
  have sh : ∀ x, UnitTick (fun u => g (x-u)) := by
    intro x u v
    refine (hg (x-u) (x-v)).trans ?_
    rw [show x-u-(x-v) = -(u-v) by ring,abs_neg]
  constructor
  · intro x y
    apply bound _ _ _ (sh x) (sh y)
    intro u _
    simpa only [sub_sub_sub_cancel_right] using hg (x-u) (y-u)
  · intro x
    have h := bound (fun u => g (x-u)) (fun _ => g x) (1/64) (sh x)
      (by intro u v; simpa only [sub_self,abs_zero] using abs_nonneg (u-v))
      (fun u hu => by
        refine (hg (x-u) x).trans ?_
        rw [show x-u-x = -u by ring,abs_neg]
        exact hu)
    rw [A.constant] at h
    exact h

theorem smooth_tick_period (A : TickAverage) {g : ℝ → ℝ} {D : ℝ}
    (hg : ∀ x, g (x+D) = g x) : ∀ x, smoothTick A g (x+D) = smoothTick A g x := by
  intro x
  unfold smoothTick
  congr 1
  funext u
  rw [show x+D-u = x-u+D by ring,hg]

/-- Interpolate a bi-infinite lift of the periodic offset table. -/
noncomputable def tickLine (a : ℤ → ℝ) (x : ℝ) :=
  a ⌊x⌋ + (x-↑⌊x⌋) * (a (⌊x⌋+1)-a ⌊x⌋)

theorem tickLine_knots (a : ℤ → ℝ) (j : ℤ) : tickLine a j = a j := by
  simp [tickLine]

theorem tickLine_period {a : ℤ → ℝ} {D : ℤ} (per : ∀ j, a (j+D) = a j) :
    ∀ x, tickLine a (x+D) = tickLine a x := by
  intro x
  simp only [tickLine,Int.floor_add_intCast,Int.cast_add,per,sub_add_eq_sub_sub]
  rw [show ⌊x⌋ + D + 1 = ⌊x⌋ + 1 + D by omega,per]
  ring

private theorem tick_knots_sum {a : ℤ → ℝ} (step : ∀ i, |a (i+1) - a i| ≤ 1)
    {i j : ℤ} (ij : i ≤ j) : |a j - a i| ≤ (j:ℝ) - i := by
  have h : ∀ n : ℕ, |a (i+n) - a i| ≤ (n:ℝ) := by
    intro n
    induction n with
    | zero => simp
    | succ n ih =>
      rw [Nat.cast_succ,Nat.cast_succ,← add_assoc]
      refine (abs_sub_le _ (a (i+n)) _).trans ?_
      linarith only [step (i+n),ih]
  have g := h (j-i).toNat
  rw [Int.toNat_of_nonneg (sub_nonneg.mpr ij),add_sub_cancel] at g
  have cast : ((j-i).toNat : ℝ) = (j:ℝ)-i := by
    rw [← Int.cast_sub]
    exact_mod_cast Int.toNat_of_nonneg (sub_nonneg.mpr ij)
  rw [cast] at g
  exact g

private theorem tickLine_le {a : ℤ → ℝ} (step : ∀ i, |a (i+1) - a i| ≤ 1)
    {x y : ℝ} (hle : x ≤ y) : |tickLine a y - tickLine a x| ≤ y-x := by
  rcases (Int.floor_mono hle).eq_or_lt with eq|lt
  · unfold tickLine
    rw [← eq,show a ⌊x⌋ + (y-↑⌊x⌋)*(a (⌊x⌋+1)-a ⌊x⌋) -
        (a ⌊x⌋ + (x-↑⌊x⌋)*(a (⌊x⌋+1)-a ⌊x⌋)) =
        (y-x)*(a (⌊x⌋+1)-a ⌊x⌋) by ring,abs_mul,abs_of_nonneg (sub_nonneg.mpr hle)]
    exact mul_le_of_le_one_right (sub_nonneg.mpr hle) (step _)
  · have h₁ : |tickLine a y-a ⌊y⌋| ≤ y-↑⌊y⌋ := by
      rw [tickLine,add_sub_cancel_left,abs_mul,abs_of_nonneg (sub_nonneg.mpr (Int.floor_le _))]
      exact mul_le_of_le_one_right (sub_nonneg.mpr (Int.floor_le _)) (step _)
    have h₂ : |a (⌊x⌋+1)-tickLine a x| ≤ ↑⌊x⌋+1-x := by
      have hpos := (sub_pos.mpr (Int.lt_floor_add_one x)).le
      rw [show a (⌊x⌋+1)-tickLine a x =
         (↑⌊x⌋+1-x)*(a (⌊x⌋+1)-a ⌊x⌋) by unfold tickLine; ring,
         abs_mul,abs_of_nonneg hpos]
      exact mul_le_of_le_one_right hpos (step _)
    have h₃ := tick_knots_sum step (show ⌊x⌋+1 ≤ ⌊y⌋ by omega)
    rw [Int.cast_add,Int.cast_one] at h₃
    linarith only [h₁,h₂,h₃,abs_sub_le (tickLine a y) (a ⌊y⌋) (tickLine a x),
      abs_sub_le (a ⌊y⌋) (a (⌊x⌋+1)) (tickLine a x)]

theorem tickLine_nonexpanding {a : ℤ → ℝ} (step : ∀ i, |a (i+1) - a i| ≤ 1) :
    UnitTick (tickLine a) := by
  intro x y
  rcases le_total y x with xy|yx
  · rw [abs_of_nonneg (sub_nonneg.mpr xy)]
    exact tickLine_le step xy
  · rw [abs_sub_comm,abs_sub_comm x y,abs_of_nonneg (sub_nonneg.mpr yx)]
    exact tickLine_le step yx


theorem oval_minimum_two {z : Fin m → Spot} {e : ℝ} (M : ScannerModel P)
    (trace : P → T → Spot) (p : P)
    (fit : ∀ q, M.admissible q → (M.error q ≤ e ↔ ScanCovers z (trace q) e))
    (oval : ∀ q, M.admissible q → M.count q = 1 → OvalData (trace q))
    (admissible : M.admissible p) (two : M.count p = 2)
    (sc : SpectralCertificate z e) (w : ScanCells z (trace p) n e) :
    CountResult M e e (some p) :=
  spectral_minimum_two M trace p fit
    (fun q h h1 => oval_supported (oval q h h1)) admissible two sc w

/-- The table condition suffices for the interval speed, instantaneous
speed wherever differentiable, and the offset radius used by enclose. -/
theorem tick_program {a : ℤ → ℝ} (step : ∀ i, |a (i+1)-a i| ≤ 1)
    (A : TickAverage) (hN : 0 < N) (hs : |σ| = 1) (base : ℝ) :
    let f := driveTurn (smoothTick A (tickLine a)) N base σ
    (∀ s t, t ≠ s → 4/5 ≤ slope f s t ∧ slope f s t ≤ 6/5) ∧
    (∀ s v, HasDerivAt f v s → 4/5 ≤ v ∧ v ≤ 6/5) ∧
    (∀ t (j : ℤ), |N*t-j| ≤ 1/2 → |f t-(t+base+σ*a j/(5*N))| ≤ 33/(64*5*N)) := by
  have line := tickLine_nonexpanding step
  have hz := smooth_tick_bounds A line
  refine ⟨fun _ _ ne => drive_speed_envelope hN hz.1 hs ne,
    fun _ _ dv => drive_instantaneous_speed hN hz.1 hs dv,?_⟩
  intro t j nearest
  have h := drive_cell_offset (base := base) hN line hs hz.2 nearest
  rw [tickLine_knots] at h
  exact h


/-- Final certificate using only the one-active normalized scalar
profiles and derivative estimates, without assuming a supporting line. -/
theorem gains_minimum_two {z : Fin m → Spot} {e : ℝ} (M : ScannerModel P)
    (trace : P → T → Spot) (p : P)
    (fit : ∀ q, M.admissible q → (M.error q ≤ e ↔ ScanCovers z (trace q) e))
    (gains : ∀ q, M.admissible q → M.count q = 1 → OvalGains (trace q))
    (admissible : M.admissible p) (two : M.count p = 2)
    (sc : SpectralCertificate z e) (w : ScanCells z (trace p) n e) :
    CountResult M e e (some p) :=
  oval_minimum_two M trace p fit
    (fun q h h1 => (gains q h h1).data) admissible two sc w

end PhaseScan

#print axioms PhaseScan.cell_scan_covers
#print axioms PhaseScan.spectral_no_support
#print axioms PhaseScan.spectral_minimum_two
#print axioms PhaseScan.drive_delta
#print axioms PhaseScan.drive_speed_envelope
#print axioms PhaseScan.drive_instantaneous_speed
#print axioms PhaseScan.drive_winding
#print axioms PhaseScan.drive_cell_offset
#print axioms PhaseScan.smooth_tick_bounds
#print axioms PhaseScan.smooth_tick_period
#print axioms PhaseScan.tickLine_knots
#print axioms PhaseScan.tickLine_period
#print axioms PhaseScan.tickLine_nonexpanding
#print axioms PhaseScan.oval_minimum_two
#print axioms PhaseScan.tick_program
#print axioms PhaseScan.gains_minimum_two
