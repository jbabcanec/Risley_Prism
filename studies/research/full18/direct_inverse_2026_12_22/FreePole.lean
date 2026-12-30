import Mathlib.Analysis.Complex.Basic
import Mathlib.Analysis.Calculus.LocalExtr.Rolle
import Mathlib.Algebra.Polynomial.Roots
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity

/-!
The free-last plane. We use complex coordinates in the real transverse plane.
At a complex rotor the two coordinates v⁺, v⁻ are independent. We encode a
projective direction with v⁻ ≠ 0 by v⁺/v⁻. The final contradiction uses
real projections at three angles, including opposite positions.
-/
namespace PhaseScan
open Set
noncomputable section

/-- The on-shell pole test in coordinates along and perpendicular to the
incident momentum. Relative rotor components are u, i v. The two equations
distinguish incidence zero and kick equal to h. We choose v positive. -/
def lastPoleTest (n r s h u v : ℝ) : Prop :=
  0 < s ∧ 0 < h ∧ 0 < u ∧ 0 < v ∧ h^2 + s^2 = n^2 ∧ u^2-v^2 = r^2 ∧
    (h-s*u = 0 ∨ (1+r^2)*h^2 - 2*(h-s*u)*h + n^2-1 = 0)

/-- The ratio v⁺/v⁻ of q+h·rotor in the e-frame is positive at both
choices of pole. The input bound s+rh<1 makes the second pole real in
these relative coordinates. -/
theorem last_pole_geometry {n r s h u v : ℝ} (hp : lastPoleTest n r s h u v) :
    0 < h*v ∧ h*v < s+h*u ∧
    ((s*(s+h*u) = n^2 ∧
        (s+h*u)^2-(h*v)^2 = (2+r^2)*n^2-(1+r^2)*s^2) ∨
     (2*s*(s+h*u) = 1-r^2*n^2+(1+r^2)*s^2 ∧
        (s+h*u)^2-(h*v)^2 = 1)) := by
  obtain ⟨hs,hh,hu,hv,he,hrot,hcase⟩ := hp
  have h1 : (s+h*u)^2-(h*v)^2 = s^2+2*s*h*u+h^2*r^2 := by
    rw [← hrot]; ring
  have h2 : 0 < h*v := mul_pos hh hv
  refine ⟨h2, ?_, ?_⟩
  · have hvu : v ≤ u := by nlinarith [sq_nonneg r]
    nlinarith
  · rcases hcase with hcase | hcase
    · left
      constructor
      · nlinarith [congrArg (fun z : ℝ => z*h) hcase]
      · rw [h1, ← he]
        nlinarith [congrArg (fun z : ℝ => z*h) hcase]
    · right
      constructor
      · rw [← he]
        nlinarith
      · nlinarith

/-- Both choices of positive relative coordinates exist under the prior
margins, with strictly positive imaginary coefficient v. -/
theorem last_poles_exist {n r s h : ℝ} (hs : 0 < s) (hr : 0 < r)
    (hsr : s+r*h < 1) (hi : r*s < h) (he : h^2+s^2 = n^2) :
    (∃ u v, lastPoleTest n r s h u v ∧ h-s*u = 0) ∧
    (∃ u v, lastPoleTest n r s h u v ∧
      (1+r^2)*h^2 - 2*(h-s*u)*h + n^2-1 = 0) := by
  have hh : 0 < h := (mul_pos hr hs).trans hi
  have root (u : ℝ) (hu : r < u) :
      ∃ v : ℝ, 0 < v ∧ u^2-v^2 = r^2 := by
    have h0 : 0 < u^2-r^2 := by nlinarith
    exact ⟨√(u^2-r^2), Real.sqrt_pos.mpr h0, by rw [Real.sq_sqrt h0.le]; ring⟩
  constructor
  · have hu := (lt_div_iff₀ hs).mpr hi
    obtain ⟨v,hv,hv'⟩ := root (h/s) hu
    have hu' : h-s*(h/s) = 0 := by field_simp; ring
    exact ⟨h/s,v,⟨hs,hh,hr.trans hu,hv,he,hv',Or.inl hu'⟩,hu'⟩
  · let u := (1-s^2-r^2*h^2)/(2*h*s)
    have hu : r < u := by
      apply (lt_div_iff₀ (by positivity : 0 < 2*h*s)).mpr
      nlinarith [sq_lt_sq' (by linarith [mul_pos hr hh] : -1 < s+r*h) hsr]
    obtain ⟨v,hv,hv'⟩ := root u hu
    have hu' : (1+r^2)*h^2 - 2*(h-s*u)*h + n^2-1 = 0 := by
      rw [← he]
      unfold u
      field_simp
      ring
    exact ⟨u,v,⟨hs,hh,hr.trans hu,hv,he,hv',Or.inr hu'⟩,hu'⟩

/-- At incidence zero the screen numerator can vanish only for the
exceptional entrance p = -3W. Here x and y are the real components of c. -/
theorem last_pole_numerator {h s u v x y d : ℝ} (hh : 0 < h) (hv : 0 < v)
    (hi : h-s*u = 0)
    (hn : (u:ℂ)*(x:ℂ) + Complex.I*(v:ℂ)*(y:ℂ) = (d:ℂ)) :
    x = d*s/h ∧ y = 0 := by
  have hre := congrArg Complex.re hn
  have him := congrArg Complex.im hn
  simp at hre him
  refine ⟨(eq_div_iff hh.ne').mpr ?_, him.resolve_left hv.ne'⟩
  rw [← hre, show h = s*u by linarith]
  ring

/-- The two polynomial tests for t = |q|² from the norm R of a
projective direction. -/
def lastRadii (n r R : ℝ) : Set ℝ :=
  {t | (1+R)^2*t*((2+r^2)*n^2-(1+r^2)*t) = 4*R*(n^2)^2 ∨
       (1+R)^2*t = R*(1-r^2*n^2+(1+r^2)*t)^2}

open Polynomial in
private theorem quadratic_finite (a b c : ℝ) (ha : a ≠ 0) :
    {x : ℝ | a*x^2 + b*x + c = 0}.Finite := by
  let P : Polynomial ℝ := C a*X^2 + C b*X + C c
  have hc : P.coeff 2 = a := by simp [P]
  have hn : P ≠ 0 := by
    intro h
    rw [h, coeff_zero] at hc
    exact ha hc.symm
  apply (finite_setOfPred_isRoot hn).subset
  intro x hx
  change a*x^2 + b*x + c = 0 at hx
  change P.eval x = 0
  simpa [P] using hx

theorem last_radii_finite (n r : ℝ) {R : ℝ} (hR : 0 < R) :
    (lastRadii n r R).Finite := by
  have h₁ := quadratic_finite (-(1+R)^2*(1+r^2)) ((1+R)^2*(2+r^2)*n^2)
    (-4*R*(n^2)^2) (mul_ne_zero (neg_ne_zero.mpr (by positivity)) (by positivity))
  have h₂ := quadratic_finite (R*(1+r^2)^2)
    (2*R*(1-r^2*n^2)*(1+r^2)-(1+R)^2) (R*(1-r^2*n^2)^2) (by positivity)
  apply (h₁.union h₂).subset
  rintro t (ht | ht)
  · left
    simp only [mem_ofPred_eq]
    nlinarith
  · right
    simp only [mem_ofPred_eq]
    nlinarith

private theorem last_radius_of_ratio {n r s h u v R : ℝ} (hp : lastPoleTest n r s h u v)
    (he : R*(s+h*u+h*v) = s+h*u-h*v) : s^2 ∈ lastRadii n r R := by
  let a := s+h*u
  let b := h*v
  have hx : R*(a+b) = a-b := he
  have hcomb : (1+R)^2*(a^2-b^2) = 4*R*a^2 := by
    have ha : (1+R)*(a+b) = 2*a := by linarith
    have hb : a^2-b^2 = R*(a+b)^2 := by
      rw [pow_two (a+b), ← mul_assoc, hx]
      ring
    rw [hb]
    calc
      _ = R*((1+R)*(a+b))^2 := by ring
      _ = _ := by rw [ha]; ring
  rcases (last_pole_geometry hp).2.2 with ⟨h₁,h₂⟩ | ⟨h₁,h₂⟩
  · left
    rw [← h₂, ← h₁]
    change (1+R)^2*s^2*(a^2-b^2) = 4*R*(s*a)^2
    nlinarith [congrArg (fun z => s^2*z) hcomb]
  · right
    rw [← h₁]
    change a^2-b^2 = 1 at h₂
    rw [h₂] at hcomb
    change (1+R)^2*s^2 = R*(2*s*a)^2
    nlinarith [congrArg (fun z => s^2*z) hcomb]

/-- Algebraic pole directions admitted by D. The unit e is the direction
of the real incident momentum and the last equation clears the denominator
of the ratio v⁺/v⁻. -/
def lastMomenta (n r : ℝ) (D : Set ℂ) : Set ℂ :=
  {q | q = 0 ∨ ∃ (z : ℂ), z ∈ D ∧ ∃ (s h u v : ℝ) (e : ℂ),
    lastPoleTest n r s h u v ∧ ‖e‖ = 1 ∧ q = (s:ℂ)*e ∧
    z*((s+h*u+h*v:ℝ):ℂ) = e^2*((s+h*u-h*v:ℝ):ℂ)}

private theorem last_fiber_finite (n r : ℝ) (z : ℂ) :
    {q : ℂ | ∃ t ∈ lastRadii n r ‖z‖, 0 < ‖z‖ ∧
      q^2 = (t:ℂ)*z / (‖z‖:ℂ)}.Finite := by
  by_cases hz : 0 < ‖z‖
  · have hf (t : ℝ) : {q : ℂ | q^2 = (t:ℂ)*z / (‖z‖:ℂ)}.Finite := by
      let P : Polynomial ℂ := Polynomial.X^2 - Polynomial.C ((t:ℂ)*z / (‖z‖:ℂ))
      have hc : P.coeff 2 = 1 := by simp [P, Polynomial.coeff_X_pow]
      have hn : P ≠ 0 := by
        intro h
        simp [h] at hc
      apply (Polynomial.finite_setOfPred_isRoot hn).subset
      intro x hx
      change x^2 = (t:ℂ)*z / (‖z‖:ℂ) at hx
      change P.eval x = 0
      simp [P, hx]
    apply ((last_radii_finite n r hz).biUnion (t := fun t =>
      {q : ℂ | q^2 = (t:ℂ)*z / (‖z‖:ℂ)}) (fun t _ => hf t)).subset
    rintro q ⟨t,ht,_,he⟩
    exact mem_biUnion ht he
  · simp [hz]

theorem last_momenta_finite (n r : ℝ) {D : Set ℂ} (hd : D.Finite) :
    (lastMomenta n r D).Finite := by
  have hf := hd.biUnion (t := fun z => {q : ℂ | ∃ t ∈ lastRadii n r ‖z‖,
    0 < ‖z‖ ∧ q^2 = (t:ℂ)*z / (‖z‖:ℂ)}) (fun z _ => last_fiber_finite n r z)
  apply (hf.insert 0).subset
  rintro q (rfl | ⟨z,hz,s,h,u,v,e,hp,he,rfl,hz'⟩)
  · exact Or.inl rfl
  have hg := last_pole_geometry hp
  have hplus : 0 < s+h*u+h*v := by linarith [hg.1,hg.2.1]
  have hminus : 0 < s+h*u-h*v := sub_pos.mpr hg.2.1
  have hR := congrArg (fun z : ℂ => ‖z‖) hz'
  simp only [norm_mul, norm_pow, he, one_pow, one_mul, Complex.norm_of_nonneg hplus.le,
    Complex.norm_of_nonneg hminus.le] at hR
  have hR' : 0 < ‖z‖ := pos_of_mul_pos_left (hR.trans_gt hminus) hplus.le
  have hzc : (‖z‖:ℂ) ≠ 0 := by exact_mod_cast hR'.ne'
  have heq : z = e^2 * (‖z‖:ℂ) := by
    rw [← hR, Complex.ofReal_mul, ← mul_assoc] at hz'
    exact mul_right_cancel₀ (show ((s+h*u+h*v:ℝ):ℂ) ≠ 0 by exact_mod_cast hplus.ne') hz'
  right
  refine mem_biUnion hz ⟨s^2,last_radius_of_ratio hp hR,hR',?_⟩
  rw [eq_div_iff hzc, Complex.ofReal_pow]
  conv_rhs => rw [heq]
  ring

private theorem last_scalar_constant {f : ℝ → ℝ} (hc : Continuous f)
    (hf : (range f).Finite) (u v : ℝ) : f u = f v := by
  rcases lt_trichotomy (f u) (f v) with h | h | h
  · exact ((Icc_infinite h) (hf.subset (intermediate_value_univ u v hc))).elim
  · exact h
  · exact ((Icc_infinite h) (hf.subset (intermediate_value_univ v u hc))).elim

theorem last_momentum_constant {n r : ℝ} {D : Set ℂ} (hd : D.Finite)
    {q : ℝ → ℂ} (hq : Continuous q) (hp : ∀ x, q x ∈ lastMomenta n r D)
    (u v : ℝ) : q u = q v := by
  have hf : (range q).Finite :=
    (last_momenta_finite n r hd).subset (range_subset_iff.mpr hp)
  apply Complex.ext
  · exact last_scalar_constant (Complex.continuous_re.comp hq)
      (by rw [Set.range_comp]; exact hf.image _) u v
  · exact last_scalar_constant (Complex.continuous_im.comp hq)
      (by rw [Set.range_comp]; exact hf.image _) u v

/-- A last-rotor loop cannot be everywhere parallel to the transported
position derivative when that derivative pairs positively with a fixed v.
Use Rolle's theorem on the scalar projection of the screen along v. -/
theorem last_position_rolle {a b : ℝ} (hab : a < b)
    (x y p t : ℝ → ℝ) (u v : ℝ)
    (hc : ContinuousOn (fun z => u*x z+v*y z) (Icc a b))
    (hper : x a = x b ∧ y a = y b)
    (hd : ∀ z ∈ Ioo a b, HasDerivAt (fun w => u*x w+v*y w) (u*p z+v*t z) z)
    (hn : ∀ z ∈ Ioo a b, p z ≠ 0 ∨ t z ≠ 0)
    (hl : ∀ z ∈ Ioo a b, ∃ c d : ℝ, 0 < u*c+v*d ∧ p z*d = t z*c) :
    False := by
  obtain ⟨z,hz,he⟩ := exists_hasDerivAt_eq_zero
    (f' := fun z => u*p z+v*t z) hab hc (by rw [hper.1,hper.2]) hd
  obtain ⟨c,d,hpos,hpar⟩ := hl z hz
  have hx : p z*(u*c+v*d) = 0 := by
    nlinarith [congrArg (fun w => c*w) he, congrArg (fun w => v*w) hpar]
  have hy : t z*(u*c+v*d) = 0 := by
    nlinarith [congrArg (fun w => d*w) he, congrArg (fun w => u*w) hpar]
  exact (hn z hz).elim
    (fun h => mul_ne_zero h hpos.ne' hx) (fun h => mul_ne_zero h hpos.ne' hy)

/-- Three first-face positions suffice for the final contradiction.
Take the x-axis perpendicular to q₀ with p₀ₓ≤0. Write the second direction
at first angle zero as (u,v). The momentum projections at 0, π/2 and
3π/2 use independent positive kick magnitudes. The two position equations
at 0 and π/2 are the projected flights. A and B can be arbitrary signed air
transfer coefficients. No assumption on the launch's other component. -/
theorem last_pair_impossible {q p p₀ p₁ u v b c c' c'' G r r' z h D L L' A B : ℝ}
    (hu : u^2+v^2 = 1) (hb : 0 < b) (hb' : b ≤ 238/1000)
    (hc : 0 < c) (hc' : 0 < c') (hc'' : 0 < c'')
    (hq₀ : q = b+c*u) (hq₁ : q = -c'*v) (hq₂ : q = c''*v)
    (hp₀ : p₀ ≤ 0) (hG : 0 < G) (hG' : G ≤ 15)
    (hr : 0 < r) (hr' : r ≤ 325/1000)
    (hs : 0 < r') (hs' : r' ≤ 325/1000) (hz : 971/1000 ≤ z)
    (hh : 0 < h) (hd : 0 < D)
    (hL : L = 3+r*p₀)
    (hp₁ : p₁ = p₀ + (3+G-L)*b/z)
    (hL' : L'*D = 3+r'*u*p₁)
    (hp : p = p₁ + L'*b/h + A*q)
    (hp' : p = p₀ + B*q) : False := by
  have hv : v = 0 := by
    have h0 : (c'+c'')*v = 0 := by linarith
    exact (mul_eq_zero.mp h0).resolve_left (by positivity)
  have hq : q = 0 := by rw [hq₁,hv,mul_zero]
  have hneg : u < 0 := by
    by_contra! hn
    nlinarith
  have hu' : u = -1 := by
    have h1 : u^2 = 1^2 := by rw [hv] at hu; nlinarith
    rcases sq_eq_sq_iff_eq_or_eq_neg.mp h1 with h1 | h1 <;> linarith
  have hz' : 0 < z := by linarith
  have hflight : 0 < 3+G-L := by nlinarith
  have hinc : p₀ < p₁ := by
    rw [hp₁]
    exact lt_add_of_pos_right _ (by positivity)
  have hub : p₁ < 4 := by
    have hscale : 0 < z-r*b := by nlinarith
    have hgap : G*b < 4*z := by nlinarith
    rw [hp₁, ← lt_sub_iff_add_lt', div_lt_iff₀ hz']
    rw [hL]
    nlinarith [mul_nonpos_of_nonpos_of_nonneg hp₀ hscale.le]
  have hpos : 0 < L' := by
    apply pos_of_mul_pos_left _ hd.le
    rw [hL',hu']
    nlinarith
  rw [hq, mul_zero, add_zero] at hp hp'
  linarith [div_pos (mul_pos hpos hb) hh]

/-- Homogenize a fixed screen relation in the two complex coordinates. -/
def lastCleared (A : Finset (ℕ × ℕ)) (a : ℕ × ℕ → ℂ) (k : ℕ) (x y d : ℂ) : ℂ :=
  ∑ p ∈ A, a p * x^p.1 * y^p.2 * d^(k-(p.1+p.2))

open Polynomial in
/-- A common exact polynomial relation has only finitely many possible pole
directions in the chart y ≠ 0. Here k is the actual total degree. -/
theorem last_finite_directions (A : Finset (ℕ × ℕ)) (a : ℕ × ℕ → ℂ) (k : ℕ)
    (hle : ∀ p ∈ A, p.1+p.2 ≤ k)
    (htop : ∃ p ∈ A, p.1+p.2 = k ∧ a p ≠ 0) :
    ∃ D : Set ℂ, D.Finite ∧ ∀ x y : ℂ, y ≠ 0 → lastCleared A a k x y 0 = 0 →
      x/y ∈ D := by
  obtain ⟨q,hq,hqk,hqa⟩ := htop
  let P : Polynomial ℂ := ∑ p ∈ A, C (a p * (0:ℂ)^(k-(p.1+p.2))) * X^p.1
  have hP : P ≠ 0 := by
    let f : Polynomial ℂ →+ ℂ :=
      ⟨⟨fun g => g.coeff q.1, by simp⟩, fun g h => coeff_add g h q.1⟩
    have hf : f P = a q := by
      unfold P
      rw [map_sum, Finset.sum_eq_single q]
      · change (C (a q * (0:ℂ)^(k-(q.1+q.2))) * X^q.1).coeff q.1 = a q
        simp [hqk]
      · intro p hp hn
        change (C (a p * (0:ℂ)^(k-(p.1+p.2))) * X^p.1).coeff q.1 = 0
        rw [coeff_C_mul_X_pow]
        split
        · have hw := hle p hp
          have h : k-(p.1+p.2) ≠ 0 := by
            intro he
            apply hn
            ext <;> omega
          rw [zero_pow h, mul_zero]
        · rfl
      · exact fun h => (h hq).elim
    intro h
    rw [h, map_zero] at hf
    exact hqa hf.symm
  refine ⟨{z | P.IsRoot z}, finite_setOfPred_isRoot hP, fun x y hy he => ?_⟩
  change P.eval (x/y) = 0
  unfold P
  simp only [eval_finsetSum, eval_mul, eval_C, eval_pow, eval_X]
  apply mul_right_cancel₀ (pow_ne_zero k hy)
  rw [zero_mul]
  conv_rhs => rw [← he, lastCleared]
  rw [Finset.sum_mul]
  refine Finset.sum_congr rfl fun p hp => ?_
  by_cases h : p.1+p.2 = k
  · rw [← h, pow_add, div_pow]
    field_simp
  · have hw : k-(p.1+p.2) ≠ 0 := by have := hle p hp; omega
    simp [zero_pow hw]

/-- Evaluation of the cleared screen identity at a pole. The scalar m
is the nonzero remaining numerator. The plus and minus components of
q+h·rotor are e*(s+h*u-h*v) and e⁻¹*(s+h*u+h*v). -/
def lastPoleIdentity (A : Finset (ℕ × ℕ)) (a : ℕ × ℕ → ℂ) (k : ℕ)
    (n r : ℝ) (q : ℂ) : Prop :=
  q = 0 ∨ ∃ (s h u v : ℝ) (e m : ℂ), lastPoleTest n r s h u v ∧
    ‖e‖ = 1 ∧ q = (s:ℂ)*e ∧ m ≠ 0 ∧
    lastCleared A a k (m*e*((s+h*u-h*v:ℝ):ℂ))
      (m*e⁻¹*((s+h*u+h*v:ℝ):ℂ)) 0 = 0

theorem last_polynomial_constant (A : Finset (ℕ × ℕ)) (a : ℕ × ℕ → ℂ) (k : ℕ)
    (hle : ∀ p ∈ A, p.1+p.2 ≤ k)
    (htop : ∃ p ∈ A, p.1+p.2 = k ∧ a p ≠ 0)
    {n r : ℝ} {q : ℝ → ℂ} (hc : Continuous q)
    (hp : ∀ x, lastPoleIdentity A a k n r (q x)) (x y : ℝ) :
    q x = q y := by
  obtain ⟨D,hd,hdir⟩ := last_finite_directions A a k hle htop
  apply last_momentum_constant (n := n) (r := r) hd hc _ x y
  intro t
  rcases hp t with ht | ⟨s,h,u,v,e,m,hg,he,hq,hm,hpole⟩
  · exact Or.inl ht
  have hpos := last_pole_geometry hg
  have hb : 0 < s+h*u+h*v := by linarith [hpos.1,hpos.2.1]
  have hb' : ((s+h*u+h*v:ℝ):ℂ) ≠ 0 := by exact_mod_cast hb.ne'
  have he' : e ≠ 0 := norm_ne_zero_iff.mp (by rw [he]; exact one_ne_zero)
  have hd' := hdir _ _ (mul_ne_zero (mul_ne_zero hm (inv_ne_zero he')) hb') hpole
  refine Or.inr ⟨_,hd',s,h,u,v,e,hg,he,hq,?_⟩
  field_simp

/-- One component of the last flight on the regular set. Here b=rotor·q
and j=rotor·p are the two bilinear dot products, and u, p, q are the
components in the selected complex coordinate. Clearing I z produces
the numerator used at the first pole. -/
theorem last_flight_clear (h k b j d u p q : ℂ)
    (hh : h ≠ 0) (hi : h-b ≠ 0) (hz : h-k ≠ 0) :
    let L := (3+j)*h/(h-b)
    let c := p+(3+d)*q/h
    let Y := p+L*q/h+(3+d-L)*(q+k*u)/(h-k)
    (h-b)*(h-k)*Y = (h-b)*(h-k)*c + (d-j-(3+d)*b/h)*k*(q+h*u) := by
  dsimp only
  field_simp
  ring

/-- When p=-3W the first denominator cancels, and h z suffices. -/
theorem last_flight_cancel (h k b d u p q : ℂ)
    (hh : h ≠ 0) (hi : h-b ≠ 0) (hz : h-k ≠ 0) :
    let L := (3-3*b/h)*h/(h-b)
    let c := p+(3+d)*q/h
    let Y := p+L*q/h+(3+d-L)*(q+k*u)/(h-k)
    h*(h-k)*Y = h*(h-k)*c + d*k*(q+h*u) := by
  dsimp only
  field_simp
  ring

/-- The numerator at vanishing denominator in a selected rotor frame. -/
def lastAtPole (A : Finset (ℕ × ℕ)) (a : ℕ × ℕ → ℂ) (k : ℕ)
    (s h u v : ℝ) (e m : ℂ) : Prop :=
  lastCleared A a k (m*e*((s+h*u-h*v:ℝ):ℂ))
    (m*e⁻¹*((s+h*u+h*v:ℝ):ℂ)) 0 = 0

/-- Reduce the two cleared identities to the nonzero pole test. The inputs
x,y are the components of c along and perpendicular to q. The hypotheses
about vanishing are precisely the two specializations of continuation that
are still required. A nonzero numerator is deduced, not assumed. -/
theorem last_pole_transfer (A : Finset (ℕ × ℕ)) (a : ℕ × ℕ → ℂ) (k : ℕ)
    {n r d s h x y : ℝ} {e : ℂ}
    (hn : 1 < n) (hr : 0 < r) (hd : 0 < d) (hs : 0 < s)
    (hsr : s+r*h < 1) (hi : r*s < h) (he : h^2+s^2 = n^2) (hu : ‖e‖ = 1)
    (hfirst : ∀ u v, lastPoleTest n r s h u v → h-s*u = 0 →
      ∃ b : ℂ, (1+(r:ℂ)^2)*b^2 + (n:ℂ)^2 - 1 = 0 ∧
        lastAtPole A a k s h u v e
          (((d:ℂ)-((u:ℂ)*(x:ℂ)+Complex.I*(v:ℂ)*(y:ℂ)))*b))
    (hsecond : x = d*s/h ∧ y = 0 →
      ∀ u v, lastPoleTest n r s h u v →
        (1+r^2)*h^2 - 2*(h-s*u)*h + n^2-1 = 0 →
          lastAtPole A a k s h u v e ((d:ℂ)*(h:ℂ))) :
    lastPoleIdentity A a k n r ((s:ℂ)*e) := by
  have hh := (mul_pos hr hs).trans hi
  obtain ⟨⟨u,v,hg,hg'⟩,⟨u',v',ht,ht'⟩⟩ := last_poles_exist hs hr hsr hi he
  right
  by_cases hxy : x = d*s/h ∧ y = 0
  · exact ⟨s,h,u',v',e,(d:ℂ)*(h:ℂ),ht,hu,rfl,
      mul_ne_zero (by exact_mod_cast hd.ne') (by exact_mod_cast hh.ne'),
      hsecond hxy u' v' ht ht'⟩
  obtain ⟨b,hb,hpole⟩ := hfirst u v hg hg'
  have hb' : b ≠ 0 := by
    intro h0
    rw [h0] at hb
    have h1 := congrArg Complex.re hb
    simp [pow_two] at h1
    nlinarith
  refine ⟨s,h,u,v,e,((d:ℂ)-((u:ℂ)*(x:ℂ)+Complex.I*(v:ℂ)*(y:ℂ)))*b,hg,hu,rfl,mul_ne_zero ?_ hb',hpole⟩
  intro h0
  exact hxy (last_pole_numerator hh hg.2.2.2.1 hg' (sub_eq_zero.mp h0).symm)

end
end PhaseScan

#print axioms PhaseScan.last_pole_geometry
#print axioms PhaseScan.last_poles_exist
#print axioms PhaseScan.last_pole_numerator
#print axioms PhaseScan.last_radii_finite
#print axioms PhaseScan.last_momenta_finite
#print axioms PhaseScan.last_momentum_constant
#print axioms PhaseScan.last_position_rolle
#print axioms PhaseScan.last_pair_impossible
#print axioms PhaseScan.last_finite_directions
#print axioms PhaseScan.last_polynomial_constant
#print axioms PhaseScan.last_flight_clear
#print axioms PhaseScan.last_flight_cancel
#print axioms PhaseScan.last_pole_transfer
