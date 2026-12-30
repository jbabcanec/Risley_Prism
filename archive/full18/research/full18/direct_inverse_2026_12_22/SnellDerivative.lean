import SnellLaw
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
import Mathlib.Analysis.Calculus.Deriv.Prod
import Mathlib.Analysis.Calculus.Deriv.Mul

/-!
Differentiating a guarded signed Snell stage along a real parameter.
The derivatives use the actual Glass.trace, with angles in radians.
The two-coordinate pairing is dp. No travel signs are needed.
-/
namespace PhaseScan
open Real
noncomputable section

variable {x : ℝ}

private theorem dDot {f g : ℝ → XY} {F G : XY}
    (df : HasDerivAt f F x) (dg : HasDerivAt g G x) :
    HasDerivAt (fun y => dp (f y) (g y)) (dp F (g x) + dp (f x) G) x := by
  have fst {h : ℝ → XY} {H : XY} (d : HasDerivAt h H x) :
      HasDerivAt (fun y => (h y).1) H.1 x := by
    simpa using d.hasFDerivAt.fst.hasDerivAt
  have snd {h : ℝ → XY} {H : XY} (d : HasDerivAt h H x) :
      HasDerivAt (fun y => (h y).2) H.2 x := by
    simpa using d.hasFDerivAt.snd.hasDerivAt
  exact (((fst df).mul (fst dg)).add ((snd df).mul (snd dg))).congr_deriv
    (by simp only [dp]; ring)

def faceTangent (t : ℝ) : XY := (-sin t, cos t)

theorem snell_face_derivative {θ : ℝ → ℝ} {ω : ℝ} (dθ : HasDerivAt θ ω x) (r : ℝ) :
    HasDerivAt (fun y => face r (θ y)) ((r * ω) • faceTangent (θ x)) x := by
  have hr := hasDerivAt_const x r
  apply ((hr.mul dθ.cos).prodMk (hr.mul dθ.sin)).congr_deriv
  ext <;> simp [faceTangent] <;> ring

def raySlope (q : XY) (h : ℝ) : XY := (1 / h) • q

def raySlopeD (q : XY) (h : ℝ) (T : XY) : XY :=
  (1 / h) • T + (dp q T / h ^ 3) • q

theorem snell_slope_derivative {q : ℝ → XY} {T : XY} {h : ℝ → ℝ}
    (dq : HasDerivAt q T x) (dh : HasDerivAt h (-dp (q x) T / h x) x)
    (hh : 0 < h x) :
    HasDerivAt (fun y => raySlope (q y) (h y)) (raySlopeD (q x) (h x) T) x := by
  have d : HasDerivAt (fun y => 1 / h y) (dp (q x) T / h x ^ 3) x := by
    apply ((hasDerivAt_const x (1:ℝ)).div dh hh.ne').congr_deriv
    field_simp
    ring
  exact d.smul dq

theorem snell_glass_derivative (a : Glass) {q : ℝ → XY} {T : XY}
    (dq : HasDerivAt q T x) (hg : dp (q x) (q x) < a.n ^ 2) :
    HasDerivAt (fun y => a.h (q y)) (-dp (q x) T / a.h (q x)) x := by
  have d := (hasDerivAt_const x (a.n ^ 2)).sub (dDot dq dq)
  apply (d.sqrt (sub_pos.mpr hg).ne').congr_deriv
  have h : dp T (q x) = dp (q x) T := by unfold dp; ring
  rw [h]
  change (0 - (dp (q x) T + dp (q x) T)) / (2 * a.h (q x)) = _
  ring

private theorem dKick (a : Glass) {q : ℝ → XY} {θ : ℝ → ℝ} {J : ℝ}
    (di : HasDerivAt (fun y => a.inc (q y) (θ y)) J x)
    (hd : 0 < a.disc (q x) (θ x)) :
    HasDerivAt (fun y => a.k (q y) (θ y))
      (-a.k (q x) (θ x) / √(a.disc (q x) (θ x)) * J) x := by
  have dd : HasDerivAt (fun y => a.disc (q y) (θ y))
      (2 * a.inc (q x) (θ x) * J) x := by
    apply ((di.pow 2).sub (hasDerivAt_const x ((1 + a.r ^ 2) * (a.n ^ 2 - 1)))).congr_deriv
    norm_num
  apply ((di.sub (dd.sqrt hd.ne')).div_const (1 + a.r ^ 2)).congr_deriv
  have hs := Real.sqrt_pos.mpr hd
  rw [Glass.k]
  field_simp
  ring

private theorem dp_addL (q u v : XY) : dp (q + u) v = dp q v + dp u v := by
  simp [dp]
  ring

private theorem dp_addR (q u v : XY) : dp q (u + v) = dp q u + dp q v := by
  simp [dp]
  ring

private theorem dp_smulL (q v : XY) (s : ℝ) : dp (s • q) v = s * dp q v := by
  simp [dp]
  ring

private theorem dp_smulR (q v : XY) (s : ℝ) : dp q (s • v) = s * dp q v := by
  simp [dp]
  ring

private theorem dp_swap (q v : XY) : dp q v = dp v q := by unfold dp; ring

private theorem zDiff {q Q T U u : XY} {h z k S K : ℝ}
    (hh : 0 < h) (hz : 0 < z) (hS : 0 < S) (hu : dp u U = 0)
    (hq : Q = q + k • u) (hez : z = h - k) (hes : z - dp u Q = S)
    (hk : K = k / S * (dp (raySlope q h + u) T + dp U q)) :
    -dp q T / h - K = -dp Q (T + (k • U + K • u)) / z := by
  rw [eq_div_iff hz.ne']
  have ht : dp Q T = dp q T + k * dp u T := by rw [hq, dp_addL, dp_smulL]
  have huq : dp Q U = dp U q := by
    rw [hq, dp_addL, dp_smulL, hu, mul_zero, add_zero, dp_swap]
  have hks : K * S = k * (dp q T / h + dp u T + dp U q) := by
    rw [hk, dp_addL, raySlope, dp_smulL]
    field_simp
  rw [dp_addR, dp_addR, ht, dp_smulR, dp_smulR, huq, dp_swap Q u]
  have h0 : dp u Q = z - S := by linarith only [hes]
  rw [h0, hez]
  field_simp at hks ⊢
  linarith only [hks]

def Glass.DQ (a : Glass) (q : XY) (t : ℝ) (T U : XY) : XY :=
  let u := face a.r t
  let B := raySlope q (a.h q) + u
  let K := a.k q t / √(a.disc q t) * (dp B T + dp U q)
  T + (a.k q t • U + K • u)

/-- Simultaneous variation of the incoming momentum and face. The output
includes the axial derivative needed for the air slope. -/
theorem snell_out_derivative (a : Glass) {q : ℝ → XY} {θ : ℝ → ℝ} {T U : XY}
    (dq : HasDerivAt q T x) (du : HasDerivAt (fun y => face a.r (θ y)) U x)
    (hu : dp (face a.r (θ x)) U = 0) (g : Guarded a (q x) (θ x)) :
    let Q := a.out (q x) (θ x)
    let T' := a.DQ (q x) (θ x) T U
    HasDerivAt (fun y => a.out (q y) (θ y)) T' x ∧
    HasDerivAt (fun y => a.z (q y) (θ y)) (-dp Q T' / a.z (q x) (θ x)) x := by
  let u := face a.r (θ x)
  let B := raySlope (q x) (a.h (q x)) + u
  let K := a.k (q x) (θ x) / √(a.disc (q x) (θ x)) * (dp B T + dp U (q x))
  have dh := snell_glass_derivative a dq g.1
  have di : HasDerivAt (fun y => a.inc (q y) (θ y)) (-(dp B T + dp U (q x))) x := by
    apply (dh.sub (dDot du dq)).congr_deriv
    dsimp [B, u]
    rw [dp_addL, raySlope, dp_smulL]
    ring
  have dk : HasDerivAt (fun y => a.k (q y) (θ y)) K x := by
    apply (dKick a di g.2.2.1).congr_deriv
    unfold K
    ring
  have hh : 0 < a.h (q x) := Real.sqrt_pos.mpr (sub_pos.mpr g.1)
  exact ⟨dq.add (dk.smul du), (dh.sub dk).congr_deriv
    (zDiff hh g.2.2.2.1 (Real.sqrt_pos.mpr g.2.2.1) hu rfl rfl g.2.2.2.2.2.2 rfl)⟩

def Glass.D (a : Glass) (q : XY) (t : ℝ) :=
  1 - dp (face a.r t) (raySlope q (a.h q))

private theorem glassD {a : Glass} {q : XY} (t : ℝ) (hh : 0 < a.h q) :
    a.D q t = a.inc q t / a.h q := by
  rw [Glass.D, raySlope, dp_smulR, Glass.inc]
  field_simp

private theorem travelEq {a : Glass} {b : BeamState} (t : ℝ) (hh : 0 < a.h b.q) :
    a.travel b t = (3 + dp (face a.r t) b.p) / a.D b.q t := by
  rw [glassD t hh, Glass.travel, div_div_eq_mul_div]

private theorem travelAlgebra {p u P U W R : XY} {D L : ℝ}
    (hd : 0 < D) (hL : L = (3 + dp u p) / D) :
    ((0 + (dp U p + dp u P)) * D - (3 + dp u p) * (0 - (dp U W + dp u R))) / D ^ 2 =
      (dp U (p + L • W) + dp u (P + L • R)) / D := by
  rw [hL, dp_addR, dp_addR, dp_smulR, dp_smulR]
  field_simp
  ring

def Glass.exitPt (a : Glass) (b : BeamState) (t : ℝ) :=
  b.p + a.travel b t • raySlope b.q (a.h b.q)

def Glass.preShift (a : Glass) (b : BeamState) (t : ℝ) (P T : XY) :=
  P + a.travel b t • raySlopeD b.q (a.h b.q) T

def Glass.DL (a : Glass) (b : BeamState) (t : ℝ) (P T U : XY) :=
  (dp U (a.exitPt b t) + dp (face a.r t) (a.preShift b t P T)) / a.D b.q t

/-- Differentiating the signed flight through the glass. -/
theorem snell_travel_derivative (a : Glass) {b : ℝ → BeamState} {θ : ℝ → ℝ} {P T U : XY}
    (dP : HasDerivAt (fun y => (b y).p) P x) (dT : HasDerivAt (fun y => (b y).q) T x)
    (du : HasDerivAt (fun y => face a.r (θ y)) U x)
    (g : Guarded a (b x).q (θ x)) :
    HasDerivAt (fun y => a.travel (b y) (θ y)) (a.DL (b x) (θ x) P T U) x := by
  have hh : 0 < a.h (b x).q := Real.sqrt_pos.mpr (sub_pos.mpr g.1)
  have hd : 0 < a.D (b x).q (θ x) := by rw [glassD _ hh]; exact div_pos g.2.1 hh
  have dh := snell_glass_derivative a dT g.1
  have dn := (hasDerivAt_const x (3:ℝ)).add (dDot du dP)
  have dd := (hasDerivAt_const x (1:ℝ)).sub (dDot du (snell_slope_derivative dT dh hh))
  apply ((dn.div dd hd.ne').congr_deriv (travelAlgebra hd (travelEq (θ x) hh))).congr_of_eventuallyEq
  filter_upwards [continuousAt_const.eventually_lt dh.continuousAt hh] with y hy
  exact travelEq (θ y) hy

private theorem airSlope {q u : XY} {h z k : ℝ} (hh : 0 < h) (hz : 0 < z)
    (he : z = h - k) :
    raySlope (q + k • u) z = raySlope q h + (k / z) • (raySlope q h + u) := by
  ext <;> simp only [raySlope, Prod.smul_fst, Prod.smul_snd, Prod.fst_add,
    Prod.snd_add, smul_eq_mul] <;> field_simp <;> rw [he] <;> ring

private theorem positionAlgebra {q u P Rg Ra : XY} {h z k L G M : ℝ}
    (hh : 0 < h) (hz : 0 < z) (he : z = h - k) :
    P + (L • Rg + M • raySlope q h) +
      ((3 + G - L) • Ra + (0 - M) • raySlope (q + k • u) z) =
      (P + L • Rg - (M * (k / z)) • (raySlope q h + u)) + (3 + G - L) • Ra := by
  rw [airSlope hh hz he]
  ext <;> simp <;> ring

def Glass.DP (a : Glass) (b : BeamState) (t : ℝ) (P T U : XY) :=
  let L := a.travel b t
  let B := raySlope b.q (a.h b.q) + face a.r t
  let M := a.DL b t P T U
  let T' := a.DQ b.q t T U
  let z := a.z b.q t
  (a.preShift b t P T - (M * (a.k b.q t / z)) • B) +
    (3 + a.G - L) • raySlopeD (a.out b.q t) z T'

private theorem traceEq (a : Glass) (b : BeamState) (t : ℝ) :
    (a.trace b t).p = b.p + a.travel b t • raySlope b.q (a.h b.q) +
      (3 + a.G - a.travel b t) • raySlope (a.out b.q t) (a.z b.q t) := by
  ext <;> simp [Glass.trace, stepVec, raySlope] <;> ring

/-- Complete update in the coordinates of SnellLaw. The incident state
and angle may all depend on the same real parameter. -/
theorem snell_trace_derivative (a : Glass) {b : ℝ → BeamState} {θ : ℝ → ℝ} {P T U : XY}
    (dP : HasDerivAt (fun y => (b y).p) P x) (dT : HasDerivAt (fun y => (b y).q) T x)
    (du : HasDerivAt (fun y => face a.r (θ y)) U x)
    (hu : dp (face a.r (θ x)) U = 0) (g : Guarded a (b x).q (θ x)) :
    HasDerivAt (fun y => (a.trace (b y) (θ y)).p) (a.DP (b x) (θ x) P T U) x ∧
    HasDerivAt (fun y => (a.trace (b y) (θ y)).q) (a.DQ (b x).q (θ x) T U) x := by
  have hh : 0 < a.h (b x).q := Real.sqrt_pos.mpr (sub_pos.mpr g.1)
  have dW := snell_slope_derivative dT (snell_glass_derivative a dT g.1) hh
  have dL := snell_travel_derivative a dP dT du g
  obtain ⟨dQ, dz⟩ := snell_out_derivative a dT du hu g
  have dV := snell_slope_derivative dQ dz g.2.2.2.1
  have dA := (hasDerivAt_const x (3 + a.G)).sub dL
  refine ⟨?_, dQ⟩
  have d := (dP.add (dL.smul dW)).add (dA.smul dV)
  apply (d.congr_deriv (positionAlgebra hh g.2.2.2.1 rfl)).congr_of_eventuallyEq
  exact Filter.Eventually.of_forall fun y => traceEq a (b y) (θ y)

def radial (t : ℝ) : XY := (cos t, sin t)

private theorem faceFactor (r t : ℝ) : face r t = r • radial t := rfl

private theorem slopeScale (q : XY) (h : ℝ) (c : ℝ) (T : XY) :
    raySlopeD q h (c • T) = c • raySlopeD q h T := by
  rw [raySlopeD, dp_smulR, raySlopeD]
  ext <;> simp <;> ring

private theorem slopeZero (q : XY) (h : ℝ) : raySlopeD q h 0 = 0 := by
  simp [raySlopeD, dp]

private theorem dpZero (q : XY) : dp 0 q = 0 := by simp [dp]

def Glass.faceB (a : Glass) (q : XY) (t : ℝ) := raySlope q (a.h q) + face a.r t

def Glass.propT (a : Glass) (q : XY) (t : ℝ) (T : XY) :=
  T + (a.r * a.k q t / √(a.disc q t) * dp (a.faceB q t) T) • radial t

def Glass.propP (a : Glass) (b : BeamState) (t : ℝ) (P T : XY) :=
  let X := a.preShift b t P T
  let z := a.z b.q t
  let β := a.r * a.k b.q t / (z * a.D b.q t)
  (X - (β * dp (radial t) X) • a.faceB b.q t) +
    (3 + a.G - a.travel b t) • raySlopeD (a.out b.q t) z (a.propT b.q t T)

private theorem propTEq (a : Glass) (q : XY) (t c : ℝ) (T : XY) :
    a.DQ q t (c • T) 0 = c • a.propT q t T := by
  change c • T + (a.k q t • (0 : XY) +
    (a.k q t / √(a.disc q t) * (dp (a.faceB q t) (c • T) + dp 0 q)) • face a.r t) = _
  rw [Glass.propT, smul_zero, zero_add, dpZero, add_zero, dp_smulR, faceFactor, smul_add,
    smul_smul, smul_smul]
  congr 2
  ring

private theorem propPEq (a : Glass) (b : BeamState) (t c : ℝ) (P T : XY) :
    a.DP b t (c • P) (c • T) 0 = c • a.propP b t P T := by
  have hx : a.preShift b t (c • P) (c • T) = c • a.preShift b t P T := by
    rw [Glass.preShift, Glass.preShift, slopeScale, smul_add, smul_comm c]
  dsimp only [Glass.DP, Glass.DL, Glass.propP]
  rw [propTEq, slopeScale, hx, dpZero, zero_add, dp_smulR, smul_add c,
    smul_sub, smul_smul c, smul_comm c (3 + a.G - a.travel b t)]
  have he : dp (face a.r t) (a.preShift b t P T) =
      a.r * dp (radial t) (a.preShift b t P T) := by rw [faceFactor, dp_smulL]
  rw [he]
  change _ - _ • a.faceB b.q t + _ = _
  congr 3
  rw [div_mul_eq_div_div]
  ring

/-- A downstream fixed face transports both incident derivatives with
their common scale unchanged. These formulas are the inputs to the
pairing calculation with c the value of the originating kick. -/
theorem snell_fixed_derivative (a : Glass) {b : ℝ → BeamState} {P T : XY} (t c : ℝ)
    (dP : HasDerivAt (fun y => (b y).p) (c • P) x)
    (dT : HasDerivAt (fun y => (b y).q) (c • T) x)
    (g : Guarded a (b x).q t) :
    HasDerivAt (fun y => (a.trace (b y) t).p) (c • a.propP (b x) t P T) x ∧
    HasDerivAt (fun y => (a.trace (b y) t).q) (c • a.propT (b x).q t T) x := by
  rw [← propPEq, ← propTEq]
  exact snell_trace_derivative a (θ := fun _ => t) dP dT (hasDerivAt_const x _)
    (by simp [dp]) g

def Glass.startT (a : Glass) (q : XY) (t : ℝ) :=
  faceTangent t + (a.r * dp (faceTangent t) q / √(a.disc q t)) • radial t

def Glass.startP (a : Glass) (b : BeamState) (t : ℝ) :=
  let z := a.z b.q t
  (3 + a.G - a.travel b t) • raySlopeD (a.out b.q t) z (a.startT b.q t) -
    (dp (faceTangent t) (a.exitPt b t) / (z * a.D b.q t)) • a.faceB b.q t

private theorem startTEq (a : Glass) (q : XY) (t : ℝ) :
    a.DQ q t 0 (a.r • faceTangent t) = (a.r * a.k q t) • a.startT q t := by
  dsimp only [Glass.DQ, Glass.startT]
  rw [zero_add, dp_swap _ (0 : XY), dpZero, zero_add, dp_smulL,
    faceFactor, smul_add, smul_smul, smul_smul, smul_smul, mul_comm (a.k q t) a.r]
  congr 2
  ring

private theorem startPEq (a : Glass) (b : BeamState) (t : ℝ) :
    a.DP b t 0 0 (a.r • faceTangent t) = (a.r * a.k b.q t) • a.startP b t := by
  have hx : a.preShift b t 0 0 = 0 := by simp [Glass.preShift, slopeZero]
  dsimp only [Glass.DP, Glass.DL, Glass.startP]
  rw [startTEq, slopeScale, hx, dp_smulL, dp_swap _ (0 : XY), dpZero, add_zero,
    zero_sub, add_comm, ← sub_eq_add_neg, smul_sub,
    smul_comm (a.r * a.k b.q t) (3 + a.G - a.travel b t), smul_smul (a.r * a.k b.q t)]
  change _ - _ • a.faceB b.q t = _
  congr 2
  rw [div_mul_eq_div_div]
  ring

/-- A rotating face at a fixed incoming state. The derivative is the
positive source kick times the normalized pair when the glass is active. -/
theorem snell_rotating_derivative (a : Glass) (b : BeamState) (t : ℝ)
    (g : Guarded a b.q t) :
    HasDerivAt (fun y => (a.trace b y).p) ((a.r * a.k b.q t) • a.startP b t) t ∧
    HasDerivAt (fun y => (a.trace b y).q) ((a.r * a.k b.q t) • a.startT b.q t) t := by
  have du : HasDerivAt (fun y => face a.r y) (a.r • faceTangent t) t := by
    simpa using snell_face_derivative (hasDerivAt_id' t) a.r
  have hu : dp (face a.r t) (a.r • faceTangent t) = 0 := by
    simp [dp, face, faceTangent]
    ring
  rw [← startPEq, ← startTEq]
  exact snell_trace_derivative a (b := fun _ => b) (θ := fun y => y)
    (hasDerivAt_const t _) (hasDerivAt_const t _) du hu g

/-- All three partial derivatives of the actual screen, in optical order.
Only the December angular guards are needed for these formulas. -/
theorem snell_screen_columns {a b c : Glass} (ha : a.admissible)
    (hb : b.admissible) (hc : c.admissible) {v : BeamState} (hv : len v.q ≤ 0.05)
    (s t u : ℝ) :
    let y := a.trace v s
    let z := b.trace y t
    let P := a.startP v s
    let T := a.startT v.q s
    HasDerivAt (fun x => rayScreen a b c v (x,t,u))
      ((a.r * a.k v.q s) • c.propP z u (b.propP y t P T) (b.propT y.q t T)) s ∧
    HasDerivAt (fun x => rayScreen a b c v (s,x,u))
      ((b.r * b.k y.q t) • c.propP z u (b.startP y t) (b.startT y.q t)) t ∧
    HasDerivAt (fun x => rayScreen a b c v (s,t,x))
      ((c.r * c.k z.q u) • c.startP z u) u := by
  let y := a.trace v s
  let z := b.trace y t
  obtain ⟨ga, _, gb, _, gc, _⟩ := snell_prior ha hb hc hv (s,t,u)
  have da := snell_rotating_derivative a v s ga
  have db := snell_rotating_derivative b y t gb
  have dc := snell_rotating_derivative c z u gc
  have dba := snell_fixed_derivative b (b := fun x => a.trace v x) t _
    da.1 da.2 gb
  have dcba := snell_fixed_derivative c (b := fun x => b.trace (a.trace v x) t) u _
    dba.1 dba.2 gc
  have dcb := snell_fixed_derivative c (b := fun x => b.trace y x) u _
    db.1 db.2 gc
  exact ⟨dcba.1, dcb.1, dc.1⟩

end
end PhaseScan

#print axioms PhaseScan.snell_face_derivative
#print axioms PhaseScan.snell_slope_derivative
#print axioms PhaseScan.snell_glass_derivative
#print axioms PhaseScan.snell_out_derivative
#print axioms PhaseScan.snell_travel_derivative
#print axioms PhaseScan.snell_trace_derivative
#print axioms PhaseScan.snell_fixed_derivative
#print axioms PhaseScan.snell_rotating_derivative
#print axioms PhaseScan.snell_screen_columns
