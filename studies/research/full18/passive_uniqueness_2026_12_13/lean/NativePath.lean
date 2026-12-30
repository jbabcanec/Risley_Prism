import WitnessClock
import WitnessRank

/-! A single native scanner, independent of the exposure number,
realizes the three rotating columns of the exact witness at every tick.
The chart uses signed wedge magnitudes and radians. -/

noncomputable section
open Real Filter Topology
namespace Wedge.Witness
open Wedge.Minor Wedge.GermJet Wedge.Jet Wedge.AnalyticOptics
set_option maxHeartbeats 1800000
set_option maxRecDepth 4000

def radial (i j : ℕ) (v : T) : ℝ := v.1 * (delta j (4+i) : ℝ) * v.2
def lateral (i j : ℕ) (v : T) : ℝ := v.1 * (delta j (7+i) : ℝ) * v.2

theorem separateMotion (i j : ℕ) (v : T) :
    radial i j v * lateral i j v = 0 := by
  by_cases h : j = 4+i
  · have q : j ≠ 7+i := by omega
    simp [lateral,delta,q]
  · simp [radial,delta,h]

def witnessRotor (i j : ℕ) (v : T) (l n : A) : Record.Rotor where
  speed := WitnessClock.speed i
  phase := arctan (lateral i j v)
  wedge := arctan (v.1 * ev v l * (1+radial i j v) *
    Real.sqrt (1+(lateral i j v)^2))
  glass := ev v n

def launchAngles (x : Vec A) (v : T) : Plane :=
  let q := sourceQ x v
  let z := Real.sqrt (sourceRadicand x v)
  (arctan (q.1/z),arctan (q.2/z))

/-- j chooses the varying direction. The pair v is (scale, variation).
No choice depends on the exposure. -/
def nativePath (j : ℕ) (v : T) : Record.Native :=
  let c := family 0 j
  { rotor := fun i =>
      if i = 0 then witnessRotor 0 j v (c.l*c.i) c.n₁
      else if i = 1 then witnessRotor 1 j v (c.m*c.j) c.n₂
      else witnessRotor 2 j v (c.n*c.k) c.n₃
    distance := ev v c.dist
    gap := ev v c.gap
    beam := launchAngles c.x v
    offset := vec (ev v) c.origin }

theorem pathPrincipal (j : ℕ) (v : T) : Record.Chart (nativePath j v) := by
  constructor
  · intro i
    simp only [nativePath]
    split_ifs <;> exact Real.arctan_mem_Ioo _
  · exact Real.arctan_mem_Ioo _
  · exact Real.arctan_mem_Ioo _

private theorem rotateXY (x y z : ℝ) (h : x*y = 0) :
    ((1+x)*Real.sqrt (1+y^2)*cos (z+arctan y),
     (1+x)*Real.sqrt (1+y^2)*sin (z+arctan y)) =
    (cos z + (x*cos z - y*sin z), sin z + (x*sin z + y*cos z)) := by
  have nz : Real.sqrt (1+y^2) ≠ 0 := by positivity
  rw [Real.cos_add,Real.sin_add,Real.cos_arctan,Real.sin_arctan]
  apply Prod.ext
  · dsimp
    field_simp
    linarith only [congrArg (fun a => a * sin z) h]
  · dsimp
    field_simp
    linarith only [congrArg (fun a => a * cos z) h]

private theorem evalDrift (d : Vec ℚ) (v : T) :
    vec (ev v) (driftV d) = scale v.2 (liftV d) := by
  change (((0:ℚ):ℝ) + (d.1:ℝ)*v.2, ((0:ℚ):ℝ) + (d.2:ℝ)*v.2) = _
  simp [scale,liftV,mul_comm]

theorem rotorAt (k i : ℕ) :
    liftV (rotor k i) =
      (cos (2*π*WitnessClock.speed i*WitnessClock.tick k),
       sin (2*π*WitnessClock.speed i*WitnessClock.tick k)) := by
  obtain ⟨hx,hy⟩ := WitnessClock.witnessRotation k i
  have cast (f : Fr) : ((f.value : ℚ) : ℝ) = (f.value : ℝ) := by
    simp [Fr.value]
  change (((((cosK k i).value : ℚ) : ℝ)), (((sinK k i).value : ℚ) : ℝ)) = _
  rw [cast,cast,hx,hy]
  rfl

private theorem motionCast (k i j : ℕ) :
    liftV (motion k i j) =
    add (scale (delta j (4+i) : ℝ) (liftV (rotor k i)))
      (scale (delta j (7+i) : ℝ) (-(liftV (rotor k i)).2,(liftV (rotor k i)).1)) := by
  simp [liftV,motion,add,scale]

theorem pathFace (k i j : ℕ) (v : T) (l n : A) :
    Record.face (witnessRotor i j v l n) (WitnessClock.tick k) =
    scale (ev v eps) (vec (ev v)
      (scale l (add (fixed (liftV (rotor k i))) (scale eps (driftV (motion k i j)))))) := by
  let z := 2*π*WitnessClock.speed i*WitnessClock.tick k
  have re := rotateXY _ _ z (separateMotion i j v)
  have ef (u : Vec ℝ) : vec (ev v) (fixed u) = u := rfl
  have ee : ev v eps = v.1 := rfl
  rw [vec_scale,vec_add,ef,vec_scale,evalDrift,motionCast,rotorAt,ee]
  change (tan (arctan _) * cos (z+arctan (lateral i j v)),
          tan (arctan _) * sin (z+arctan (lateral i j v))) = _
  rw [Real.tan_arctan]
  have hx := congrArg Prod.fst re
  have hy := congrArg Prod.snd re
  apply Prod.ext
  · simp only [scale,add] at hx ⊢
    unfold z radial lateral at hx ⊢
    linarith only [congrArg (fun w => v.1*ev v l*w) hx]
  · simp only [scale,add] at hy ⊢
    unfold z radial lateral at hy ⊢
    linarith only [congrArg (fun w => v.1*ev v l*w) hy]

private theorem momentumIdentity (q : Plane) (z : ℝ)
    (hz : 0 < z) (hsq : z^2 = 1 - Wedge.Terminal.dot q q) :
    Wedge.Terminal.inside (Wedge.Terminal.inside q z)
      (Real.sqrt (1 + Wedge.Terminal.dot
        (Wedge.Terminal.inside q z) (Wedge.Terminal.inside q z))) = q := by
  have h : 1 + Wedge.Terminal.dot
      (Wedge.Terminal.inside q z) (Wedge.Terminal.inside q z) = (z⁻¹)^2 := by
    simp only [Wedge.Terminal.dot,Wedge.Terminal.inside] at hsq ⊢
    field_simp
    linarith only [hsq]
  rw [h, Real.sqrt_sq (inv_pos.mpr hz).le]
  simp only [Wedge.Terminal.inside,div_inv_eq_mul,div_mul_cancel₀ _ hz.ne']

theorem pathSlope (j : ℕ) (v : T) :
    Record.slope (nativePath j v) =
    Wedge.Terminal.inside (sourceQ (family 0 j).x v)
      (Real.sqrt (sourceRadicand (family 0 j).x v)) := by
  simp only [Record.slope,nativePath,launchAngles,Real.tan_arctan,Wedge.Terminal.inside]

theorem pathPoint (k j : ℕ) (v : T) :
    Record.entry (nativePath j v) =
    vec (ev v) (entrancePoint (family k j).origin (family k j).x) := by
  rw [Record.entry,pathSlope,entranceFormula]
  rfl

theorem pathMomentum (k j : ℕ) (v : T)
    (h : 0 < sourceRadicand (family 0 j).x v) :
    Record.momentum (nativePath j v) = sourceQ (family k j).x v := by
  rw [Record.momentum,Record.lengthSq,pathSlope]
  exact momentumIdentity _ _ (Real.sqrt_pos.2 h) (Real.sq_sqrt h.le)

/-- The entire input scanner agrees before any of the three stage
maps are applied. Only a positive incident air root is required here. -/
theorem pathSnapshot (k j : ℕ) (v : T)
    (h : 0 < sourceRadicand (family 0 j).x v) :
    Record.snapshot (nativePath j v) (WitnessClock.tick k) =
    (family k j).scanner v := by
  let c := family k j
  have a : Record.face ((nativePath j v).rotor 0) (WitnessClock.tick k) =
      scale (ev v eps) (vec (ev v) c.tilt₁) := pathFace k 0 j v (c.l*c.i) c.n₁
  have b : Record.face ((nativePath j v).rotor 1) (WitnessClock.tick k) =
      scale (ev v eps) (vec (ev v) c.tilt₂) := pathFace k 1 j v (c.m*c.j) c.n₂
  have d : Record.face ((nativePath j v).rotor 2) (WitnessClock.tick k) =
      scale (ev v eps) (vec (ev v) c.tilt₃) := pathFace k 2 j v (c.n*c.k) c.n₃
  rw [Record.snapshot,pathPoint k,pathMomentum k j v h,a,b,d]
  rfl

#print axioms pathSnapshot
end Wedge.Witness
end

