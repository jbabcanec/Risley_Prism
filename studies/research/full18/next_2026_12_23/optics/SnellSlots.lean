import SnellScreen

/- Independent slot-by-slot equations. The inactive-slot proof includes
   index-one prisms with arbitrary tilt. No energy or shape hypothesis is
   imposed on the screen. -/
namespace PhaseScan
open Real
noncomputable section

structure Lens where
  n : ℝ
  r : ℝ

structure Lens.Range (s : Lens) : Prop where
  nlo : 1 ≤ s.n
  nhi : s.n ≤ 1.55
  rlo : 0 ≤ s.r
  rhi : s.r ≤ 0.325

def Lens.count (s : Lens) : ℕ := if 1 < s.n ∧ 0 < s.r then 1 else 0

structure Beam where
  x : ℝ
  y : ℝ
  qx : ℝ
  qy : ℝ

namespace Beam
variable (b : Beam)

def spot := (b.x,b.y)
def z (m : ℝ) := √(m^2-(b.qx^2+b.qy^2))
def shift (d : ℝ) : Beam := ⟨b.x+d*b.qx,b.y+d*b.qy,b.qx,b.qy⟩
def plate (m d G : ℝ) := b.shift (d/b.z m+G/b.z 1)
def inc (s : Lens) (t : ℝ) := b.z s.n-s.r*(b.qx*cos t+b.qy*sin t)
def kick (s : Lens) (t : ℝ) := (s.n^2-1) /
  (b.inc s t + √(b.inc s t ^ 2 - (1+s.r^2)*(s.n^2-1)))
def depth (s : Lens) (t : ℝ) :=
  b.z s.n*(3+s.r*(b.x*cos t+b.y*sin t))/b.inc s t

/-- Vector Snell update at a single slot, using the positive exit branch. -/
def step (s : Lens) (t G : ℝ) : Beam :=
  let k := b.kick s t
  let ℓ := b.depth s t
  let u := b.qx+k*(s.r*cos t)
  let v := b.qy+k*(s.r*sin t)
  ⟨b.x+ℓ*b.qx/b.z s.n+(3+G-ℓ)*u/(b.z s.n-k),
   b.y+ℓ*b.qy/b.z s.n+(3+G-ℓ)*v/(b.z s.n-k),u,v⟩

def pack (s : Lens) (A m₂ m₃ d₂ d₃ : ℝ) : Optic :=
  ⟨b.qx,b.qy,b.x+3*b.qx/b.z s.n,b.y+3*b.qy/b.z s.n,
   s.r,s.n,A,m₂,m₃,d₂/A,d₃/A⟩

end Beam
variable {b : Beam} {s : Lens}

theorem snell_pre_axial (hq : b.qx^2+b.qy^2 ≤ (0.05:ℝ)^2) {m : ℝ} (hm : 1 ≤ m) :
    0.998 ≤ b.z m := by
  have h₁ : 0 ≤ b.z m := Real.sqrt_nonneg _
  have h₂ : b.z m ^ 2 = m^2-(b.qx^2+b.qy^2) :=
    Real.sq_sqrt (by nlinarith only [hq,hm])
  nlinarith only [h₁,h₂,hq,hm]

private theorem axial_pos (hq : b.qx^2+b.qy^2 < 1) {m : ℝ} (hm : 1 ≤ m) :
    0 < b.z m := Real.sqrt_pos.mpr (by nlinarith only [hq,hm])

private theorem straight_kick (hq : b.qx^2+b.qy^2 < 1)
    (hr : s.Range) (hz : s.r=0) (t : ℝ) : b.kick s t = b.z s.n - b.z 1 := by
  have hp : 0 < b.z s.n + b.z 1 :=
    add_pos (axial_pos hq hr.nlo) (axial_pos hq (le_refl 1))
  have h₁ : b.z s.n ^ 2 = s.n^2-(b.qx^2+b.qy^2) :=
    Real.sq_sqrt (by nlinarith only [hq,hr.nlo])
  have h₂ : b.z 1 ^ 2 = 1^2-(b.qx^2+b.qy^2) :=
    Real.sq_sqrt (by linarith only [hq])
  have h₃ : b.inc s t = b.z s.n := by simp [Beam.inc,hz]
  have h₄ : √(b.inc s t ^ 2 - (1+s.r^2)*(s.n^2-1)) = b.z 1 := by
    unfold Beam.z
    rw [h₃,h₁,hz]
    congr 1
    ring
  unfold Beam.kick
  rw [h₄,h₃,div_eq_iff hp.ne']
  linarith only [h₁,h₂]

theorem snell_inactive (hq : b.qx^2+b.qy^2 < 1)
    (hr : s.Range) (h : s.count = 0) (t G : ℝ) :
    b.step s t G = b.plate s.n 3 G := by
  have hd : s.n = 1 ∨ s.r = 0 := by
    unfold Lens.count at h
    split at h
    · contradiction
    · rename_i hn
      by_cases hm : 1 < s.n
      · exact Or.inr (le_antisymm (le_of_not_gt (fun ht => hn ⟨hm,ht⟩)) hr.rlo)
      · exact Or.inl (le_antisymm (le_of_not_gt hm) hr.nlo)
  rcases hd with h₁|h₁
  · have hk : b.kick s t = 0 := by simp [Beam.kick,h₁]
    unfold Beam.step Beam.plate Beam.shift
    simp only [hk,h₁,zero_mul,add_zero,sub_zero]
    congr 1 <;> ring
  · have hp : 0 < b.z s.n := axial_pos hq hr.nlo
    have hk := straight_kick hq hr h₁ t
    have hl : b.depth s t = 3 := by
      simp only [Beam.depth,Beam.inc,h₁,zero_mul,add_zero,sub_zero]
      field_simp
    unfold Beam.step Beam.plate Beam.shift
    simp only [hl,hk,h₁,zero_mul,mul_zero,add_zero,sub_sub_cancel]
    congr 1 <;> ring

theorem snell_post {A m₂ m₃ d₂ d₃ : ℝ}
    (hp : (b.pack s A m₂ m₃ d₂ d₃).Prior) (t G : ℝ) :
    (b.step s t G).qx^2+(b.step s t G).qy^2 < 1 := by
  let o := b.pack s A m₂ m₃ d₂ d₃
  change o.outgoing t o.qx (cos t)^2+o.outgoing t o.qy (sin t)^2 < 1
  rw [snell_outgoing,snell_outgoing]
  nlinarith only [snell_transmitted_sq hp (le_refl 1) t,(snell_margins hp).Zlo 1 le_rfl t]

private theorem shift_coord (x q u h k ℓ G H₂ H₃ d₂ d₃ G₂ G₃ A : ℝ)
    (hA : A=G+G₂+G₃) (ha : 0<A) :
    x+ℓ*q/h+(3+G-ℓ)*u/(h-k)+(d₂/H₂+G₂/(h-k))*u+(d₃/H₃+G₃/(h-k))*u =
    x+ℓ*q/h+(3+A-ℓ)*u/(h-k)+A*(d₂/A)*u/H₂+A*(d₃/A)*u/H₃ := by
  rw [mul_div_cancel₀ _ ha.ne',mul_div_cancel₀ _ ha.ne',hA]
  ring

theorem snell_step_screen (s : Lens) (b : Beam) (t G G₂ G₃ m₂ m₃ d₂ d₃ : ℝ)
    {A : ℝ} (hA : A=G+G₂+G₃) (hp : (b.pack s A m₂ m₃ d₂ d₃).Prior) :
    (((b.step s t G).plate m₂ d₂ G₂).plate m₃ d₃ G₃).spot =
      (b.pack s A m₂ m₃ d₂ d₃).screen t := by
  let o := b.pack s A m₂ m₃ d₂ d₃
  have ha : 0 < A := by
    have : 20 ≤ A := hp.Ale
    linarith
  have hd : o.depth t = b.depth s t := by
    unfold o Optic.depth
    simp only [Beam.pack,Optic.h,Beam.z,add_sub_cancel_right]
    rfl
  have hh : (b.step s t G).z 1 = b.z s.n-b.kick s t := by
    change o.outgoingZ 1 t = o.h-o.kick t
    rw [snell_axial hp]
    unfold Optic.outgoingZ Optic.Z
    rw [snell_outgoing,snell_outgoing]
  have hz (m : ℝ) : (b.step s t G).z m = o.outgoingZ m t := rfl
  change _ = o.screen t
  unfold Optic.screen Optic.flight
  rw [hd]
  change ((b.step s t G).x+(d₂/(b.step s t G).z m₂+G₂/(b.step s t G).z 1)*(b.step s t G).qx+
            (d₃/(b.step s t G).z m₃+G₃/(b.step s t G).z 1)*(b.step s t G).qx,
          (b.step s t G).y+(d₂/(b.step s t G).z m₂+G₂/(b.step s t G).z 1)*(b.step s t G).qy+
            (d₃/(b.step s t G).z m₃+G₃/(b.step s t G).z 1)*(b.step s t G).qy) = _
  rw [hh,hz m₂,hz m₃]
  have hx : o.px-3*o.qx/o.h = b.x := add_sub_cancel_right _ _
  have hy : o.py-3*o.qy/o.h = b.y := add_sub_cancel_right _ _
  rw [hx,hy]
  exact Prod.ext
    (shift_coord b.x b.qx (b.step s t G).qx (b.z s.n) (b.kick s t)
      (b.depth s t) G (o.outgoingZ m₂ t) (o.outgoingZ m₃ t) d₂ d₃ G₂ G₃ A hA ha)
    (shift_coord b.y b.qy (b.step s t G).qy (b.z s.n) (b.kick s t)
      (b.depth s t) G (o.outgoingZ m₂ t) (o.outgoingZ m₃ t) d₂ d₃ G₂ G₃ A hA ha)

end
end PhaseScan

#print axioms PhaseScan.snell_pre_axial
#print axioms PhaseScan.snell_inactive
#print axioms PhaseScan.snell_post
#print axioms PhaseScan.snell_step_screen
