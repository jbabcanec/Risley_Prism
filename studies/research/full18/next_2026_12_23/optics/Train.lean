import SnellSlots
import SnellBridge
import Launch

/- The three slots are updated independently, at entirely arbitrary phases.
   The only shape information used in the count theorem is the target-side
   spectral witness. Additional admissibility guards can restrict these rays. -/
namespace PhaseScan
open Real
noncomputable section
variable {T P : Type*}

structure Train (T : Type*) where
  x : ℝ
  y : ℝ
  tx : ℝ
  ty : ℝ
  fz : ℝ
  a : Lens
  b : Lens
  c : Lens
  G : ℝ
  D : ℝ
  α : T → ℝ
  β : T → ℝ
  γ : T → ℝ

namespace Train
variable (w : Train T)

structure Prior : Prop where
  sx : |w.x| ≤ 5
  sy : |w.y| ≤ 5
  tx : |w.tx| ≤ 0.0352
  ty : |w.ty| ≤ 0.0352
  forward : 0 < w.fz
  unit : w.fz^2*(1+(w.tx^2+w.ty^2)) = 1
  a : w.a.Range
  b : w.b.Range
  c : w.c.Range
  glo : 0 ≤ w.G
  ghi : w.G ≤ 15
  dlo : 20 ≤ w.D

def source : Beam := ⟨w.x,w.y,w.tx*w.fz,w.ty*w.fz⟩
def entrance := w.source.shift (6/w.source.z 1)
def count := w.a.count + w.b.count + w.c.count
def trace (i : T) :=
  (((w.entrance.step w.a (w.α i) w.G).step w.b (w.β i) w.G).step w.c (w.γ i) w.D).spot

end Train

variable {w : Train T} {b : Beam} {s : Lens}

theorem train_launch (p : w.Prior) :
    w.entrance.spot = (w.x+6*w.tx,w.y+6*w.ty) := by
  have hs : w.source.z 1 = w.fz := by
    have he : 1^2-(w.source.qx^2+w.source.qy^2) = w.fz^2 := by
      unfold Train.source
      dsimp only
      linarith only [p.unit]
    unfold Beam.z
    rw [he,sqrt_sq p.forward.le]
  unfold Train.entrance
  rw [hs]
  have hz := p.forward
  simp only [Beam.spot,Beam.shift,Train.source]
  congr 1 <;> field_simp

private theorem launch_bound (p : w.Prior) :
    w.source.qx^2+w.source.qy^2 ≤ (0.05:ℝ)^2 :=
  snell_q_bound p.tx p.ty p.unit

private def Before (w : Train T) (b : Beam) (B : ℝ) : Prop :=
  ∃ d, 0 ≤ d ∧ d ≤ B/0.998 ∧ b = w.source.shift d

private theorem travel {q : Beam} {m a : ℝ} (hq : q.qx^2+q.qy^2 ≤ (0.05:ℝ)^2)
    (hm : 1 ≤ m) (ha : 0 ≤ a) :
    0 ≤ a/q.z m ∧ a/q.z m ≤ a/0.998 := by
  have h := snell_pre_axial hq hm
  exact ⟨div_nonneg ha (by linarith only [h]),div_le_div_of_nonneg_left ha (by norm_num) h⟩

private theorem before_first (p : w.Prior) : Before w w.entrance 6 :=
  ⟨_,(travel (launch_bound p) (le_refl 1) (show (0:ℝ) ≤ 6 by norm_num)).1,
    (travel (launch_bound p) (le_refl 1) (by norm_num)).2,rfl⟩

private theorem before_more {B : ℝ} (p : w.Prior) (h : Before w b B) (hr : s.Range) :
    Before w (b.plate s.n 3 w.G) (B+18) := by
  obtain ⟨d,hd,hd',rfl⟩ := h
  have h₁ := travel (launch_bound p) hr.nlo (show (0:ℝ) ≤ 3 by norm_num)
  have h₂ := travel (launch_bound p) (le_refl 1) p.glo
  refine ⟨d+(3/w.source.z s.n+w.G/w.source.z 1),?_,?_,?_⟩
  · exact add_nonneg hd (add_nonneg h₁.1 h₂.1)
  · refine (add_le_add hd' (add_le_add h₁.2 h₂.2)).trans ?_
    rw [← add_div,← add_div]
    exact div_le_div_of_nonneg_right (by linarith only [p.ghi]) (by norm_num)
  · unfold Beam.plate Beam.shift Beam.z
    dsimp only
    congr 1 <;> ring

private theorem packed {B A m₂ m₃ d₂ d₃ : ℝ}
    (p : w.Prior) (h : Before w b B) (hb : B ≤ 42)
    (hr : s.Range) (hc : s.count=1) (ha : 20 ≤ A)
    (h₂ : 1 ≤ m₂) (h₂' : m₂ ≤ 1.55) (h₃ : 1 ≤ m₃) (h₃' : m₃ ≤ 1.55)
    (hd₂ : 0 ≤ d₂) (hd₃ : 0 ≤ d₃) (hd : d₂+d₃ ≤ 6) :
    (b.pack s A m₂ m₃ d₂ d₃).Prior := by
  have hp : 1 < s.n ∧ 0 < s.r := by
    unfold Lens.count at hc
    split at hc
    · assumption
    · contradiction
  obtain ⟨d,hd₁,hu,rfl⟩ := h
  have hA : 0 ≤ A := by linarith only [ha]
  have hq := launch_bound p
  refine ⟨hp.2,hr.rhi,hp.1,hr.nhi,ha,hq,?_,h₂,h₂',h₃,h₃',
    div_nonneg hd₂ hA,div_nonneg hd₃ hA,?_⟩
  · have ht := travel hq hr.nlo (show (0:ℝ) ≤ 3 by norm_num)
    have hz := snell_p_bound p.sx p.sy hq (add_nonneg hd₁ ht.1)
      (by
        refine (add_le_add hu ht.2).trans ?_
        rw [← add_div]
        exact div_le_div_of_nonneg_right (by linarith only [hb]) (by norm_num))
    change (w.x+d*w.source.qx+3*w.source.qx/w.source.z s.n)^2+
      (w.y+d*w.source.qy+3*w.source.qy/w.source.z s.n)^2 ≤ _
    convert hz using 1
    ring
  · change d₂/A + d₃/A ≤ _
    rw [← add_div]
    exact div_le_div_of_nonneg_right hd hA

private theorem no_plate (b : Beam) : b.plate 1 0 0 = b := by
  simp [Beam.plate,Beam.shift]

private theorem first_active (p : w.Prior) (ha : w.a.count=1)
    (hb : w.b.count=0) (hc : w.c.count=0) : SnellOne w.trace := by
  have hp : (w.entrance.pack w.a (w.G+w.G+w.D) w.b.n w.c.n 3 3).Prior :=
    packed p (before_first p) (by norm_num) p.a ha
      (by linarith only [p.glo,p.dlo]) p.b.nlo p.b.nhi p.c.nlo p.c.nhi
      (by norm_num) (by norm_num) (by norm_num)
  refine ⟨_,hp,w.α,?_⟩
  intro i
  have hq := snell_post hp (w.α i) w.G
  unfold Train.trace
  rw [snell_inactive hq p.b hb]
  have hq' : ((w.entrance.step w.a (w.α i) w.G).plate w.b.n 3 w.G).qx^2+
      ((w.entrance.step w.a (w.α i) w.G).plate w.b.n 3 w.G).qy^2 < 1 := hq
  rw [snell_inactive hq' p.c hc]
  exact snell_step_screen _ _ _ _ _ _ _ _ _ _ rfl hp

private theorem second_active (p : w.Prior) (ha : w.a.count=0)
    (hb : w.b.count=1) (hc : w.c.count=0) : SnellOne w.trace := by
  have hp : ((w.entrance.plate w.a.n 3 w.G).pack w.b (w.G+w.D+0) w.c.n 1 3 0).Prior :=
    packed p (before_more p (before_first p) p.a) (by norm_num) p.b hb
      (by linarith only [p.glo,p.dlo]) p.c.nlo p.c.nhi (by norm_num) (by norm_num)
      (by norm_num) (by norm_num) (by norm_num)
  refine ⟨_,hp,w.β,?_⟩
  intro i
  have hq : w.entrance.qx^2+w.entrance.qy^2 < 1 :=
    (launch_bound p).trans_lt (by norm_num)
  unfold Train.trace
  rw [snell_inactive hq p.a ha, snell_inactive (snell_post hp (w.β i) w.G) p.c hc]
  have he := snell_step_screen _ _ (w.β i) w.G w.D 0 _ _ _ _ rfl hp
  rw [no_plate] at he
  exact he

private theorem third_active (p : w.Prior) (ha : w.a.count=0)
    (hb : w.b.count=0) (hc : w.c.count=1) : SnellOne w.trace := by
  have hp : (((w.entrance.plate w.a.n 3 w.G).plate w.b.n 3 w.G).pack w.c
      (w.D+0+0) 1 1 0 0).Prior :=
    packed p (before_more p (before_more p (before_first p) p.a) p.b) (by norm_num) p.c hc
      (by linarith only [p.dlo]) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      (by norm_num) (by norm_num) (by norm_num)
  refine ⟨_,hp,w.γ,?_⟩
  intro i
  have hq : w.entrance.qx^2+w.entrance.qy^2 < 1 :=
    (launch_bound p).trans_lt (by norm_num)
  have hq' : (w.entrance.plate w.a.n 3 w.G).qx^2+
      (w.entrance.plate w.a.n 3 w.G).qy^2 < 1 := hq
  unfold Train.trace
  rw [snell_inactive hq p.a ha,snell_inactive hq' p.b hb]
  have he := snell_step_screen _ _ (w.γ i) w.D 0 0 _ _ _ _ rfl hp
  rw [no_plate,no_plate] at he
  exact he

private theorem lens_binary (s : Lens) : s.count=0 ∨ s.count=1 := by
  unfold Lens.count
  split <;> simp

theorem train_one (p : w.Prior) (h : w.count=1) : SnellOne w.trace := by
  unfold Train.count at h
  rcases lens_binary w.a with ha|ha <;> rcases lens_binary w.b with hb|hb <;>
    rcases lens_binary w.c with hc|hc <;> try omega
  · exact third_active p ha hb hc
  · exact second_active p ha hb hc
  · exact first_active p ha hb hc

theorem train_one_supported (p : w.Prior) (h : w.count=1) :
    ∀ t, ∃ u v : ℝ, u^2+v^2=1 ∧
      ∀ s, (w.trace s).1*u+(w.trace s).2*v ≤ (w.trace t).1*u+(w.trace t).2*v :=
  snell_one_supported (train_one p h)

theorem train_zero_constant (p : w.Prior) (h : w.count=0) (i j : T) :
    w.trace i = w.trace j := by
  unfold Train.count at h
  have h₁ : w.entrance.qx^2+w.entrance.qy^2 < 1 :=
    (launch_bound p).trans_lt (by norm_num)
  have h₂ : (w.entrance.plate w.a.n 3 w.G).qx^2+
      (w.entrance.plate w.a.n 3 w.G).qy^2 < 1 := h₁
  have h₃ : ((w.entrance.plate w.a.n 3 w.G).plate w.b.n 3 w.G).qx^2+
      ((w.entrance.plate w.a.n 3 w.G).plate w.b.n 3 w.G).qy^2 < 1 := h₁
  have ha : w.a.count=0 := by omega
  have hb : w.b.count=0 := by omega
  have hc : w.c.count=0 := by omega
  simp only [Train.trace,snell_inactive h₁ p.a ha,snell_inactive h₂ p.b hb,
    snell_inactive h₃ p.c hc]

theorem train_spectral_lower {m : ℕ} {z : Fin m → Spot} {e : ℝ}
    (sc : SpectralCertificate z e) (p : w.Prior) (covers : ScanCovers z w.trace e) :
    2 ≤ w.count := by
  by_contra! hn
  apply spectral_no_support sc _ covers
  rcases (show w.count=0 ∨ w.count=1 by omega) with hz|ho
  · intro i
    refine ⟨1,0,by norm_num,?_⟩
    intro j
    rw [train_zero_constant p hz j i]
  · exact train_one_supported p ho

/-- Direct minimum over any restricted physical family, including a possible
    zero count. There is no comparison-oracle or abstract error hypothesis. -/
theorem train_exact {m n : ℕ} {z : Fin m → Spot} {e : ℝ}
    (allowed : Train T → Prop) (prior : ∀ q, allowed q → q.Prior)
    (hw : allowed w) (two : w.count = 2) (sc : SpectralCertificate z e)
    (cells : ScanCells z w.trace n e) :
    allowed w ∧ ScanCovers z w.trace e ∧ w.count=2 ∧
      ∀ q, allowed q → ScanCovers z q.trace e → w.count ≤ q.count := by
  refine ⟨hw,cell_scan_covers cells,two,?_⟩
  intro q hq covers
  rw [two]
  exact train_spectral_lower sc (prior q hq) covers

theorem train_minimum_two {m n : ℕ} {z : Fin m → Spot} {e : ℝ} (M : ScannerModel P)
    (hardware : P → Train T) (p : P)
    (prior : ∀ q, M.admissible q → (hardware q).Prior)
    (count : ∀ q, M.admissible q → M.count q = (hardware q).count)
    (fit : ∀ q, M.admissible q → (M.error q ≤ e ↔ ScanCovers z (hardware q).trace e))
    (admissible : M.admissible p) (two : M.count p = 2)
    (sc : SpectralCertificate z e) (cells : ScanCells z (hardware p).trace n e) :
    CountResult M e e (some p) :=
  snell_minimum_two M (fun q => (hardware q).trace) p fit
    (fun q h h1 => train_one (prior q h) ((count q h).symm.trans h1)) admissible two sc cells

end
end PhaseScan

#print axioms PhaseScan.train_launch
#print axioms PhaseScan.train_one
#print axioms PhaseScan.train_one_supported
#print axioms PhaseScan.train_zero_constant
#print axioms PhaseScan.train_spectral_lower
#print axioms PhaseScan.train_exact
#print axioms PhaseScan.train_minimum_two
