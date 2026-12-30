import Train

/- The upper verifier subtracts a selected anchor from every physical
   target. The spectral lower test centers the same drawing at a different
   point. A competing design may select any one common translation. -/
namespace PhaseScan
variable {T : Type*} {m n : ℕ} {z : Fin m → Spot} {w : Train T}
variable {a c : Spot} {e u : ℝ} {f : T → Spot}

def anchored (z : Fin m → Spot) (a : Spot) (i : Fin m) : Spot :=
  ((z i).1-a.1,(z i).2-a.2)

def changeOrigin (f : T → Spot) (a c : Spot) (t : T) : Spot :=
  ((f t).1+a.1-c.1,(f t).2+a.2-c.2)

private theorem registered_within (i : Fin m) (t : T)
    (h : Within (anchored z a i) (f t) e) :
    Within (anchored z c i) (changeOrigin f a c t) e := by
  unfold Within anchored changeOrigin at *
  dsimp only at *
  linarith only [h]

private theorem registered_within_symm (i : Fin m) (t : T)
    (h : Within (f t) (anchored z a i) e) :
    Within (changeOrigin f a c t) (anchored z c i) e := by
  unfold Within anchored changeOrigin at *
  dsimp only at *
  linarith only [h]

theorem registered_coverage (c : Spot) (h : ScanCovers (anchored z a) f e) :
    ScanCovers (anchored z c) (changeOrigin f a c) e := by
  constructor
  · intro i
    obtain ⟨t,ht⟩ := h.1 i
    exact ⟨t,registered_within i t ht⟩
  · intro t
    obtain ⟨i,hi⟩ := h.2 t
    exact ⟨i,registered_within_symm i t hi⟩

theorem registered_support (a c : Spot) (h : SupportedTrace f) :
    SupportedTrace (changeOrigin f a c) := by
  intro t
  obtain ⟨u,v,hunit,hh⟩ := h t
  refine ⟨u,v,hunit,?_⟩
  intro s
  simp only [changeOrigin]
  linarith only [hh s]

private theorem coverage_mono (he : 0 ≤ e) (hu : e ≤ u) (h : ScanCovers z f e) :
    ScanCovers z f u := by
  have hsq := pow_le_pow_left₀ he hu 2
  constructor
  · intro i
    obtain ⟨t,ht⟩ := h.1 i
    exact ⟨t,le_trans ht hsq⟩
  · intro t
    obtain ⟨i,hi⟩ := h.2 t
    exact ⟨i,le_trans hi hsq⟩

theorem train_registered_lower (sc : SpectralCertificate (anchored z c) u)
    (he : 0 ≤ e) (hu : e ≤ u) (p : w.Prior) (h : ScanCovers (anchored z a) w.trace e) :
    2 ≤ w.count := by
  by_contra! hn
  have h' := registered_coverage c (coverage_mono he hu h)
  apply spectral_no_support sc _ h'
  apply registered_support
  rcases (show w.count=0 ∨ w.count=1 by omega) with hz|ho
  · intro i
    refine ⟨1,0,by norm_num,?_⟩
    intro j
    rw [train_zero_constant p hz j i]
  · exact train_one_supported p ho

/-- The upper cell enclosure may use a smaller tolerance than the desired
    comparison. The exclusion may use a larger one. The original radius
    used to set the comparison need not be centered at either origin. -/
theorem train_registered_exact {l : ℝ}
    (allowed : Train T → Prop) (prior : ∀ q, allowed q → q.Prior)
    (hw : allowed w) (two : w.count=2)
    (sc : SpectralCertificate (anchored z c) u)
    (cells : ScanCells (anchored z a) w.trace n l) (hl : l ≤ e) (hu : e ≤ u) :
    allowed w ∧ ScanCovers (anchored z a) w.trace e ∧ w.count=2 ∧
      ∀ q, allowed q → ∀ b, ScanCovers (anchored z b) q.trace e → w.count ≤ q.count := by
  have hpos : 0 ≤ l := by
    linarith only [cells.hround,cells.hahead,cells.hpad,cells.forwardBudget]
  refine ⟨hw,coverage_mono hpos hl (cell_scan_covers cells),two,?_⟩
  intro q hq b fit
  rw [two]
  exact train_registered_lower sc (hpos.trans hl) hu (prior q hq) fit

end PhaseScan

#print axioms PhaseScan.registered_coverage
#print axioms PhaseScan.registered_support
#print axioms PhaseScan.train_registered_lower
#print axioms PhaseScan.train_registered_exact
