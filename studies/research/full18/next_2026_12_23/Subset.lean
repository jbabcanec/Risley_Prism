import Registration

/- A spectral exclusion may use a few actual target points with their own
   center. Every target point must be visited, but the intermediate trace
   need not stay near the chosen subset. The positive fit still uses every
   point and every time cell in the original drawing. -/
namespace PhaseScan

variable {T : Type*} {m n k : ℕ} {z : Fin m → Spot} {v : Fin k → Spot}
variable {w : Train T} {a c : Spot} {e u : ℝ}

private theorem forward_exclusion {f : T → Spot} {r : Fin k → Spot}
    (sc : SpectralCertificate r u) (support : SupportedTrace f)
    (hits : ∀ i, ∃ t, Within (r i) (f t) u) : False := by
  let image : ℝ → ℝ → Prop := fun x y => ∃ t, f t = (x,y)
  have line : ∀ x y, image x y → ∃ d h : ℝ, d^2+h^2=1 ∧
      ∀ s t, image s t → s*d+t*h ≤ x*d+y*h := by
    rintro x y ⟨i,hi⟩
    obtain ⟨d,h,unit,hline⟩ := support i
    refine ⟨d,h,unit,?_⟩
    rintro s t ⟨j,hj⟩
    simpa only [hi,hj] using hline j
  apply svd_support_exclusion sc.weight sc.hw sc.sumOne (fun i => (r i).1)
    (fun i => (r i).2) sc.centerX sc.centerY sc.xx sc.xy sc.yy sc.Rpos sc.upper
    sc.test sc.Lpos sc.dpos sc.epos sc.outer sc.inner image line
  intro i
  obtain ⟨t,ht⟩ := hits i
  exact ⟨(f t).1,(f t).2,⟨t,rfl⟩,ht⟩

theorem subset_lower (sub : ∀ i, ∃ j, z j = v i)
    (sc : SpectralCertificate (anchored v c) u) (he : 0 ≤ e) (hu : e ≤ u)
    (p : w.Prior) (cov : ScanCovers (anchored z a) w.trace e) :
    2 ≤ w.count := by
  by_contra! hn
  have hs : SupportedTrace w.trace := by
    rcases (show w.count=0 ∨ w.count=1 by omega) with hz|ho
    · intro t
      refine ⟨1,0,by norm_num,?_⟩
      intro s
      rw [train_zero_constant p hz s t]
    · exact train_one_supported p ho
  apply forward_exclusion sc (registered_support a c hs)
  intro i
  obtain ⟨j,hj⟩ := sub i
  obtain ⟨t,ht⟩ := (registered_coverage c cov).1 j
  have h : anchored z c j = anchored v c i := by unfold anchored; rw [hj]
  rw [h] at ht
  exact ⟨t,le_trans ht (pow_le_pow_left₀ he hu 2)⟩

theorem subset_exact {l : ℝ}
    (allowed : Train T → Prop) (prior : ∀ q, allowed q → q.Prior)
    (hw : allowed w) (two : w.count=2)
    (sub : ∀ i, ∃ j, z j = v i)
    (sc : SpectralCertificate (anchored v c) u)
    (cells : ScanCells (anchored z a) w.trace n l) (hl : l ≤ e) (hu : e ≤ u) :
    allowed w ∧ ScanCovers (anchored z a) w.trace e ∧ w.count=2 ∧
      ∀ q, allowed q → ∀ b, ScanCovers (anchored z b) q.trace e → w.count ≤ q.count := by
  have hpos : 0 ≤ l := by
    linarith only [cells.hround,cells.hahead,cells.hpad,cells.forwardBudget]
  have hsq := pow_le_pow_left₀ hpos hl 2
  have h := cell_scan_covers cells
  refine ⟨hw,⟨?_,?_⟩,two,?_⟩
  · intro i
    obtain ⟨t,ht⟩ := h.1 i
    exact ⟨t,le_trans ht hsq⟩
  · intro t
    obtain ⟨i,hi⟩ := h.2 t
    exact ⟨i,le_trans hi hsq⟩
  · intro q hq b fit
    rw [two]
    exact subset_lower sub sc (hpos.trans hl) hu (prior q hq) fit

end PhaseScan

#print axioms PhaseScan.subset_lower
#print axioms PhaseScan.subset_exact
