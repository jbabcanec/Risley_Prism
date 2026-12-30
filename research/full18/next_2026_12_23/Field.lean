import Subset
import Mathlib.Tactic.FinCases
import Mathlib.Data.Fin.VecNotation

namespace PhaseScan
noncomputable section

-- D1 zero-based rows 334, 1776, 4028, 2195
def ptsD1 : Fin 4 → Spot := ![(-361242597/100000000, 470003809/100000000), (594302337/100000000, 3884329/5000000), (-236944069/100000000, -547690389/100000000), (-3884329/50000000, -3884329/50000000)]

def centerD1 : Spot := (-3884329/300000000, 0)

def proofD1 : SpectralCertificate (anchored ptsD1 centerD1) (3/10) where
  weight := ![1/3,1/3,1/3,0]
  a := 202435854055493497/11250000000000000
  b := 256496200264097/1250000000000000
  c := 263451773694788101/15000000000000000
  L := 6007/1000
  d := 51/500
  R := 149/250
  hw := by intro i; fin_cases i <;> norm_num
  sumOne := by norm_num [Fin.sum_univ_succ]
  centerX := by norm_num [Fin.sum_univ_succ, anchored, ptsD1, centerD1]
  centerY := by norm_num [Fin.sum_univ_succ, anchored, ptsD1, centerD1]
  xx := by norm_num [Fin.sum_univ_succ, anchored, ptsD1, centerD1]
  xy := by norm_num [Fin.sum_univ_succ, anchored, ptsD1, centerD1]
  yy := by norm_num [Fin.sum_univ_succ, anchored, ptsD1, centerD1]
  Rpos := by norm_num
  upper := by norm_num
  test := by norm_num
  Lpos := by norm_num
  dpos := by norm_num
  epos := by norm_num
  outer := by intro i; fin_cases i <;> norm_num [anchored, ptsD1, centerD1]
  inner := by
    have h : ptsD1 3 = (-3884329/50000000, -3884329/50000000) := rfl
    exact ⟨3, by norm_num [anchored, h, centerD1]⟩

theorem field_D1 {T : Type*} {m : ℕ} {w : Train T} {z : Fin m → Spot} {a : Spot} {e : ℝ}
    (sub : ∀ i, ∃ j, z j = ptsD1 i)
    (he : 0 ≤ e) (budget : 400 * e^2 ≤ (17999998053827513/500000000000000 : ℝ))
    (p : w.Prior) (cov : ScanCovers (anchored z a) w.trace e) : 2 ≤ w.count := by
  have upper : e ≤ (3/10 : ℝ) := by
    by_contra! h
    have sq : (3/10 : ℝ)^2 < e^2 := pow_lt_pow_left₀ h (by norm_num) (by decide)
    linarith only [sq, budget]
  exact subset_lower sub proofD1 he upper p cov

-- D2 zero-based rows 97, 3374, 3901, 2481
def ptsD2 : Fin 4 → Spot := ![(17797193/10000000, 54939161/10000000), (-773791/156250, -62677071/20000000), (14702029/5000000, -98271457/20000000), (-773791/10000000, -8511701/10000000)]

def centerD2 : Spot := (-773791/10000000, -8511701/10000000)

def proofD2 : SpectralCertificate (anchored ptsD2 centerD2) (3/10) where
  weight := ![1/3,1/3,1/3,0]
  a := 605338789309491/50000000000000
  b := 355060239426833/100000000000000
  c := 12394775744308381/600000000000000
  L := 1653/250
  d := 1/1000
  R := 2779/250
  hw := by intro i; fin_cases i <;> norm_num
  sumOne := by norm_num [Fin.sum_univ_succ]
  centerX := by norm_num [Fin.sum_univ_succ, anchored, ptsD2, centerD2]
  centerY := by norm_num [Fin.sum_univ_succ, anchored, ptsD2, centerD2]
  xx := by norm_num [Fin.sum_univ_succ, anchored, ptsD2, centerD2]
  xy := by norm_num [Fin.sum_univ_succ, anchored, ptsD2, centerD2]
  yy := by norm_num [Fin.sum_univ_succ, anchored, ptsD2, centerD2]
  Rpos := by norm_num
  upper := by norm_num
  test := by norm_num
  Lpos := by norm_num
  dpos := by norm_num
  epos := by norm_num
  outer := by intro i; fin_cases i <;> norm_num [anchored, ptsD2, centerD2]
  inner := by
    have h : ptsD2 3 = (-773791/10000000, -8511701/10000000) := rfl
    exact ⟨3, by norm_num [anchored, h, centerD2]⟩

theorem field_D2 {T : Type*} {m : ℕ} {w : Train T} {z : Fin m → Spot} {a : Spot} {e : ℝ}
    (sub : ∀ i, ∃ j, z j = ptsD2 i)
    (he : 0 ≤ e) (budget : 400 * e^2 ≤ (287999958118561/8000000000000 : ℝ))
    (p : w.Prior) (cov : ScanCovers (anchored z a) w.trace e) : 2 ≤ w.count := by
  have upper : e ≤ (3/10 : ℝ) := by
    by_contra! h
    have sq : (3/10 : ℝ)^2 < e^2 := pow_lt_pow_left₀ h (by norm_num) (by decide)
    linarith only [sq, budget]
  exact subset_lower sub proofD2 he upper p cov

-- D3 zero-based rows 1369, 2137, 8443, 4212
def ptsD3 : Fin 4 → Spot := ![(-58043439/12500000, 5617107/1562500), (260259291/50000000, 58043439/25000000), (-20596059/25000000, -5617107/1000000), (-1872369/25000000, 5617107/50000000)]

def centerD3 : Spot := (-4368861/50000000, 624123/6250000)

def proofD3 : SpectralCertificate (anchored ptsD3 centerD3) (301/1000) where
  weight := ![1/3,1/3,1/3,0]
  a := 20546513545497363/1250000000000000
  b := 19086946437321/1250000000000000
  c := 5191259901432183/312500000000000
  L := 1153/200
  d := 9/500
  R := 89/500
  hw := by intro i; fin_cases i <;> norm_num
  sumOne := by norm_num [Fin.sum_univ_succ]
  centerX := by norm_num [Fin.sum_univ_succ, anchored, ptsD3, centerD3]
  centerY := by norm_num [Fin.sum_univ_succ, anchored, ptsD3, centerD3]
  xx := by norm_num [Fin.sum_univ_succ, anchored, ptsD3, centerD3]
  xy := by norm_num [Fin.sum_univ_succ, anchored, ptsD3, centerD3]
  yy := by norm_num [Fin.sum_univ_succ, anchored, ptsD3, centerD3]
  Rpos := by norm_num
  upper := by norm_num
  test := by norm_num
  Lpos := by norm_num
  dpos := by norm_num
  epos := by norm_num
  outer := by intro i; fin_cases i <;> norm_num [anchored, ptsD3, centerD3]
  inner := by
    have h : ptsD3 3 = (-1872369/25000000, 5617107/50000000) := rfl
    exact ⟨3, by norm_num [anchored, h, centerD3]⟩

theorem field_D3 {T : Type*} {m : ℕ} {w : Train T} {z : Fin m → Spot} {a : Spot} {e : ℝ}
    (sub : ∀ i, ∃ j, z j = ptsD3 i)
    (he : 0 ≤ e) (budget : 400 * e^2 ≤ (11250002041964649/312500000000000 : ℝ))
    (p : w.Prior) (cov : ScanCovers (anchored z a) w.trace e) : 2 ≤ w.count := by
  have upper : e ≤ (301/1000 : ℝ) := by
    by_contra! h
    have sq : (301/1000 : ℝ)^2 < e^2 := pow_lt_pow_left₀ h (by norm_num) (by decide)
    linarith only [sq, budget]
  exact subset_lower sub proofD3 he upper p cov

-- D4 zero-based rows 287, 3761, 7411, 3847
def ptsD4 : Fin 4 → Spot := ![(-5659929/2000000, 115085223/25000000), (35846217/6250000, -1886643/25000000), (-133951653/50000000, -62259219/12500000), (1886643/25000000, -1886643/12500000)]

def centerD4 : Spot := (1886643/25000000, -1886643/12500000)

def proofD4 : SpectralCertificate (anchored ptsD4 centerD4) (3/10) where
  weight := ![1/3,1/3,1/3,0]
  a := 20026493573896557/1250000000000000
  b := -34407744158007/1250000000000000
  c := 4785049385835939/312500000000000
  L := 5661/1000
  d := 1/1000
  R := 89/125
  hw := by intro i; fin_cases i <;> norm_num
  sumOne := by norm_num [Fin.sum_univ_succ]
  centerX := by norm_num [Fin.sum_univ_succ, anchored, ptsD4, centerD4]
  centerY := by norm_num [Fin.sum_univ_succ, anchored, ptsD4, centerD4]
  xx := by norm_num [Fin.sum_univ_succ, anchored, ptsD4, centerD4]
  xy := by norm_num [Fin.sum_univ_succ, anchored, ptsD4, centerD4]
  yy := by norm_num [Fin.sum_univ_succ, anchored, ptsD4, centerD4]
  Rpos := by norm_num
  upper := by norm_num
  test := by norm_num
  Lpos := by norm_num
  dpos := by norm_num
  epos := by norm_num
  outer := by intro i; fin_cases i <;> norm_num [anchored, ptsD4, centerD4]
  inner := by
    have h : ptsD4 3 = (1886643/25000000, -1886643/12500000) := rfl
    exact ⟨3, by norm_num [anchored, h, centerD4]⟩

theorem field_D4 {T : Type*} {m : ℕ} {w : Train T} {z : Fin m → Spot} {a : Spot} {e : ℝ}
    (sub : ∀ i, ∃ j, z j = ptsD4 i)
    (he : 0 ≤ e) (budget : 400 * e^2 ≤ (17999996090383593/500000000000000 : ℝ))
    (p : w.Prior) (cov : ScanCovers (anchored z a) w.trace e) : 2 ≤ w.count := by
  have upper : e ≤ (3/10 : ℝ) := by
    by_contra! h
    have sq : (3/10 : ℝ)^2 < e^2 := pow_lt_pow_left₀ h (by norm_num) (by decide)
    linarith only [sq, budget]
  exact subset_lower sub proofD4 he upper p cov

-- S1 zero-based rows 1868, 3595, 12567, 6812
def ptsS1 : Fin 4 → Spot := ![(-109836447/25000000, 96288339/25000000), (35321853/6250000, 20806023/12500000), (-6290193/5000000, -1451583/250000), (483861/6250000, -3387027/25000000)]

def centerS1 : Spot := (0, -483861/5000000)

def proofS1 : SpectralCertificate (anchored ptsS1 centerS1) (301/1000) where
  weight := ![1/3,1/3,1/3,0]
  a := 5502556846445463/312500000000000
  b := -43780714389027/625000000000000
  c := 5342729924754327/312500000000000
  L := 148/25
  d := 87/1000
  R := 531/1000
  hw := by intro i; fin_cases i <;> norm_num
  sumOne := by norm_num [Fin.sum_univ_succ]
  centerX := by norm_num [Fin.sum_univ_succ, anchored, ptsS1, centerS1]
  centerY := by norm_num [Fin.sum_univ_succ, anchored, ptsS1, centerS1]
  xx := by norm_num [Fin.sum_univ_succ, anchored, ptsS1, centerS1]
  xy := by norm_num [Fin.sum_univ_succ, anchored, ptsS1, centerS1]
  yy := by norm_num [Fin.sum_univ_succ, anchored, ptsS1, centerS1]
  Rpos := by norm_num
  upper := by norm_num
  test := by norm_num
  Lpos := by norm_num
  dpos := by norm_num
  epos := by norm_num
  outer := by intro i; fin_cases i <;> norm_num [anchored, ptsS1, centerS1]
  inner := by
    have h : ptsS1 3 = (483861/6250000, -3387027/25000000) := rfl
    exact ⟨3, by norm_num [anchored, h, centerS1]⟩

theorem field_S1 {T : Type*} {m : ℕ} {w : Train T} {z : Fin m → Spot} {a : Spot} {e : ℝ}
    (sub : ∀ i, ∃ j, z j = ptsS1 i)
    (he : 0 ≤ e) (budget : 400 * e^2 ≤ (2812501186927173/78125000000000 : ℝ))
    (p : w.Prior) (cov : ScanCovers (anchored z a) w.trace e) : 2 ≤ w.count := by
  have upper : e ≤ (301/1000 : ℝ) := by
    by_contra! h
    have sq : (301/1000 : ℝ)^2 < e^2 := pow_lt_pow_left₀ h (by norm_num) (by decide)
    linarith only [sq, budget]
  exact subset_lower sub proofS1 he upper p cov

-- S2 zero-based rows 3931, 4188, 22830, 11561
def ptsS2 : Fin 4 → Spot := ![(-50620479/10000000, 38223627/12500000), (257234679/50000000, 73348041/25000000), (-1033071/25000000, -290292951/50000000), (1033071/10000000, 1033071/25000000)]

def centerS2 : Spot := (344357/25000000, 3099213/50000000)

def proofS2 : SpectralCertificate (anchored ptsS2 centerS2) (3/10) where
  weight := ![1/3,1/3,1/3,0]
  a := 21705558066135307/1250000000000000
  b := -61543924850031/1250000000000000
  c := 21522942181223847/1250000000000000
  L := 1179/200
  d := 23/250
  R := 177/1000
  hw := by intro i; fin_cases i <;> norm_num
  sumOne := by norm_num [Fin.sum_univ_succ]
  centerX := by norm_num [Fin.sum_univ_succ, anchored, ptsS2, centerS2]
  centerY := by norm_num [Fin.sum_univ_succ, anchored, ptsS2, centerS2]
  xx := by norm_num [Fin.sum_univ_succ, anchored, ptsS2, centerS2]
  xy := by norm_num [Fin.sum_univ_succ, anchored, ptsS2, centerS2]
  yy := by norm_num [Fin.sum_univ_succ, anchored, ptsS2, centerS2]
  Rpos := by norm_num
  upper := by norm_num
  test := by norm_num
  Lpos := by norm_num
  dpos := by norm_num
  epos := by norm_num
  outer := by intro i; fin_cases i <;> norm_num [anchored, ptsS2, centerS2]
  inner := by
    have h : ptsS2 3 = (1033071/10000000, 1033071/25000000) := rfl
    exact ⟨3, by norm_num [anchored, h, centerS2]⟩

theorem field_S2 {T : Type*} {m : ℕ} {w : Train T} {z : Fin m → Spot} {a : Spot} {e : ℝ}
    (sub : ∀ i, ∃ j, z j = ptsS2 i)
    (he : 0 ≤ e) (budget : 400 * e^2 ≤ (8999998582548753/250000000000000 : ℝ))
    (p : w.Prior) (cov : ScanCovers (anchored z a) w.trace e) : 2 ≤ w.count := by
  have upper : e ≤ (3/10 : ℝ) := by
    by_contra! h
    have sq : (3/10 : ℝ)^2 < e^2 := pow_lt_pow_left₀ h (by norm_num) (by decide)
    linarith only [sq, budget]
  exact subset_lower sub proofS2 he upper p cov

-- S3 zero-based rows 1114, 1240, 10733, 3595
def ptsS3 : Fin 4 → Spot := ![(20312439/5000000, 51264727/12500000), (-41592137/10000000, 49330209/12500000), (18377921/25000000, -35788583/6250000), (967259/5000000, 967259/1250000)]

def centerS3 : Spot := (10639849/50000000, 967259/1250000)

def proofS3 : SpectralCertificate (anchored ptsS3 centerS3) (301/1000) where
  weight := ![1/3,1/3,1/3,0]
  a := 42759268539720943/3750000000000000
  b := -2785251349862137/1875000000000000
  c := 4952077727517733/234375000000000
  L := 6521/1000
  d := 1/50
  R := 10171/1000
  hw := by intro i; fin_cases i <;> norm_num
  sumOne := by norm_num [Fin.sum_univ_succ]
  centerX := by norm_num [Fin.sum_univ_succ, anchored, ptsS3, centerS3]
  centerY := by norm_num [Fin.sum_univ_succ, anchored, ptsS3, centerS3]
  xx := by norm_num [Fin.sum_univ_succ, anchored, ptsS3, centerS3]
  xy := by norm_num [Fin.sum_univ_succ, anchored, ptsS3, centerS3]
  yy := by norm_num [Fin.sum_univ_succ, anchored, ptsS3, centerS3]
  Rpos := by norm_num
  upper := by norm_num
  test := by norm_num
  Lpos := by norm_num
  dpos := by norm_num
  epos := by norm_num
  outer := by intro i; fin_cases i <;> norm_num [anchored, ptsS3, centerS3]
  inner := by
    have h : ptsS3 3 = (967259/5000000, 967259/1250000) := rfl
    exact ⟨3, by norm_num [anchored, h, centerS3]⟩

theorem field_S3 {T : Type*} {m : ℕ} {w : Train T} {z : Fin m → Spot} {a : Spot} {e : ℝ}
    (sub : ∀ i, ∃ j, z j = ptsS3 i)
    (he : 0 ≤ e) (budget : 400 * e^2 ≤ (22500003262624969/625000000000000 : ℝ))
    (p : w.Prior) (cov : ScanCovers (anchored z a) w.trace e) : 2 ≤ w.count := by
  have upper : e ≤ (301/1000 : ℝ) := by
    by_contra! h
    have sq : (301/1000 : ℝ)^2 < e^2 := pow_lt_pow_left₀ h (by norm_num) (by decide)
    linarith only [sq, budget]
  exact subset_lower sub proofS3 he upper p cov

-- S4 zero-based rows 0, 14481, 16461, 9792
def ptsS4 : Fin 4 → Spot := ![(-19571577/25000000, 281212659/50000000), (69015561/12500000, -58714731/25000000), (-40173237/10000000, -101978217/25000000), (3090249/12500000, -13391079/50000000)]

def centerS4 : Spot := (2403527/10000000, -13391079/50000000)

def proofS4 : SpectralCertificate (anchored ptsS4 centerS4) (301/1000) where
  weight := ![1/3,1/3,1/3,0]
  a := 19609417115142967/1250000000000000
  b := -658217702200143/2500000000000000
  c := 22321750351183893/1250000000000000
  L := 5981/1000
  d := 7/1000
  R := 2233/1000
  hw := by intro i; fin_cases i <;> norm_num
  sumOne := by norm_num [Fin.sum_univ_succ]
  centerX := by norm_num [Fin.sum_univ_succ, anchored, ptsS4, centerS4]
  centerY := by norm_num [Fin.sum_univ_succ, anchored, ptsS4, centerS4]
  xx := by norm_num [Fin.sum_univ_succ, anchored, ptsS4, centerS4]
  xy := by norm_num [Fin.sum_univ_succ, anchored, ptsS4, centerS4]
  yy := by norm_num [Fin.sum_univ_succ, anchored, ptsS4, centerS4]
  Rpos := by norm_num
  upper := by norm_num
  test := by norm_num
  Lpos := by norm_num
  dpos := by norm_num
  epos := by norm_num
  outer := by intro i; fin_cases i <;> norm_num [anchored, ptsS4, centerS4]
  inner := by
    have h : ptsS4 3 = (3090249/12500000, -13391079/50000000) := rfl
    exact ⟨3, by norm_num [anchored, h, centerS4]⟩

theorem field_S4 {T : Type*} {m : ℕ} {w : Train T} {z : Fin m → Spot} {a : Spot} {e : ℝ}
    (sub : ∀ i, ∃ j, z j = ptsS4 i)
    (he : 0 ≤ e) (budget : 400 * e^2 ≤ (4500002055396249/125000000000000 : ℝ))
    (p : w.Prior) (cov : ScanCovers (anchored z a) w.trace e) : 2 ≤ w.count := by
  have upper : e ≤ (301/1000 : ℝ) := by
    by_contra! h
    have sq : (301/1000 : ℝ)^2 < e^2 := pow_lt_pow_left₀ h (by norm_num) (by decide)
    linarith only [sq, budget]
  exact subset_lower sub proofS4 he upper p cov

-- T1 zero-based rows 809, 1844, 3762, 2296
def ptsT1 : Fin 4 → Spot := ![(-2180463528067/1000000000000, -651098177807/500000000000), (-322703338067/1000000000000, 1557427922193/500000000000), (2210606011933/1000000000000, -482210887807/500000000000), (-62876738067/1000000000000, -66488327807/500000000000)]

def centerT1 : Spot := (-292560854201/3000000000000, 141372952193/500000000000)

def proofT1 : SpectralCertificate (anchored ptsT1 centerT1) (4/25) where
  weight := ![1/3,1/3,1/3,0]
  a := 145752104457310351/45000000000000000
  b := -1075094553425893/15000000000000000
  c := 15110394877271617/3750000000000000
  L := 1421/500
  d := 209/500
  R := 201/250
  hw := by intro i; fin_cases i <;> norm_num
  sumOne := by norm_num [Fin.sum_univ_succ]
  centerX := by norm_num [Fin.sum_univ_succ, anchored, ptsT1, centerT1]
  centerY := by norm_num [Fin.sum_univ_succ, anchored, ptsT1, centerT1]
  xx := by norm_num [Fin.sum_univ_succ, anchored, ptsT1, centerT1]
  xy := by norm_num [Fin.sum_univ_succ, anchored, ptsT1, centerT1]
  yy := by norm_num [Fin.sum_univ_succ, anchored, ptsT1, centerT1]
  Rpos := by norm_num
  upper := by norm_num
  test := by norm_num
  Lpos := by norm_num
  dpos := by norm_num
  epos := by norm_num
  outer := by intro i; fin_cases i <;> norm_num [anchored, ptsT1, centerT1]
  inner := by
    have h : ptsT1 3 = (-62876738067/1000000000000, -66488327807/500000000000) := rfl
    exact ⟨3, by norm_num [anchored, h, centerT1]⟩

theorem field_T1 {T : Type*} {m : ℕ} {w : Train T} {z : Fin m → Spot} {a : Spot} {e : ℝ}
    (sub : ∀ i, ∃ j, z j = ptsT1 i)
    (he : 0 ≤ e) (budget : 400 * e^2 ≤ (2043863485333308241178697/200000000000000000000000 : ℝ))
    (p : w.Prior) (cov : ScanCovers (anchored z a) w.trace e) : 2 ≤ w.count := by
  have upper : e ≤ (4/25 : ℝ) := by
    by_contra! h
    have sq : (4/25 : ℝ)^2 < e^2 := pow_lt_pow_left₀ h (by norm_num) (by decide)
    linarith only [sq, budget]
  exact subset_lower sub proofT1 he upper p cov

-- T2 zero-based rows 2995, 5008, 21665, 10740
def ptsT2 : Fin 4 → Spot := ![(-9592229637157/5000000000000, 24884363616563/10000000000000), (-5782504352157/5000000000000, -29614079443437/10000000000000), (15784415057843/5000000000000, 4479733276563/10000000000000), (416370687843/5000000000000, -40279773437/10000000000000)]

def centerT2 : Spot := (409681068529/15000000000000, -249982550311/30000000000000)

def proofT2 : SpectralCertificate (anchored ptsT2 centerT2) (163/1000) where
  weight := ![1/3,1/3,1/3,0]
  a := 22472402311217494447/4500000000000000000
  b := 6170850326288173/281250000000000000
  c := 5686021626328180597/1125000000000000000
  L := 1591/500
  d := 57/1000
  R := 3/40
  hw := by intro i; fin_cases i <;> norm_num
  sumOne := by norm_num [Fin.sum_univ_succ]
  centerX := by norm_num [Fin.sum_univ_succ, anchored, ptsT2, centerT2]
  centerY := by norm_num [Fin.sum_univ_succ, anchored, ptsT2, centerT2]
  xx := by norm_num [Fin.sum_univ_succ, anchored, ptsT2, centerT2]
  xy := by norm_num [Fin.sum_univ_succ, anchored, ptsT2, centerT2]
  yy := by norm_num [Fin.sum_univ_succ, anchored, ptsT2, centerT2]
  Rpos := by norm_num
  upper := by norm_num
  test := by norm_num
  Lpos := by norm_num
  dpos := by norm_num
  epos := by norm_num
  outer := by intro i; fin_cases i <;> norm_num [anchored, ptsT2, centerT2]
  inner := by
    have h : ptsT2 3 = (416370687843/5000000000000, -40279773437/10000000000000) := rfl
    exact ⟨3, by norm_num [anchored, h, centerT2]⟩

theorem field_T2 {T : Type*} {m : ℕ} {w : Train T} {z : Fin m → Spot} {a : Spot} {e : ℝ}
    (sub : ∀ i, ∃ j, z j = ptsT2 i)
    (he : 0 ≤ e) (budget : 400 * e^2 ≤ (210961847968114102891152713/20000000000000000000000000 : ℝ))
    (p : w.Prior) (cov : ScanCovers (anchored z a) w.trace e) : 2 ≤ w.count := by
  have upper : e ≤ (163/1000 : ℝ) := by
    by_contra! h
    have sq : (163/1000 : ℝ)^2 < e^2 := pow_lt_pow_left₀ h (by norm_num) (by decide)
    linarith only [sq, budget]
  exact subset_lower sub proofT2 he upper p cov

-- T3 zero-based rows 89, 2102, 4146, 2158
def ptsT3 : Fin 4 → Spot := ![(-3340243738569/1250000000000, -1017591718491/625000000000), (16978181431/1250000000000, 1960328686509/625000000000), (3487183531431/1250000000000, -977240493491/625000000000), (97680631431/1250000000000, -740848491/625000000000)]

def centerT3 : Spot := (163917974293/3750000000000, -34503525473/1875000000000)

def proofT3 : SpectralCertificate (anchored ptsT3 centerT3) (161/1000) where
  weight := ![1/3,1/3,1/3,0]
  a := 349635136592183809/70312500000000000
  b := 1581328583861407/140625000000000000
  c := 349979016943204741/70312500000000000
  L := 1579/500
  d := 39/1000
  R := 3/125
  hw := by intro i; fin_cases i <;> norm_num
  sumOne := by norm_num [Fin.sum_univ_succ]
  centerX := by norm_num [Fin.sum_univ_succ, anchored, ptsT3, centerT3]
  centerY := by norm_num [Fin.sum_univ_succ, anchored, ptsT3, centerT3]
  xx := by norm_num [Fin.sum_univ_succ, anchored, ptsT3, centerT3]
  xy := by norm_num [Fin.sum_univ_succ, anchored, ptsT3, centerT3]
  yy := by norm_num [Fin.sum_univ_succ, anchored, ptsT3, centerT3]
  Rpos := by norm_num
  upper := by norm_num
  test := by norm_num
  Lpos := by norm_num
  dpos := by norm_num
  epos := by norm_num
  outer := by intro i; fin_cases i <;> norm_num [anchored, ptsT3, centerT3]
  inner := by
    have h : ptsT3 3 = (97680631431/1250000000000, -740848491/625000000000) := rfl
    exact ⟨3, by norm_num [anchored, h, centerT3]⟩

theorem field_T3 {T : Type*} {m : ℕ} {w : Train T} {z : Fin m → Spot} {a : Spot} {e : ℝ}
    (sub : ∀ i, ∃ j, z j = ptsT3 i)
    (he : 0 ≤ e) (budget : 400 * e^2 ≤ (3203938665899980535211217/312500000000000000000000 : ℝ))
    (p : w.Prior) (cov : ScanCovers (anchored z a) w.trace e) : 2 ≤ w.count := by
  have upper : e ≤ (161/1000 : ℝ) := by
    by_contra! h
    have sq : (161/1000 : ℝ)^2 < e^2 := pow_lt_pow_left₀ h (by norm_num) (by decide)
    linarith only [sq, budget]
  exact subset_lower sub proofT3 he upper p cov

-- T4 zero-based rows 2541, 6438, 22442, 11196
def ptsT4 : Fin 4 → Spot := ![(-10328393794059/5000000000000, 11524035573039/5000000000000), (-3965862289059/5000000000000, -15275718341961/5000000000000), (14864660245941/5000000000000, 4711628103039/5000000000000), (211557385941/5000000000000, 341404443039/5000000000000)]

def centerT4 : Spot := (190134720941/5000000000000, 319981778039/5000000000000)

def proofT4 : SpectralCertificate (anchored ptsT4 centerT4) (161/1000) where
  weight := ![1/3,1/3,1/3,0]
  a := 2288356351012490473/500000000000000000
  b := 4754520764275051/31250000000000000
  c := 2586954940787386147/500000000000000000
  L := 807/250
  d := 7/1000
  R := 671/1000
  hw := by intro i; fin_cases i <;> norm_num
  sumOne := by norm_num [Fin.sum_univ_succ]
  centerX := by norm_num [Fin.sum_univ_succ, anchored, ptsT4, centerT4]
  centerY := by norm_num [Fin.sum_univ_succ, anchored, ptsT4, centerT4]
  xx := by norm_num [Fin.sum_univ_succ, anchored, ptsT4, centerT4]
  xy := by norm_num [Fin.sum_univ_succ, anchored, ptsT4, centerT4]
  yy := by norm_num [Fin.sum_univ_succ, anchored, ptsT4, centerT4]
  Rpos := by norm_num
  upper := by norm_num
  test := by norm_num
  Lpos := by norm_num
  dpos := by norm_num
  epos := by norm_num
  outer := by intro i; fin_cases i <;> norm_num [anchored, ptsT4, centerT4]
  inner := by
    have h : ptsT4 3 = (211557385941/5000000000000, 341404443039/5000000000000) := rfl
    exact ⟨3, by norm_num [anchored, h, centerT4]⟩

theorem field_T4 {T : Type*} {m : ℕ} {w : Train T} {z : Fin m → Spot} {a : Spot} {e : ℝ}
    (sub : ∀ i, ∃ j, z j = ptsT4 i)
    (he : 0 ≤ e) (budget : 400 * e^2 ≤ (129438411607284010140135501/12500000000000000000000000 : ℝ))
    (p : w.Prior) (cov : ScanCovers (anchored z a) w.trace e) : 2 ≤ w.count := by
  have upper : e ≤ (161/1000 : ℝ) := by
    by_contra! h
    have sq : (161/1000 : ℝ)^2 < e^2 := pow_lt_pow_left₀ h (by norm_num) (by decide)
    linarith only [sq, budget]
  exact subset_lower sub proofT4 he upper p cov

end
end PhaseScan

#print axioms PhaseScan.field_D1
#print axioms PhaseScan.field_D2
#print axioms PhaseScan.field_D3
#print axioms PhaseScan.field_D4
#print axioms PhaseScan.field_S1
#print axioms PhaseScan.field_S2
#print axioms PhaseScan.field_S3
#print axioms PhaseScan.field_S4
#print axioms PhaseScan.field_T1
#print axioms PhaseScan.field_T2
#print axioms PhaseScan.field_T3
#print axioms PhaseScan.field_T4
