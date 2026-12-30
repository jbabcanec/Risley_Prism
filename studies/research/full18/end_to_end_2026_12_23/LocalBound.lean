import Enclose
import PairDefs

namespace PhaseScan

namespace LocalI

def n := IBox.point 1550000000000000
def r := IBox.point 300000000000000
def v := IBox.point 322220000000000
def contrast := n.sq.sub (IBox.num 1)
def disc := n.sq.sub (((IBox.num 1).add r.sq).mul contrast)
def k := contrast.div (n.add disc.sqrt)
def B := r.mul k
def Z := n.sub k
def A := ((IBox.num 4).mul B).div Z
def h := (n.sq.sub B.sq).sqrt
def I (d : IBox) := h.sub ((v.mul B).mul d)
def S (d : IBox) := ((I d).sq.sub (((IBox.num 1).add v.sq).mul contrast)).sqrt
def K (d : IBox) := contrast.div ((I d).add (S d))
def depth (d : IBox) := (h.mul ((IBox.num 3).add ((v.mul A).mul d))).div (I d)
def R (d : IBox) := ((IBox.num 203).sub (depth d)).div (h.sub (K d))
def base (d : IBox) := A.add (((depth d).mul B).div h)
def sum (d : IBox) := (base d).add ((R d).mul ((v.mul (K d)).add B))
def diff (d : IBox) := ((R d).mul ((v.mul (K d)).sub B)).sub (base d)
def valid (d : IBox) : Bool :=
  decide (0 < (n.add disc.sqrt).lo) && decide (0 < Z.lo) && decide (0 < h.lo) &&
  decide (0 < (I d).lo) && decide (0 < ((I d).add (S d)).lo) &&
  decide (0 < (h.sub (K d)).lo)
end LocalI

def localD (a b : IBox) := a.sq.sub b.sq
def validLocal (a b : IBox) := LocalI.valid (localD a b)
def localX (a b : IBox) := a.mul (LocalI.sum (localD a b))
def localY (a b : IBox) := b.mul (LocalI.diff (localD a b))

private theorem local_fields {d : ℝ} {w : IBox} (hd : InBox d w)
    (hok : LocalI.valid w = true) :
    InBox (Pair.C d + Pair.E d) (LocalI.sum w) ∧
    InBox (Pair.E d - Pair.C d) (LocalI.diff w) := by
  simp only [LocalI.valid, Bool.and_eq_true, decide_eq_true_eq] at hok
  obtain ⟨⟨⟨⟨⟨pk,pz⟩,ph⟩,pi⟩,ps⟩,pr⟩ := hok
  have hn : InBox Pair.n LocalI.n := InBox.point (by norm_num [Pair.n,iScale])
  have hr : InBox Pair.r LocalI.r := InBox.point (by norm_num [Pair.r,iScale])
  have hv : InBox Pair.v LocalI.v := InBox.point (by norm_num [Pair.v,iScale])
  have h1 : InBox 1 (IBox.num 1) := by simpa only [Int.cast_one] using InBox.num 1
  have h3 : InBox 3 (IBox.num 3) := by simpa only [Int.cast_ofNat] using InBox.num 3
  have h4 : InBox 4 (IBox.num 4) := by simpa only [Int.cast_ofNat] using InBox.num 4
  have h203 : InBox 203 (IBox.num 203) := by simpa only [Int.cast_ofNat] using InBox.num 203
  have hc : InBox (Pair.n^2-1) LocalI.contrast := hn.sq.sub h1
  have hk : InBox Pair.k LocalI.k :=
    hc.div (hn.add (hn.sq.sub ((h1.add hr.sq).mul hc)).sqrt) pk
  have hb : InBox Pair.B LocalI.B := hr.mul hk
  have ha : InBox Pair.A LocalI.A := (h4.mul hb).div (hn.sub hk) pz
  have hh : InBox Pair.h LocalI.h := (hn.sq.sub hb.sq).sqrt
  have hi : InBox (Pair.I d) (LocalI.I w) := hh.sub ((hv.mul hb).mul hd)
  have hs : InBox (Pair.S d) (LocalI.S w) := (hi.sq.sub ((h1.add hv.sq).mul hc)).sqrt
  have hj : InBox (Pair.K d) (LocalI.K w) := hc.div (hi.add hs) ps
  have ht : InBox (Pair.depth d) (LocalI.depth w) :=
    (hh.mul (h3.add ((hv.mul ha).mul hd))).div hi pi
  have hR : InBox (Pair.R d) (LocalI.R w) := (h203.sub ht).div (hh.sub hj) pr
  have hb0 : InBox (Pair.A + Pair.depth d*Pair.B/Pair.h) (LocalI.base w) :=
    ha.add ((ht.mul hb).div hh ph)
  unfold Pair.C Pair.E
  constructor
  · rw [show Pair.A + Pair.depth d*Pair.B/Pair.h + Pair.R d*Pair.B +
        Pair.R d*Pair.v*Pair.K d =
      Pair.A + Pair.depth d*Pair.B/Pair.h + Pair.R d*(Pair.v*Pair.K d+Pair.B) by ring]
    exact hb0.add (hR.mul ((hv.mul hj).add hb))
  · rw [show Pair.R d*Pair.v*Pair.K d -
        (Pair.A + Pair.depth d*Pair.B/Pair.h + Pair.R d*Pair.B) =
      Pair.R d*(Pair.v*Pair.K d-Pair.B) - (Pair.A + Pair.depth d*Pair.B/Pair.h) by ring]
    exact (hR.mul ((hv.mul hj).sub hb)).sub hb0

theorem local_box {s c : ℝ} {a b : IBox} (hs : InBox s a) (hc : InBox c b)
    (hok : validLocal a b = true) :
    InBox (Pair.X s c) (localX a b) ∧ InBox (Pair.Y s c) (localY a b) := by
  have h := local_fields (hs.sq.sub hc.sq) hok
  exact ⟨hs.mul h.1,hc.mul h.2⟩

end PhaseScan

#print axioms PhaseScan.local_box
