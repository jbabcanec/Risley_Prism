import TableImage
import ClosedCarrier
import BoundaryExclude

/-! The closed exceptional carrier is a union of two record
hypersurfaces. The first comes from ordered rational recovery, the
second from the zero-wedge and unit-index boundary. -/
noncomputable section
namespace Wedge.Publication
open Set Filter Topology Wedge.Specialization Wedge.Witness Wedge.Graph
open Wedge.Readout Wedge.Identification Wedge.Flow Wedge.Dimension
open Wedge.AnalyticOptics Wedge.AnalyticOptics.Record Wedge.Candidates
open Wedge.Sampling Wedge.Tenth
set_option maxHeartbeats 3000000
set_option maxRecDepth 5000

theorem carrier {s : ℝ} (hs : 0 < s) :
    ∃ C : Set Record17, IsClosed C ∧
    dimH (admissible s ∩ trace (clock s 17) ⁻¹' C) ≤ 17 ∧
    ∀ x ∈ admissible s, trace (clock s 17) x ∉ C → ∀ y ∈ admissible s,
      trace (clock s 17) x = trace (clock s 17) y → x = y := by
  obtain ⟨q,_,dense,identify⟩ := Verified.seventeen hs
  obtain ⟨p,nz,away⟩ := Boundary.exclude
  have nq : ∃ z ∈ allowed, atRecord (Specialization.output scanner) q z ≠ 0 := by
    obtain ⟨x,hx,ne⟩ := Set.Nonempty.of_closure ⟨_,dense (example_allowed s)⟩
    exact ⟨_,(allowed_iff _ _).mp hx,ne⟩
  refine ⟨zeroSet q ∪ zeroSet p,(closed_zero q).union (closed_zero p),?_,?_⟩
  · rw [preimage_union,inter_union_distrib_left,dimH_union]
    exact max_le (small_preimage hs nq) (small_preimage hs nz)
  rintro x ⟨dx,rx⟩ clear y ⟨dy,ry⟩ same
  have a := mt (zero_iff (q:=q) s x).mpr (fun h => clear (Or.inl h))
  have b := mt (zero_iff (q:=p) s x).mpr (fun h => clear (Or.inr h))
  have idx := (wide_admission hs dx rx).1
  obtain ⟨g,w⟩ := away _ ((Sampling.domain_eq _ _ _).mpr dx) idx b
  have gx (i : Fin 3) : 1 < ((unpack x).rotor i).glass := by
    rw [← index_eq s]; exact g i
  have wx (i : Fin 3) : 0 < ((unpack x).rotor i).wedge := by
    apply lt_of_le_of_ne (rx.tilt i).1
    intro e
    exact w i ((wedgeScale s x i).trans e.symm)
  exact identify x ⟨⟨dx,gx⟩,a⟩ rx wx y dy ry same

/-- Table 2 at every positive sampling frequency. The bad records lie
in the intersection of the record image with an ambient closed set.
Off that set even alternatives in the larger half-rate chart are excluded. -/
theorem theorem_one {s : ℝ} (hs : 0 < s) :
    let F := trace (clock s 17)
    let R := F '' table s
    dimH R = 18 ∧ ∃ C : Set Record17, IsClosed C ∧
      dimH (R ∩ C) ≤ 17 ∧ dimH (table s ∩ F ⁻¹' C) ≤ 17 ∧
      ∀ z ∈ R, z ∉ C → ∃! x, x ∈ table s ∧ F x = z := by
  intro F R
  obtain ⟨C,cl,small,identify⟩ := carrier hs
  obtain ⟨records,parameters⟩ := small_restriction (table_sub hs) small
  refine ⟨table_dimension hs,C,cl,records,parameters,?_⟩
  rintro _ ⟨x,hx,rfl⟩ out
  refine ⟨x,⟨hx,rfl⟩,?_⟩
  rintro y ⟨hy,e⟩
  exact (identify _ (table_sub hs hx) out _ (table_sub hs hy) e.symm).symm

#print axioms carrier
#print axioms theorem_one
end Wedge.Publication
