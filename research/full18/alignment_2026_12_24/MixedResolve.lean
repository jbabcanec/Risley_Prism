import MixedOutside
import MixedChart
import MixedMoving

/-! All radical tests follow from the optical data and the two
independent magnitudes. No separation hypothesis on an auxiliary
tower occurs in the final theorem. -/
noncomputable section
namespace Wedge.Mixed
open Wedge.Cover Wedge.Flow Wedge.Graph Wedge.LastAxis Wedge.Angular Wedge.Terminal
open Wedge.OpticalDescent Wedge.Radicals Wedge.Ordered Wedge.Impact Wedge.Spatial
local notation "Diff" => Wedge.EulerExponents.Derivation
set_option maxHeartbeats 2400000
set_option maxRecDepth 4500
variable {L : Type} [Field L]

variable [CharZero L] [IsAlgClosed L] {δ : Diff L} {I : L} {X Y : Tick L}

theorem upper_resolved (hI : I*I = -1) (rx : PhysicalTick X) (ry : PhysicalTick Y)
    (act : Block δ I X Y 2) (fresh : Fresh Y.a (indexSq Y.b))
    (data : UpperData Y) : Upper δ I X Y := by
  intro moving
  let C := constantsOf δ
  let : IsAlgClosed C := constant_closed δ
  have cn : indexSq Y.c ∈ C := act.second.glass 2
  have ci : I ∈ C := scalar_mem (i_fixed δ hI)
  obtain ⟨s,e,A,B,ns,unit,face,ac,aa,_,an,bc,bb,bn,bs⟩ := data.independent
  have cs : s ∈ C := (scaled_rate hI rx ry act ns unit face).1
  obtain ⟨z,az,ca⟩ := capture hI rx ry act aa ns unit face moving
  obtain ⟨w,bw,cb⟩ := capture hI rx ry act bb ns unit face moving
  let F := C ⊓ A
  let G := C ⊓ B
  let M := composite C (line F z)
  let K := line G w
  let : IsAlgClosed K := line_closed G w
  have ng : indexSq Y.c ∉ line F z := fun h => an (line_le (F:=F) inf_le_right az h)
  have sg : s ∉ K := fun h => bs (line_le (F:=G) inf_le_right bw h)
  have t := norm_variable hI rx ry act fresh data.middle moving
  have glass : Y.c.H ∉ M := glass_curve (F:=F) inf_le_left hI ci t cn ng
    ca.norm ry.fc.roots.glass
  refine ⟨fun h => glass (span_into ca.phases h),?_⟩
  have nk : indexSq Y.c ∈ K := line_base G w ⟨cn,bn⟩
  have hk : Y.c.H ∈ K := square_mem (by
    rw [ry.fc.roots.glass]; exact K.sub_mem nk cb.norm)
  obtain ⟨nw,nv,disc⟩ := slope_conditions data unit face
  have vk := K.sub_mem (K.mul_mem cb.projection cb.projection) (K.sub_mem nk K.one_mem)
  obtain ⟨x,y,kx,ky,ne,split⟩ := split_levels ry.fc.roots.glass ry.fc.nn1
    nv disc cb.norm hk nk cb.projection
  have sq := ry.fc.roots.exitRoot.trans (exitFactor Y.c _ s e unit face split)
  have irr := exit_curve (F:=G) (z:=w) inf_le_left (comp_left C (line F z)) cs sg
    (constant_closed δ) (comp_right C _ ca.projection) nw cn glass nv ne kx ky vk split sq
  intro h
  apply irr
  apply span_into _ h
  exact Set.insert_subset (comp_right C K hk) cb.phases

theorem resolved (hI : I*I = -1) (rx : PhysicalTick X) (ry : PhysicalTick Y)
    (screen : X.c.y = Y.c.y) (δ : Fin 3 → Diff L)
    (act : ∀ j, Block (δ j) I X Y j)
    (fresh : Fresh Y.a (indexSq Y.b)) (data : UpperData Y) :
    Nonempty (Axes X Y) :=
  from_fresh hI rx ry screen δ act (upper_resolved hI rx ry (act 2) fresh data) fresh

theorem rigidity (hI : I*I = -1) (rx : PhysicalTick X) (ry : PhysicalTick Y)
    (screen : X.c.y = Y.c.y) (δ : Fin 3 → Diff L)
    (act : ∀ j, Block (δ j) I X Y j)
    (fresh : Fresh Y.a (indexSq Y.b)) (data : UpperData Y) :
    OrderedOptics X.a X.b X.c Y.a Y.b Y.c := by
  obtain ⟨ax⟩ := resolved hI rx ry screen δ act fresh data
  exact optical_rigidity ax rx ry screen

#print axioms upper_resolved
#print axioms resolved
#print axioms rigidity
end Wedge.Mixed
