"""Matched eight-cell linear controls; no unselected region is removed."""
from amplitude_phase import *

def intersect(a,b):return tuple((max(x[0],y[0]),min(x[1],y[1])) for x,y in zip(a,b))
def summarize():
 selection=decode(json.loads((HERE/'linear_relaxation/selection.json').read_text()))
 models=(('original',HERE/'linear_relaxation',HERE/'linear_relaxation/snapshots_hex.json'),
         ('paired_rotors',HERE/'linear_paired/lp',HERE/'linear_paired/snapshot.json'),
         ('normalized',HERE/'normalized/lp',HERE/'normalized/snapshot.json'))
 results=[]
 for name,folder,snapshot_path in models:
  reports=[decode(json.loads((folder/f"lp_{c['id']}.json").read_text())) for c in selection['cells']]
  snapshot=json.loads(snapshot_path.read_text());events=snapshot['result']['events'];changed={j:0 for j in range(18)}
  before=F(0);after=F(0);cells=[]
  for cell,event in zip(selection['cells'],events):
   exact=tuple(tuple(map(F,p)) for p in cell['exact_native_cell']);contracted=tuple(tuple(map(F,p)) for p in event['contracted'])
   narrowed=intersect(exact,contracted);before+=volume(exact);after+=volume(narrowed)
   coords=[j for j,(x,y) in enumerate(zip(exact,narrowed)) if x!=y]
   for j in coords:changed[j]+=1
   cells.append(dict(id=cell['id'],changed_coordinates=coords,retained_native_volume_fraction=volume(narrowed)/volume(exact)))
  results.append(dict(model=name,cells=8,phase_one_values=[r['result']['numerical_phase_one_optimum'] for r in reports],
   exact_linear_exclusions=sum(r['result']['status']=='EXACT_LINEAR_INFEASIBILITY' for r in reports),
   row_count_range=[min(r['construction']['rows'] for r in reports),max(r['construction']['rows'] for r in reports)],
   build_seconds=sum(r['construction']['seconds'] for r in reports),lp_seconds=sum(r['result']['numerical_seconds'] for r in reports),
   hc4_changed_native_coordinates={j:n for j,n in changed.items() if n},selected_eight_hc4_retained_volume_fraction=after/before,
   native_cells=cells,snapshot_sha256=sha(snapshot_path),report_hashes={str((folder/f"lp_{c['id']}.json").relative_to(ROOT)):sha(folder/f"lp_{c['id']}.json") for c in selection['cells']}))
 path=HERE/'normalized/objective480/replayed.json';objective=decode(json.loads(path.read_text()))
 original=objective['original_exact_native_cell'];hc4=intersect(original,objective['hc4_native_box']);lp=intersect(original,objective['after_exact_lp'])
 return dict(schema='matched_native_lifted_LP_controls.v1',source_sha256=sha(Path(__file__)),
  selection_sha256=sha(HERE/'linear_relaxation/selection.json'),models=results,
  positive_objective_control=dict(cell_id=480,complete_replay_sha256=sha(path),
   changed_coordinates=[j for j,(x,y) in enumerate(zip(hc4,lp)) if x!=y],
   exact_native_lower_bounds={j:lp[j][0] for j in (12,14,15)},
   hc4_retained_fraction=volume(hc4)/volume(original),lp_retained_fraction=volume(lp)/volume(original),
   LP_does_not_itself_close_cell=True),
  scope='Eight deterministic strata from the entire retained .01 Hz cube; every unselected cell remains.',
  phaseI_reports_are_numerical_diagnostics_only=True,
  normalized_phaseI_unused_objective_module_later_hardened=True,
  positive_objective_uses_frozen_final_source_and_full_exact_row_replay=True,
  root_separate_HC4_tree_completion_report_received=True,
  candidate_or_truth_used=False,numerical_feasibility_is_not_physical_compatibility=True,
  fractions_are_selected_geometric_volume_not_probability=True,global_recovery_proved=False)

if __name__=='__main__':
 result=summarize();save(HERE/'linear_relaxation/matched_summary.json',result)
 print(json.dumps(dict(models=[dict(model=r['model'],exclusions=r['exact_linear_exclusions'],build_seconds=r['build_seconds'],lp_seconds=r['lp_seconds'],
  hc4_selected_retained=float(r['selected_eight_hc4_retained_volume_fraction'])) for r in result['models']],
  objective480_native_lower={j:float(v) for j,v in result['positive_objective_control']['exact_native_lower_bounds'].items()},
  objective480_retained=float(result['positive_objective_control']['lp_retained_fraction']))),flush=True)
