"""End-to-end native scope replay for a completed lifted LP control."""
from linear_comparison_temporal import *

def verify(graph,snapshot,replayed,requests,selection,report_path):
 report_path=Path(report_path);report=decode(json.loads(report_path.read_text()))
 validation=validated.validate(graph,snapshot,replayed,requests,selection)
 receipt=report_path.parent/'snapshot_validation.json'
 if sha(receipt)!=report['snapshot_validation_sha256'] or dual.digest(decode(json.loads(receipt.read_text())))!=dual.digest(validation):
  raise ValueError('Changed complete native snapshot receipt')
 for path,expected in report['source_hashes'].items():
  if sha(ROOT/path)!=expected:raise ValueError('Changed LP proof source: '+path)
 event=next(v for v in json.loads(Path(snapshot).read_text())['result']['events'] if v['id']==report['cell_id'])
 scope=next(v for v in validation['cell_scopes'] if v['cell_id']==report['cell_id'])
 if dual.digest(scope)!=dual.digest(report['native_scope']):raise ValueError('Native input/contracted scope changed')
 operators,_,_=expand_graph(Path(graph));bounds=tuple(tuple(F(float.fromhex(v)) for v in p) for p in event['node_bounds_hex'])
 if dual.digest(bounds)!=report['node_bounds_binding']:raise ValueError('LP helper box changed')
 rows,construction=construct(operators,bounds)
 for key in ('exact_rows_binding','rows','variables','raw_rows_by_operator'):
  if construction[key]!=report['construction'][key]:raise ValueError('Primitive LP outer rows changed')
 exact=report['result']['exact_dual'];weights=[F(0)]*len(rows)
 for i,w in exact['active_weights']:weights[i]=F(w)
 rebuilt=dual.exact_certificate(rows,bounds,weights)
 if dual.digest(rebuilt)!=dual.digest(exact):raise ValueError('Exact phase-I dual changed')
 if rebuilt['infeasibility_proved']!=(report['result']['status']=='EXACT_LINEAR_INFEASIBILITY'):raise ValueError('Exclusion status disagrees with exact dual')
 after=[list(p) for p in bounds[:18]];coordinates=[]
 for entry in report['objectives']:
  j,sign=entry['index'],entry['sign']
  if type(j) is not int or not 0<=j<18 or sign not in (-1,1):raise ValueError('Invalid native objective')
  proof=entry['exact_certificate'];objective=[(j,F(sign))]
  if not objective_proof.verify(rows,bounds,objective,proof):raise ValueError('Exact objective dual did not replay')
  raw=proof['exact_lower_bound'];old=bounds[j][0] if sign==1 else -bounds[j][1]
  if entry['original_objective_lower']!=old or entry['exact_improvement']!=max(F(0),raw-old):raise ValueError('Incorrect objective improvement')
  side='lower' if sign==1 else 'upper';value=sign*raw
  outer=F(objective_proof.outer_float(value,side))
  if sign==1:after[j][0]=max(after[j][0],outer)
  else:after[j][1]=min(after[j][1],outer)
  coordinates.append(dict(index=j,side=side,exact_coordinate_bound=value,outward_binary_bound=outer,exact_objective_improvement=entry['exact_improvement']))
 return dict(schema='replayed_temporal_native_lifted_LP_control.v1',report_sha256=sha(report_path),
  graph_sha256=sha(Path(graph)),snapshot_receipt_sha256=sha(receipt),source_sha256=sha(Path(__file__)),
  cell_id=report['cell_id'],original_full_native_cell=scope['original_full_native_cell'],global_beam_complement_proved_incompatible=scope['global_beam_complement_proved_incompatible'],original_exact_native_cell=scope['original_exact_native_cell'],
  original_outward_request=scope['original_outward_request'],hc4_native_box=scope['contracted_native_box'],
  after_exact_lp=after,coordinate_proofs=coordinates,exact_linear_exclusion=rebuilt['infeasibility_proved'],
  every_helper_replayed_with_pinned_runtime=True,every_linear_row_rederived=True,every_objective_exactly_replayed=True,
  no_floating_solver_status_used_as_proof=True,no_unselected_cells_removed=True,global_recovery_proved=False)

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--graph',type=Path,required=True);ap.add_argument('--snapshot',type=Path,required=True)
 ap.add_argument('--replayed',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
 ap.add_argument('--requests',type=Path,required=True);ap.add_argument('--selection',type=Path,required=True)
 a=ap.parse_args()
 result=verify(a.graph,a.snapshot,a.replayed,a.requests,a.selection,a.report)
 save(a.output,result)
 print(json.dumps(dict(cell_id=result['cell_id'],changed_coordinates=[j for j,(x,y) in enumerate(zip(result['hc4_native_box'],result['after_exact_lp'])) if list(x)!=list(y)],
  full_scope_replay=True,exact_exclusion=result['exact_linear_exclusion'])),flush=True)
