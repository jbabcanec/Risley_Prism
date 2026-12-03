"""Bounded matched LP controls with full helper replay and native scope binding."""
from linear_probe import *
import snapshot_validation_temporal as validated
import linear_objective as objective_proof

def optimize_coordinate(rows,bounds,index,sign,seconds):
 n=len(bounds);m=len(rows);ii=[];jj=[];values=[];rhs=np.empty(m)
 for i,row in enumerate(rows):
  for j,c in row['coefficients']:ii.append(i);jj.append(j);values.append(float(c))
  rhs[i]=float(row['rhs'])
 A=coo_matrix((values,(ii,jj)),shape=(m,n)).tocsr();c=np.zeros(n);c[index]=sign
 start=time.perf_counter()
 with warnings.catch_warnings():
  warnings.filterwarnings('ignore',category=OptimizeWarning,message='Unrecognized options detected')
  proposal=linprog(c,A_ub=A,b_ub=rhs,bounds=[tuple(map(float,p)) for p in bounds],method='highs',
   options=dict(time_limit=seconds,threads=1,parallel=False,presolve=True,primal_feasibility_tolerance=1e-9,dual_feasibility_tolerance=1e-9))
 weights=[F(0)]*m;marginals=getattr(getattr(proposal,'ineqlin',None),'marginals',None)
 if marginals is not None and len(marginals)==m:
  weights=[F(max(0.,-float(v))) if math.isfinite(float(v)) else F(0) for v in marginals]
 objective=[(index,F(sign))];cert=objective_proof.certificate(rows,bounds,objective,weights)
 if not objective_proof.verify(rows,bounds,objective,cert):raise AssertionError('Exact objective replay failed')
 prior_bound=bounds[index][0] if sign==1 else -bounds[index][1]
 return dict(index=index,sign=sign,numerical_status=int(proposal.status),numerical_message=str(proposal.message),
  numerical_optimum=None if proposal.fun is None else float(proposal.fun),seconds=time.perf_counter()-start,
  exact_certificate=cert,original_objective_lower=prior_bound,
  exact_improvement=max(F(0),cert['exact_lower_bound']-prior_bound),numerical_status_used_as_proof=False)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--graph',type=Path,required=True);ap.add_argument('--snapshot',type=Path,required=True)
 ap.add_argument('--replayed',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
 ap.add_argument('--requests',type=Path,default=HERE/'linear_relaxation/requests.tsv')
 ap.add_argument('--selection',type=Path,default=HERE/'linear_relaxation/selection.json')
 ap.add_argument('--limit',type=int,default=8);ap.add_argument('--seconds',type=float,default=10)
 ap.add_argument('--objectives',default='');ap.add_argument('--offset',type=int,default=0);a=ap.parse_args()
 a.output.mkdir(exist_ok=True,parents=True)
 validation=validated.validate(a.graph,a.snapshot,a.replayed,a.requests,a.selection)
 validation_path=a.output/'snapshot_validation.json'
 if validation_path.exists():
  if dual.digest(decode(json.loads(validation_path.read_text())))!=dual.digest(validation):raise ValueError('Changed validation')
 else:save(validation_path,validation)
 operators,mapping,initial=expand_graph(a.graph);snapshot=json.loads(a.snapshot.read_text())
 sources=dict(primitive.sources())
 for path in (Path(__file__),HERE/'linear_probe.py',HERE/'linear_dual.py',HERE/'linear_objective.py',HERE/'snapshot_validation_temporal.py',HERE/'temporal_lp_selection.py'):
  sources[str(path.relative_to(ROOT))]=sha(path)
 scopes={s['cell_id']:s for s in validation['cell_scopes']}
 for event in snapshot['result']['events'][a.offset:a.offset+a.limit]:
  path=a.output/f"lp_{event['id']}.json"
  if path.exists():raise FileExistsError(path)
  bounds=tuple(tuple(F(float.fromhex(v)) for v in p) for p in event['node_bounds_hex'])
  rows,build=construct(operators,bounds);result=search(rows,bounds,a.seconds);optima=[]
  if a.objectives:
   for index in map(int,a.objectives.split(',')):
    for sign in (1,-1):
     optima.append(optimize_coordinate(rows,bounds,index,sign,a.seconds))
     print(json.dumps(dict(cell_id=event['id'],index=index,sign=sign,exact_improvement=str(optima[-1]['exact_improvement']),seconds=optima[-1]['seconds'])),flush=True)
  for name,value in sources.items():
   if sha(ROOT/name)!=value:raise ValueError('Proof source changed during run')
  report=dict(cell_id=event['id'],snapshot_validation_sha256=sha(validation_path),source_hashes=sources,
   construction=build,result=result,objectives=optima,native_scope=scopes[event['id']],
   node_bounds_binding=dual.digest(bounds),candidate_or_truth_used=False,python=platform.python_version(),numpy=np.__version__,
   no_unselected_cells_removed=True,global_recovery_proved=False)
  save(path,report)
  print(json.dumps(dict(cell_id=event['id'],rows=len(rows),build_seconds=build['seconds'],lp_seconds=result['numerical_seconds'],
   phase_one=result['numerical_phase_one_optimum'],exact_margin=str(result['exact_dual']['exact_margin']),status=result['status'])),flush=True)

if __name__=='__main__':main()
