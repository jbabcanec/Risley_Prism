"""Numerical phase-I search followed by an exact bounded dual certificate."""
from amplitude_phase import *
from check_sampled_sign_cones import decode
import linear_relaxation_primitives as primitive
import linear_dual as dual
import numpy as np
from scipy.optimize import linprog,OptimizeWarning
from scipy.sparse import coo_matrix
import math,platform,warnings
OUT=HERE/'linear_relaxation';SNAP=OUT/'snapshots_hex.json';GRAPH=OUT/'graph_12_portcaps.tsv'

def expand_graph(path):
 lines=path.read_text().splitlines();assert lines[:2]==['RISLEY_IBEX_DAG_V1','18'];bounds=[];mapping=[];operators=[];at=2
 for _ in range(18):
  row=lines[at].split();at+=1;assert row[0]=='P';mapping.append(len(bounds));bounds.append(tuple(F(float.fromhex(x)) for x in row[2:4]))
 tag,count=lines[at].split();at+=1;assert tag=='CONSTANTS'
 for _ in range(int(count)):
  row=lines[at].split();at+=1;assert row[0]=='C' and int(row[1])==len(mapping)
  mapping.append(len(bounds));bounds.append(tuple(F(float.fromhex(x)) for x in row[2:4]))
 tag,count=lines[at].split();at+=1;assert tag=='NODES'
 def operation(kind,a,b,interval):
  out=len(bounds);bounds.append(interval);operators.append([kind,out,a,b]);return out
 for _ in range(int(count)):
  row=lines[at].split();at+=1;assert row[0]=='N' and int(row[1])==len(mapping)
  kind=row[2];arity=int(row[3]);children=[mapping[int(x)] for x in row[4:4+arity]];interval=tuple(F(float.fromhex(x)) for x in row[-2:])
  if kind in ('+','*'):
   if arity==1:out=operation('copy',children[0],-1,interval)
   else:
    out=children[0]
    for j in range(1,arity):out=operation(kind,out,children[j],interval if j==arity-1 else None)
  else:out=operation(kind,children[0],children[1] if arity==2 else -1,interval)
  mapping.append(out)
 return operators,mapping,bounds

def binding(snapshot):
 if sha(GRAPH)!=snapshot['graph_sha256'] or sha(GRAPH.with_suffix('.json'))!=snapshot['graph_metadata_sha256']:
  raise ValueError('Snapshot graph changed')
 if sha(OUT/'requests.tsv')!=snapshot['requests_sha256']:raise ValueError('Snapshot cells changed')
 binary=HERE/'binaries'/snapshot['binary_sha256']
 if sha(binary)!=snapshot['binary_sha256'] or sha(binary.with_suffix('.cpp'))!=snapshot['source_sha256']:
  raise ValueError('Snapshot executable/source changed')
 operators,mapping,initial=expand_graph(GRAPH)
 if operators!=snapshot['result']['operators'] or mapping!=snapshot['result']['original_mapping']:
  raise ValueError('Expanded snapshot graph differs from canonical TSV')
 sources=dict(primitive.sources());sources[str((HERE/'linear_dual.py').relative_to(ROOT))]=sha(HERE/'linear_dual.py')
 sources[str(Path(__file__).relative_to(ROOT))]=sha(Path(__file__))
 return dict(graph_sha256=sha(GRAPH),graph_metadata_sha256=sha(GRAPH.with_suffix('.json')),snapshot_sha256=sha(SNAP),
  snapshot_binary_sha256=snapshot['binary_sha256'],snapshot_source_sha256=snapshot['source_sha256'],requests_sha256=sha(OUT/'requests.tsv'),
  native_selection_sha256=sha(OUT/'selection.json'),source_hashes=sources,original_physical_unknowns=18,
  interval_helper_bounds='Trusted directed-IBEX HC4 snapshot, each complete call starts fresh; helpers are not branched'),operators,initial

def construct(operators,bounds):
 rows=[];seen=set();counts={};start=time.perf_counter()
 for kind,out,a,b in operators:
  exact=primitive.relax(kind,out,a,b,bounds,bits=96);counts[kind]=counts.get(kind,0)+len(exact)
  for row in exact:
   outer=primitive.binary_outer(row,bounds)
   core={k:outer[k] for k in ('coefficients','rhs','rule')}
   # Scale only by exact powers of two. Numerical status remains untrusted.
   magnitude=max([abs(core['rhs']),*(abs(v) for _,v in core['coefficients'])])
   exponent=max(0,math.frexp(float(magnitude))[1]) if magnitude else 0
   scale=F(1,1<<exponent)
   scaled=[(j,a*scale) for j,a in core['coefficients']];rhs=core['rhs']*scale
   if all(F(float(v))==v for _,v in scaled) and F(float(rhs))==rhs:
    core=dict(coefficients=scaled,rhs=rhs,rule=core['rule'])
   key=(tuple(core['coefficients']),core['rhs'])
   if key in seen:continue
   if not core['coefficients'] and core['rhs']>=0:continue
   seen.add(key);rows.append(core)
 return rows,dict(rows=len(rows),raw_rows_by_operator=counts,seconds=time.perf_counter()-start,
  exact_rows_binding=dual.digest(rows),variables=len(bounds))

def search(rows,bounds,seconds):
 n=len(bounds);m=len(rows);ii=[];jj=[];values=[];rhs=np.empty(m)
 for i,row in enumerate(rows):
  for j,c in row['coefficients']:ii.append(i);jj.append(j);values.append(float(c))
  ii.append(i);jj.append(n);values.append(-1.0);rhs[i]=float(row['rhs'])
 A=coo_matrix((values,(ii,jj)),shape=(m,n+1)).tocsr();c=np.zeros(n+1);c[-1]=1
 start=time.perf_counter()
 with warnings.catch_warnings():
  warnings.filterwarnings('ignore',category=OptimizeWarning,message='Unrecognized options detected')
  proposal=linprog(c,A_ub=A,b_ub=rhs,bounds=[tuple(map(float,p)) for p in bounds]+[(0,None)],method='highs',
   options=dict(time_limit=seconds,threads=1,parallel=False,presolve=True,primal_feasibility_tolerance=1e-9,dual_feasibility_tolerance=1e-9))
 weights=[F(0)]*m
 marginals=getattr(getattr(proposal,'ineqlin',None),'marginals',None)
 if marginals is not None and len(marginals)==m:
  weights=[F(max(0.,-float(v))) if math.isfinite(float(v)) else F(0) for v in marginals]
 certificate=dual.exact_certificate(rows,bounds,weights)
 if certificate['infeasibility_proved'] and not dual.verify(rows,bounds,certificate):raise AssertionError('Exact dual replay failed')
 report=dict(numerical_status=int(proposal.status),numerical_message=str(proposal.message),numerical_phase_one_optimum=None if proposal.fun is None else float(proposal.fun),
  numerical_seconds=time.perf_counter()-start,numerical_status_used_as_proof=False,exact_dual=certificate,
  status='EXACT_LINEAR_INFEASIBILITY' if certificate['infeasibility_proved'] else 'NO_EXACT_EXCLUSION',
  native_recovery_proved=False,global_recovery_proved=False)
 return report

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--limit',type=int,default=8);ap.add_argument('--seconds',type=float,default=10);ap.add_argument('--offset',type=int,default=0);args=ap.parse_args()
 snapshot=json.loads(SNAP.read_text());basis,operators,initial=binding(snapshot)
 for event in snapshot['result']['events'][args.offset:args.offset+args.limit]:
  path=OUT/f"lp_{event['id']}.json"
  if path.exists():raise FileExistsError(path)
  if event['empty']:raise ValueError('This control expects nonempty HC4 snapshots')
  bounds=tuple(tuple(F(float.fromhex(v)) for v in p) for p in event['node_bounds_hex'])
  if len(bounds)!=len(initial):raise ValueError('Snapshot variable count changed')
  for actual,declared,printed in zip(bounds,initial,event['node_bounds']):
   if tuple(F(v) for v in printed)!=actual:raise ValueError('Decimal interval did not round-trip to exact hex')
   if actual[0]>actual[1] or (declared and not declared[0]<=actual[0]<=actual[1]<=declared[1]):raise ValueError('Snapshot leaves canonical graph bounds')
  rows,build=construct(operators,bounds);result=search(rows,bounds,args.seconds)
  for name,value in basis['source_hashes'].items():
   if sha(ROOT/name)!=value:raise ValueError('LP proof source changed during run')
  report=dict(cell_id=event['id'],binding=basis,construction=build,result=result,
   node_bounds_binding=dual.digest(bounds),native_input_scope=event['contracted'],
   candidate_or_truth_used=False,python=platform.python_version(),numpy=np.__version__,
   no_unselected_cells_removed=True,global_recovery_proved=False)
  save(path,report)
  print(json.dumps(dict(cell_id=event['id'],rows=len(rows),build_seconds=build['seconds'],lp_seconds=result['numerical_seconds'],
   phase_one=result['numerical_phase_one_optimum'],exact_margin=str(result['exact_dual']['exact_margin']),status=result['status'])),flush=True)

if __name__=='__main__':main()
