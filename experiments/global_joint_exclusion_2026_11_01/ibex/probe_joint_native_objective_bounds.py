"""Exact native parameter bounds from the completed necessary temporal LP.

This reuses a pinned completed interval replay with all current dependencies
checked. A numerical objective value is never a bound: every reported cut
is a separately verified rational bounded-domain dual support.
"""
from pathlib import Path
from fractions import Fraction as F
import sys,json,time,warnings
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
import risley_lattice.validated_arithmetic
import joint_current_native_v3 as joint
import linear_probe as lp
import linear_native_subgraph_v2 as subgraph
import linear_affine_reduction as reduced
import linear_objective_bounds as objective_gate
from check_sampled_sign_cones import decode,encode
import numpy as np
from scipy.optimize import linprog,OptimizeWarning
from scipy.sparse import coo_matrix


def main():
    directory=joint.OUT;run=directory/'runs';source=run/'group1_temporal12_affine_lp.json';output=run/'group1_native_objective_bounds.json'
    if output.exists():raise FileExistsError(output)
    original=decode(json.loads(source.read_text()));initial,ctx=joint.context()
    if original['native_promotion_requires_final_independent_consumer'] is not True or original['dependency_binding']!=initial:raise ValueError('Wrong completed necessary LP scope')
    for name,h in original['input_and_source_hashes'].items():
        if joint.sha(joint.ROOT/name)!=h:raise ValueError('Changed completed LP dependency')
    if original['source_sha256']!=joint.sha(joint.HERE/'probe_joint_temporal_affine_lp.py'):raise ValueError('Changed completed replay source')
    graph=directory/'group1.tsv';metadata=decode(json.loads(graph.with_suffix('.json').read_text()));snapshot=run/'group1_snapshot.json'
    for path,field in ((graph,'graph_sha256'),(graph.with_suffix('.json'),'metadata_sha256'),(snapshot,'snapshot_sha256'),(directory/'group1_requests.tsv','requests_sha256')):
        if joint.sha(path)!=original[field]:raise ValueError('Changed completed helper artifact')
    operators,mapping,declared=lp.expand_graph(graph);snap=json.loads(snapshot.read_text());event=snap['result']['events'][0]
    if event['id']!=original['cell']['id'] or event['empty']:raise ValueError('Wrong native helper label')
    bounds=tuple(tuple(F(float.fromhex(v)) for v in p) for p in event['node_bounds_hex'])
    if lp.dual.digest(bounds)!=original['exact_original_node_bounds_binding']:raise ValueError('Changed exact full-record helper enclosure')
    chosen=tuple(original['projection']['selected_samples'])
    ops,projected,projection=subgraph.project(graph,metadata,operators,mapping,declared,bounds,chosen,json.loads(joint.cohort.GRAPH.with_suffix('.json').read_text()))
    rows,small,construction=reduced.construct(ops,projected)
    if lp.dual.digest(projection)!=lp.dual.digest(original['projection']):raise ValueError('Necessary projection failed reconstruction')
    if lp.dual.digest({k:v for k,v in construction.items() if k!='seconds'})!=lp.dual.digest({k:v for k,v in original['construction'].items() if k!='seconds'}):raise ValueError('Exact outer rows failed reconstruction')
    ii=[];jj=[];values=[];rhs=[]
    for i,row in enumerate(rows):
        rhs.append(float(row['rhs']))
        for j,c in row['coefficients']:ii.append(i);jj.append(j);values.append(float(c))
    matrix=coo_matrix((values,(ii,jj)),shape=(len(rows),len(small))).tocsr();base_bounds=[tuple(map(float,p)) for p in small]
    retained=list(construction['retained_original_indices']);actual=list(projection['original_indices'])
    cuts=[];new_box=list(bounds[:18]);start=time.perf_counter()
    for native_index in range(9,18):
        coordinate=retained.index(actual.index(native_index));pair=[]
        for sign in (1,-1):
            c=np.zeros(len(small));c[coordinate]=sign
            with warnings.catch_warnings():
                warnings.simplefilter('ignore',OptimizeWarning)
                proposal=linprog(c,A_ub=matrix,b_ub=rhs,bounds=base_bounds,method='highs',
                    options=dict(time_limit=2.,threads=1,parallel=False,presolve=True,primal_feasibility_tolerance=1e-9,dual_feasibility_tolerance=1e-9))
            marginals=getattr(getattr(proposal,'ineqlin',None),'marginals',None);weights=[F(0)]*len(rows)
            if marginals is not None and len(marginals)==len(rows):weights=[F(max(0.,-float(v))) if np.isfinite(v) else F(0) for v in marginals]
            proof=objective_gate.certificate(rows,small,((coordinate,F(sign)),),weights)
            if not objective_gate.verify(rows,small,proof):raise ValueError('Exact objective support replay failed')
            pair.append(proof['lower']);cuts.append(dict(native_index=native_index,direction=sign,certificate=proof,numerical_status=int(proposal.status),numerical_value=proposal.fun))
        oldlo,oldhi=bounds[native_index];new_box[native_index]=(max(oldlo,pair[0]),min(oldhi,-pair[1]))
        print(json.dumps(dict(native_index=native_index,before=list(map(float,(oldlo,oldhi))),after=list(map(float,new_box[native_index])))),flush=True)
    if joint.context()[0]!=initial:raise ValueError('Current native dependencies changed')
    result=dict(schema='joint_native_exact_objective_bound_proposals.v1',completed_LP_report_sha256=joint.sha(source),
        input_and_source_hashes=ctx['bindings'],dependency_binding=initial,cell=original['cell'],
        original_native_box=bounds[:18],necessary_native_box=tuple(new_box),coordinate_supports=cuts,
        exact_outer_rows_binding=lp.dual.digest(rows),exact_outer_bounds_binding=lp.dual.digest(small),
        completed_canonical_graph_and_full_helper_receipts_reused=True,all_current_dependencies_rechecked=True,
        numerical_objective_values_not_used_as_bounds=True,final_independent_native_consumer_required=True,
        source_sha256=joint.sha(__file__),objective_kernel_sha256=joint.sha(objective_gate.__file__),seconds=time.perf_counter()-start,
        global_recovery_proved=False)
    output.write_text(json.dumps(result,default=encode,indent=2)+'\n')
    print(json.dumps(dict(status='EXACT_BOUND_PROPOSALS',tightened_coordinates=sum(a!=b for a,b in zip(bounds[:18],new_box)),seconds=result['seconds'])),flush=True)


if __name__=='__main__':main()
