"""Five-variable necessary screen-power LP, with exact bounded duals.

For each actual port, Y*v-upstream = H_axis + sum(B_i*r_i*(1+delta_i)).
All B_i have their original wedge sign. Interval endpoints therefore give
two necessary linear rows in the SAME five shared variables at every port.
This outer projection does not assert physical feasibility. Snapshot inputs
must be independently replayed before any resulting exclusion is promoted.
"""
from pathlib import Path
from fractions import Fraction as F
import sys,json,argparse,time,math,warnings
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT))
import risley_lattice.validated_arithmetic
import linear_probe as lp
import linear_objective_bounds as objective
from check_sampled_sign_cones import encode
import numpy as np
from scipy.optimize import linprog,OptimizeWarning


def product(a,b):
    values=[x*y for x in a for y in b]
    return min(values),max(values)


def construct(graph,metadata,mapping,bounds):
    lines=Path(graph).read_text().splitlines()
    first=18+int(next(r.split()[1] for r in lines if r.startswith('CONSTANTS ')))
    def index(name):
        if not name.startswith('e') or not name[1:].isdigit():raise ValueError('Unexpected named optical helper')
        return mapping[first+int(name[1:])]
    def bound(name):return bounds[index(name)]
    bindings=metadata['shared_power_bindings']
    if len(bindings)!=400:raise ValueError('All 400 actual observations required')
    names=list(bindings[0]['screen_powers'])+[next(r['screen_beam'] for r in bindings if r['axis']==axis) for axis in (0,1)]
    shared=tuple(bound(n) for n in names)
    signs=[]
    for a,b in shared[:3]:
        if a>=0:signs.append(1)
        elif b<=0:signs.append(-1)
        else:raise ValueError('Each coarse group must have a fixed original wedge sign')
    stages={(r['sample'],r['axis'],r['prism']):r for r in metadata['stage_bindings']}
    rotors={(r['sample'],r['prism']):r for r in metadata['rotor_bindings']}
    rows=[]
    for r in bindings:
        k,axis=r['sample'],r['axis'];stage=stages[k,axis,2]
        if r['screen_powers']!=names[:3] or r['screen_beam']!=names[3+axis]:raise ValueError('Non-shared physical power')
        # position is already intersected with the exact actual observation band.
        yv=product(bound(stage['position']),bound(stage['v']));upstream=bound(r['terminal_upstream'])
        left=(yv[0]-upstream[1],yv[1]-upstream[0]);weighted=bound(r['screen_horizontal'])
        left=(max(left[0],weighted[0]),min(left[1],weighted[1]))
        lower=[(3+axis,F(1))];upper=[(3+axis,F(-1))]
        for j in range(3):
            rotor=bound(rotors[k,j]['cosine' if axis==0 else 'sine'])
            delta=bound(r['corrections'][j]);coefficient=product(rotor,(1+delta[0],1+delta[1]))
            lower.append((j,coefficient[0 if signs[j]>0 else 1]))
            upper.append((j,-coefficient[1 if signs[j]>0 else 0]))
        rows.append(dict(coefficients=sorted(lower),rhs=left[1],rule='necessary_shared_screen_power_lower'))
        rows.append(dict(coefficients=sorted(upper),rhs=-left[0],rule='necessary_shared_screen_power_upper'))
    return rows,shared,tuple(index(n) for n in names)


def tighten(rows,bounds):
    A=np.zeros((len(rows),len(bounds)));b=np.array([float(r['rhs']) for r in rows])
    for i,row in enumerate(rows):
        for j,c in row['coefficients']:A[i,j]=float(c)
    results=[];tight=list(bounds)
    for j in range(len(bounds)):
        for sign in (1,-1):
            c=np.zeros(len(bounds));c[j]=sign
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore',category=OptimizeWarning)
                result=linprog(c,A_ub=A,b_ub=b,bounds=[tuple(map(float,v)) for v in bounds],method='highs',
                    options=dict(time_limit=5,threads=1,parallel=False,primal_feasibility_tolerance=1e-9,dual_feasibility_tolerance=1e-9))
            marginals=getattr(getattr(result,'ineqlin',None),'marginals',None)
            weights=[F(0)]*len(rows) if marginals is None else [F(max(0.,-float(v))) if math.isfinite(float(v)) else F(0) for v in marginals]
            proof=objective.certificate(rows,bounds,((j,F(sign)),),weights)
            if not objective.verify(rows,bounds,proof):raise ArithmeticError('Exact objective replay failed')
            a,z=tight[j];tight[j]=(max(a,proof['lower']),z) if sign>0 else (a,min(z,-proof['lower']))
            results.append(dict(index=j,sign=sign,numerical_status=int(result.status),certificate=proof))
    return tuple(tight),results


def main():
    p=argparse.ArgumentParser();p.add_argument('--graph',type=Path,required=True);p.add_argument('--snapshot',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    start=time.perf_counter();metadata=json.loads(a.graph.with_suffix('.json').read_text());snapshot=json.loads(a.snapshot.read_text())
    operators,mapping,declared=lp.expand_graph(a.graph)
    if snapshot['graph_sha256']!=lp.sha(a.graph) or snapshot['result']['operators']!=operators or snapshot['result']['original_mapping']!=mapping:raise ValueError('Snapshot graph mismatch')
    reports=[]
    for event in snapshot['result']['events']:
        if event['empty']:raise ValueError('This projection control requires a nonempty snapshot')
        bounds=tuple(tuple(F(float.fromhex(v)) for v in pair) for pair in event['node_bounds_hex'])
        if len(bounds)!=len(declared):raise ValueError('Incomplete full helper snapshot')
        rows,shared,indices=construct(a.graph,metadata,mapping,bounds)
        result=lp.search(rows,shared,5);tight,certificates=tighten(rows,shared)
        report=dict(id=event['id'],initial=shared,contracted=tight,expanded_helper_indices=indices,
            rows_binding=lp.dual.digest(rows),bounds_binding=lp.dual.digest(shared),phase_one=result,objectives=certificates)
        reports.append(report)
        print(json.dumps(dict(id=event['id'],variables=5,rows=len(rows),phase_one=result['numerical_phase_one_optimum'],
            exact_exclusion=result['exact_dual']['infeasibility_proved'],initial=[[float(v) for v in q] for q in shared],
            contracted=[[float(v) for v in q] for q in tight])),flush=True)
    proof=dict(schema='necessary_shared_screen_power_projection.v1',reports=reports,all_400_observations_used=True,
        graph_sha256=lp.sha(a.graph),snapshot_sha256=lp.sha(a.snapshot),source_sha256=lp.sha(Path(__file__)),
        no_labels_removed=True,full_snapshot_replay_required_before_promotion=True,global_recovery_proved=False,seconds=time.perf_counter()-start)
    a.output.write_text(json.dumps(proof,default=encode,indent=2)+'\n')


if __name__=='__main__':main()
