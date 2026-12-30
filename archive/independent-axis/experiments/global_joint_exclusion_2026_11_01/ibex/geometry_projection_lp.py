"""Four-variable necessary geometry LPs from all observed optical outputs.

For each fixed source-position sign, interval coefficient endpoints provide
two necessary affine inequalities per observation. Coefficients remain
unknown; this is an outer projection, never a feasibility certificate.
"""
from pathlib import Path
from fractions import Fraction as F
import sys,json,time,itertools,argparse
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
import risley_lattice.validated_arithmetic
import linear_probe as lp
from check_sampled_sign_cones import encode


def geometry_outputs(graph,mapping,bounds):
    definitions={};rows=[]
    for line in Path(graph).read_text().splitlines():
        words=line.split()
        if words[0]!='N':continue
        i=int(words[1]);kind=words[2];arity=int(words[3]);children=tuple(map(int,words[4:4+arity]))
        definitions[i]=(kind,children,tuple(F(float.fromhex(v)) for v in words[-2:]))
        if kind!='+' or arity!=4:continue
        terms=[]
        for term,j in zip(children[:3],(None,13,12)):
            op,args,_=definitions.get(term,('',(),None))
            if op!='*' or len(args)!=2:break
            native=[v for v in args if v in ((16,17) if j is None else (j,))]
            if len(native)!=1:break
            terms.append((native[0],args[1] if args[0]==native[0] else args[0]))
        if len(terms)!=3:continue
        source=terms[0][0];coefficients={native:bounds[mapping[coef]] for native,coef in terms}
        rows.append(dict(source=source,coefficients=coefficients,offset=bounds[mapping[children[3]]],
                         output=bounds[mapping[i]],node=i))
    if len(rows)!=400 or sum(r['source']==16 for r in rows)!=200:raise ValueError('Expected all 400 shared-affine observation equations')
    return rows


def construct(outputs,native_bounds,signs):
    indices=(12,13,16,17);small=[native_bounds[j] for j in indices]
    for j,sign in enumerate(signs):
        a,b=small[2+j];small[2+j]=(max(F(0),a),b) if sign>0 else (a,min(F(0),b))
    if any(a>b for a,b in small):return [],None
    if any(small[j][0]<0 for j in (0,1)):raise ValueError('Positive original distances required')
    rows=[]
    for out in outputs:
        lo=[];hi=[]
        for j,native in enumerate(indices):
            if native not in out['coefficients']:continue
            a,b=out['coefficients'][native]
            sign=1 if j<2 else signs[j-2]
            lo.append((j,a if sign>0 else b));hi.append((j,-b if sign>0 else -a))
        rows.append(dict(coefficients=lo,rhs=out['output'][1]-out['offset'][0],rule='necessary_affine_geometry_lower'))
        rows.append(dict(coefficients=hi,rhs=out['offset'][1]-out['output'][0],rule='necessary_affine_geometry_upper'))
    return rows,tuple(small)


def main():
    p=argparse.ArgumentParser();p.add_argument('--group',type=int,choices=(2,3),required=True);a=p.parse_args()
    import joint_current_native_v3 as joint
    directory=joint.OUT;graph=directory/f'group{a.group}.tsv';snap_path=directory/'runs'/f'group{a.group}_snapshot.json'
    output=directory/'runs'/f'group{a.group}_geometry_projection_lp.json'
    if output.exists():raise FileExistsError(output)
    started=time.perf_counter();snapshot=json.loads(snap_path.read_text());operators,mapping,declared=lp.expand_graph(graph)
    if snapshot['graph_sha256']!=joint.sha(graph) or snapshot['result']['operators']!=operators or snapshot['result']['original_mapping']!=mapping:raise ValueError('Snapshot graph mismatch')
    event=snapshot['result']['events'][0]
    if event['empty']:raise ValueError('Already interval-empty')
    bounds=tuple(tuple(F(float.fromhex(v)) for v in pair) for pair in event['node_bounds_hex'])
    if len(bounds)!=len(declared):raise ValueError('Incomplete snapshot')
    outputs=geometry_outputs(graph,mapping,bounds);orthants=[]
    for signs in itertools.product((-1,1),repeat=2):
        rows,small=construct(outputs,bounds[:18],signs)
        result=None if small is None else lp.search(rows,small,5)
        orthants.append(dict(signs=signs,empty_native_orthant=small is None,rows_binding=lp.dual.digest(rows),bounds=small,result=result))
    report=dict(schema='four_native_geometry_projection_proposal.v1',original_native_unknowns=18,
        graph_sha256=joint.sha(graph),snapshot_sha256=joint.sha(snap_path),source_sha256=joint.sha(__file__),
        all_400_observations_used=True,stored_helper_snapshot_used_no_new_live_replay=True,
        orthants=orthants,proposed_whole_label_exclusion=all(r['empty_native_orthant'] or r['result']['exact_dual']['infeasibility_proved'] for r in orthants),
        no_native_labels_removed=True,global_recovery_proved=False,seconds=time.perf_counter()-started)
    output.write_text(json.dumps(report,default=encode,indent=2)+'\n')
    print(json.dumps(dict(group=a.group,variables=4,rows_per_orthant=800,seconds=report['seconds'],
        proposed_exclusion=report['proposed_whole_label_exclusion'],phase_one=[None if r['result'] is None else r['result']['numerical_phase_one_optimum'] for r in orthants])),flush=True)


if __name__=='__main__':main()
