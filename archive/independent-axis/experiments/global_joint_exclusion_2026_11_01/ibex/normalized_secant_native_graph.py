"""Exact source-eliminated affine comparisons for the temporal native DAG.

For each qualified port, all gains are positive. Dividing the exact affine
transfer by A1*A2*A3 gives a common source+6*T0+3*g1, which cancels between
samples on the SAME scalar axis. All remaining geometry remains unknown.
These equations supplement the original graph; they never replace priors.
"""
from pathlib import Path
from fractions import Fraction as F
import argparse,json,hashlib
import normalized_temporal_native_graph as base
HERE=base.HERE;ROOT=base.ROOT;plain=base.plain;sha=base.sha

def build(record,candidate,indices):
    query=base.build(record,candidate,indices);g=base.original.DAG()
    g.rows=[dict(row) for row in query['definitions']]
    g.cache={(row['op'],tuple(row['children'])):row['name'] for row in g.rows}
    for row in query['node_enclosures']:g.bound(row['name'],row['lower'],row['upper'],'inherited_proved_outer_bound')
    stages={(row['sample'],row['axis'],row['prism']):row for row in query['stage_bindings']}
    ports=[];pairs=[]
    for axis in (0,1):
        available=[]
        for k in query['indices']:
            S=[stages[k,axis,j] for j in range(3)]
            if not all(F(s['gain_floor'])>0 for s in S):continue
            A1,A2,A3=[s['gain'] for s in S];a12=g.mul(A1,A2);a123=g.mul(A1,A2,A3)
            # g1=x_beam/sqrt(n1^2-x_beam^2) is exactly shared across time.
            h=g.mul('3',g.add(g.div(S[1]['glass'],A1),g.div(S[2]['glass'],a12)))
            b=g.add(g.div(S[0]['slope'],A1),g.div(S[1]['slope'],a12))
            c=g.div(S[2]['slope'],a123);z=g.div(query['outputs'][k][axis],a123)
            port=dict(sample=k,axis=axis,h=h,b=b,c=c,z=z,first_glass=S[0]['glass'])
            available.append(port);ports.append(port)
        for i,p in enumerate(available):
            for q in available[:i]:
                if p['first_glass']!=q['first_glass']:raise ValueError('The common entry glass slope is not structurally identical')
                rhs=g.add(g.sub(p['h'],q['h']),g.mul('gap',g.sub(p['b'],q['b'])),g.mul('d_W',g.sub(p['c'],q['c'])))
                equation=g.sub(g.sub(p['z'],q['z']),rhs)
                g.bound(equation,0,0,'exact_same_axis_source_eliminated_affine_comparison')
                pairs.append(dict(axis=axis,k=p['sample'],l=q['sample'],zero=equation))
    query['definitions']=g.rows
    query['node_enclosures']=base.original.node_enclosures(g,query['foundations']['prior'],query['pi_enclosure'],query['degree_enclosure'])
    query['foundations']['source_hashes'][str(Path(__file__).relative_to(ROOT))]=sha(Path(__file__))
    query['secant_ports']=ports;query['secant_pairs']=pairs
    query['secant_identity']='P/a=S+6*T0+3*g1+3*g2/A1+3*g3/(A1*A2)+gap*(T1/A1+T2/(A1*A2))+d*T3/a'
    return query

def metadata(query,text,record_path,candidate_path):
    return dict(schema='risley.normalized_source_eliminated_native_DAG.v1',graph_sha256=hashlib.sha256(text.encode()).hexdigest(),
        record_sha256=sha(record_path),candidate_sha256=sha(candidate_path),source_hashes=query['foundations']['source_hashes'],
        indices=list(query['indices']),native_unknowns=18,original_prior_unchanged=True,exact_native_target='1/1000',
        foundations=query['foundations'],stage_bindings=query['stage_bindings'],rotor_bindings=query['rotor_bindings'],
        secant_ports=query['secant_ports'],secant_pairs=query['secant_pairs'],secant_identity=query['secant_identity'],
        same_axis_only=True,positive_gains_only=True,no_source_or_geometry_calibration=True,
        nodes=len(query['definitions']),candidate_only_in_target_header=True,truth_read=False,global_recovery_proved=False)

def canonical(indices):
    discovery=ROOT/'experiments/global_recovery_2026_11_01/discovery';rp=discovery/'record.json';cp=discovery/'candidate.json'
    query=build(json.loads(rp.read_text()),json.loads(cp.read_text())['result']['parameters'],indices)
    text=base.render(query);return text,metadata(query,text,rp,cp)

def export(indices,path):
    text,meta=canonical(indices);path=Path(path)
    if path.exists() or path.with_suffix('.json').exists():raise FileExistsError(path)
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(text,encoding='utf8',newline='\n')
    path.with_suffix('.json').write_text(json.dumps(plain(meta),indent=2)+'\n')
    print(json.dumps(dict(graph_sha256=meta['graph_sha256'],nodes=meta['nodes'],comparison_rows=len(meta['secant_pairs']))),flush=True)
    return meta

def verify(path):
    try:
        path=Path(path);stored=json.loads(path.with_suffix('.json').read_text());text,meta=canonical(stored['indices'])
        return text.encode()==path.read_bytes() and plain(meta)==stored
    except (ValueError,TypeError,KeyError,ArithmeticError,OSError):return False

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    indices=json.loads((HERE/'normalized_temporal/graph_12_matched.json').read_text())['indices'];export(indices,args.output)
