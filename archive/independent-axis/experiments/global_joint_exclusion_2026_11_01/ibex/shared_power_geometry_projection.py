"""Join exact shared geometry and optical powers in one nine-variable LP.

All coefficients come from the canonical optical DAG. LP proposals are
checked with rational bounded dual supports. Snapshot inputs still require
full independent contractor replay before any exclusion can be promoted.
"""
from pathlib import Path
from fractions import Fraction as F
import argparse,json,time
import shared_power_projection_lp as power
import shared_power_native_graph as graph
from check_sampled_sign_cones import encode


def bindings(query):
    g=graph.base.original.DAG();g.rows=list(query['definitions'])
    g.cache={(r['op'],tuple(r['children'])):r['name'] for r in g.rows}
    initial=len(g.rows)
    stages={(r['sample'],r['axis'],r['prism']):r for r in query['stage_bindings']}
    ports=[]
    for k in query['indices']:
        for axis in (0,1):
            r=[stages[k,axis,j] for j in range(3)]
            A1,A2,A3=[s['gain'] for s in r];g1,g2,g3=[s['glass'] for s in r]
            T1,T2,T3=[s['slope'] for s in r];x=r[0]['x']
            T0=g.div(x,g.op('sqrt',g.sub('1',g.square(x))))
            a=g.mul(A1,A2,A3);b=g.mul(A3,g.add(g.mul(A2,T1),T2))
            offset=g.add(g.mul(a,g.add(g.mul('6',T0),g.mul('3',g1))),
                         g.mul('3',A3,g.add(g.mul(A2,g2),g3)))
            ports.append(dict(sample=k,axis=axis,source_gain=a,gap_gain=b,
                              screen_gain=T3,offset=offset,observed=r[2]['position'],beam=x))
    if len(g.rows)!=initial:raise ValueError('Affine bindings are not existing canonical graph nodes')
    return ports


def construct(graph_path,metadata,query,mapping,bounds):
    rows,shared,indices=power.construct(graph_path,metadata,mapping,bounds)
    first=18+int(next(r.split()[1] for r in Path(graph_path).read_text().splitlines() if r.startswith('CONSTANTS ')))
    def index(name):return mapping[first+int(name[1:])]
    def bound(name):return bounds[index(name)]
    ids=tuple(indices)+(mapping[16],mapping[17],mapping[13],mapping[12])
    box=tuple(shared)+tuple(bounds[j] for j in ids[5:])
    if box[7][0]<0 or box[8][0]<=0:raise ValueError('Original positive geometry scope changed')
    ports=bindings(query)
    for port in ports:
        axis=port['axis'];alo,ahi=bound(port['source_gain']);blo,bhi=bound(port['gap_gain'])
        tlo,thi=bound(port['screen_gain']);olo,ohi=bound(port['offset']);ylo,yhi=bound(port['observed'])
        mid=(alo+ahi)/2;radius=(ahi-alo)/2*max(abs(v) for v in box[5+axis])
        rows.append(dict(coefficients=[(5+axis,mid),(7,blo),(8,tlo)],rhs=yhi-olo+radius,
                         rule='necessary_common_native_geometry_lower'))
        rows.append(dict(coefficients=[(5+axis,-mid),(7,-bhi),(8,-thi)],rhs=-ylo+ohi+radius,
                         rule='necessary_common_native_geometry_upper'))
    # B_j=d*alpha_j and H_axis=d*sin(beam_axis), with the SAME unknown d.
    factors=list(metadata['shared_power_bindings'][0]['powers'])+[next(p['beam'] for p in ports if p['axis']==axis) for axis in (0,1)]
    for j,name in enumerate(factors):
        lo,hi=bound(name)
        rows.append(dict(coefficients=[(j,F(1)),(8,-hi)],rhs=F(0),rule='common_screen_factor_upper'))
        rows.append(dict(coefficients=[(j,F(-1)),(8,lo)],rhs=F(0),rule='common_screen_factor_lower'))
    return rows,box,ids


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--graph',type=Path,required=True)
    ap.add_argument('--snapshot',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    started=time.perf_counter();metadata=json.loads(args.graph.with_suffix('.json').read_text());snapshot=json.loads(args.snapshot.read_text())
    discovery=power.ROOT/'experiments/global_recovery_2026_11_01/discovery'
    query=graph.build(json.loads((discovery/'record.json').read_text()),json.loads((discovery/'candidate.json').read_text())['result']['parameters'])
    if graph.base.render(query).encode()!=args.graph.read_bytes():raise ValueError('Noncanonical optical graph')
    operators,mapping,declared=power.lp.expand_graph(args.graph)
    if snapshot['graph_sha256']!=power.lp.sha(args.graph) or snapshot['result']['operators']!=operators or snapshot['result']['original_mapping']!=mapping:
        raise ValueError('Snapshot graph mismatch')
    reports=[]
    for event in snapshot['result']['events']:
        if event['empty']:raise ValueError('Nonempty snapshot required')
        bounds=tuple(tuple(F(float.fromhex(v)) for v in pair) for pair in event['node_bounds_hex'])
        if len(bounds)!=len(declared):raise ValueError('Incomplete snapshot')
        rows,box,ids=construct(args.graph,metadata,query,mapping,bounds)
        result=power.lp.search(rows,box,5);tight,proofs=power.tighten(rows,box)
        report=dict(id=event['id'],initial=box,contracted=tight,expanded_helper_indices=ids,
                    rows_binding=power.lp.dual.digest(rows),bounds_binding=power.lp.dual.digest(box),
                    phase_one=result,objectives=proofs)
        reports.append(report)
        print(json.dumps(dict(id=event['id'],variables=len(box),rows=len(rows),
            exact_exclusion=result['exact_dual']['infeasibility_proved'],
            initial_geometry=[[float(v) for v in q] for q in box[5:]],
            contracted_geometry=[[float(v) for v in q] for q in tight[5:]])),flush=True)
    output=dict(schema='necessary_shared_power_geometry_projection.v1',reports=reports,
        graph_sha256=power.lp.sha(args.graph),snapshot_sha256=power.lp.sha(args.snapshot),
        source_sha256=power.lp.sha(Path(__file__)),no_labels_removed=True,
        full_snapshot_replay_required_before_promotion=True,all18_original_priors_preserved=True,
        global_recovery_proved=False,seconds=time.perf_counter()-started)
    args.output.write_text(json.dumps(output,default=encode,indent=2)+'\n')


if __name__=='__main__':main()
