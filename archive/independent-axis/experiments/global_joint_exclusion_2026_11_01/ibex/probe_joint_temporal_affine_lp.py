"""Bounded exact-dual search on current full-record joint native constraints.

Canonical conditional graphs and all interval helpers are freshly replayed.
Numerical status never removes a native label. Any strict exact dual still
requires a final independent cover consumer before the global count changes.
"""
from pathlib import Path
from fractions import Fraction as F
import argparse,json,sys,time
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
import risley_lattice.validated_arithmetic
import joint_current_native_v3 as joint
import linear_probe as lp
import linear_affine_reduction as reduced
import linear_native_subgraph_v2 as subgraph
import snapshot_validation_temporal as snapshot_gate
from check_sampled_sign_cones import encode,decode


def main():
    p=argparse.ArgumentParser();p.add_argument('--group',type=int,choices=(1,2,3),required=True)
    p.add_argument('--seconds',type=float,default=30);a=p.parse_args()
    if not 0<a.seconds<=60:raise ValueError('Bounded solver budget required')
    directory=joint.OUT;graph=directory/f'group{a.group}.tsv';requests=directory/f'group{a.group}_requests.tsv'
    run=directory/'runs';run.mkdir(exist_ok=True);output=run/f'group{a.group}_temporal12_affine_lp.json'
    if output.exists():raise FileExistsError(output)
    print(json.dumps(dict(stage='canonical_current_joint_graph',group=a.group)),flush=True)
    controls=json.loads((directory/'controls.json').read_text())
    if controls['status']!='PASS' or controls['source_sha256']!=joint.sha(joint.__file__):raise ValueError('Completed canonical graph controls changed')
    for name,h in controls['graph_and_metadata_hashes'].items():
        if joint.sha(joint.ROOT/name)!=h:raise ValueError('Completed conditional graph changed')
    current,_=joint.context()
    if current!=controls['dependency_binding']:raise ValueError('Current complete native ancestry changed')
    metadata=decode(json.loads(graph.with_suffix('.json').read_text()));cell=metadata['labels'][0]
    initial,ctx=joint.context();snapshot_path=run/f'group{a.group}_snapshot.json'
    snapshot=json.loads(snapshot_path.read_text());fresh=snapshot_gate.live_replay(graph,requests)
    operators,mapping,declared=lp.expand_graph(graph)
    for report in (snapshot,fresh):
        for field,want in (('graph_sha256',joint.sha(graph)),('graph_metadata_sha256',joint.sha(graph.with_suffix('.json'))),
            ('requests_sha256',joint.sha(requests)),('binary_sha256',snapshot_gate.TRUSTED_BINARY),('source_sha256',snapshot_gate.TRUSTED_SOURCE)):
            if report[field]!=want:raise ValueError('Snapshot binding differs: '+field)
        binary=joint.HERE/'binaries'/report['binary_sha256']
        if joint.sha(binary)!=report['binary_sha256'] or joint.sha(binary.with_suffix('.cpp'))!=report['source_sha256'] or json.loads(binary.with_suffix('.json').read_text())!=report['build']:raise ValueError('Snapshot runtime changed')
        if report['result']['operators']!=operators or report['result']['original_mapping']!=mapping:raise ValueError('Snapshot operator graph changed')
    if snapshot['result']['events']!=fresh['result']['events']:raise ValueError('Fresh helper replay differs')
    events=snapshot['result']['events'];lines=requests.read_text().splitlines()
    if len(events)!=1 or len(lines)!=2 or lines[0]!='RISLEY_IBEX_REPLAY_V1 1':raise ValueError('One conditional label required')
    event=events[0];words=lines[1].split()
    asked=tuple(tuple(F(float.fromhex(v)) for v in words[2+2*j:4+2*j]) for j in range(18))
    if len(words)!=38 or words[1]!='1' or int(words[0])!=cell['id'] or event['id']!=cell['id'] or asked!=tuple(tuple(map(F,p)) for p in cell['box']):raise ValueError('Conditional snapshot label/scope changed')
    if event['empty']:raise ValueError('Interval-empty: use whole-label replay route')
    bounds=tuple(tuple(F(float.fromhex(v)) for v in p) for p in event['node_bounds_hex'])
    if len(bounds)!=len(declared) or len(event['node_bounds'])!=len(bounds):raise ValueError('Missing helper bounds')
    for actual,original,printed in zip(bounds,declared,event['node_bounds']):
        if actual[0]>actual[1] or actual!=tuple(map(F,printed)) or (original and not original[0]<=actual[0]<=actual[1]<=original[1]):raise ValueError('Invalid helper enclosure')
    if bounds[:18]!=tuple(tuple(map(F,p)) for p in event['contracted']) or any(not a<=c<=d<=b for (a,b),(c,d) in zip(asked,bounds[:18])):raise ValueError('Native request enlarged')
    print(json.dumps(dict(stage='exact_affine_rows',group=a.group,original_variables=len(bounds))),flush=True)
    chosen=(0,1,2,10,20,35,50,75,100,125,150,199)
    projected,projected_bounds,projection=subgraph.project(graph,metadata,operators,mapping,declared,bounds,chosen,json.loads(joint.cohort.GRAPH.with_suffix('.json').read_text()))
    rows,small,construction=reduced.construct(projected,projected_bounds)
    print(json.dumps(dict(stage='phase_one_search',variables=len(small),rows=len(rows),construction_seconds=construction['seconds'])),flush=True)
    result=lp.search(rows,small,a.seconds)
    weights=[F(0)]*len(rows)
    for i,w in result['exact_dual']['active_weights']:weights[i]=F(w)
    if lp.dual.digest(lp.dual.exact_certificate(rows,small,weights))!=lp.dual.digest(result['exact_dual']):raise ValueError('Exact dual reconstruction failed')
    final,_=joint.context()
    if final!=initial:raise ValueError('Native dependencies changed')
    report=dict(schema='current_joint_temporal_selected_native_affine_LP_control.v2',group=a.group,cell=cell,
        graph_sha256=joint.sha(graph),metadata_sha256=joint.sha(graph.with_suffix('.json')),snapshot_sha256=joint.sha(snapshot_path),
        requests_sha256=joint.sha(requests),source_sha256=joint.sha(__file__),
        dependency_binding=initial,input_and_source_hashes=ctx['bindings'],complete_fresh_canonical_graph_and_helper_replay=True,
        exact_original_node_bounds_binding=lp.dual.digest(bounds),projection=projection,construction=construction,result=result,
        all_original18_parameters_remain_unknown=True,native_promotion_requires_final_independent_consumer=True,
        no_unselected_labels_removed=True,global_recovery_proved=False)
    output.write_text(json.dumps(report,default=encode,indent=2)+'\n')
    print(json.dumps(dict(group=a.group,cell_id=cell['id'],variables=len(small),rows=len(rows),
        phase_one=result['numerical_phase_one_optimum'],numerical_seconds=result['numerical_seconds'],
        exact_margin=str(result['exact_dual']['exact_margin']),status=result['status'])),flush=True)


if __name__=='__main__':main()
