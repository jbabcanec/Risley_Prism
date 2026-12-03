"""Independent native-scope consumer for the proposed exact objective cuts."""
from pathlib import Path
from fractions import Fraction as F
from copy import deepcopy
import json,sys
HERE=Path(__file__).resolve().parent;BASE=HERE.parent;ROOT=BASE.parents[1]
sys.path[:0]=[str(ROOT),str(BASE/'ibex')]
import risley_lattice.validated_arithmetic
import joint_current_native_v3 as joint
import linear_probe as lp
import linear_affine_reduction as reduced
import linear_native_subgraph_v2 as subgraph
import linear_objective_bounds as objective
import snapshot_validation_temporal as interval
from check_sampled_sign_cones import decode,encode

DIRECTORY=joint.OUT;RUN=DIRECTORY/'runs';PROPOSAL=RUN/'group1_native_objective_bounds.json'
CANONICAL_CONTROLS_SHA='8a1a8e008a6a00d9c14cadeddb54be5b0df209570dba6bb1ca68b544a811f79d'
COMPLETED_LP_SHA='b387039787f1abfa242d2b552b5ca1aaf78686f9d47b40b66993a97070d5f72e'


def foundations():
    key,ctx=joint.context();graph=DIRECTORY/'group1.tsv';meta=decode(json.loads(graph.with_suffix('.json').read_text()))
    controls_path=DIRECTORY/'controls.json';completed_path=RUN/'group1_temporal12_affine_lp.json'
    if joint.sha(controls_path)!=CANONICAL_CONTROLS_SHA or joint.sha(completed_path)!=COMPLETED_LP_SHA:raise ValueError('Changed completed canonical/helper receipt')
    controls=json.loads(controls_path.read_text());previous=decode(json.loads(completed_path.read_text()))
    if controls['dependency_binding']!=key or controls['source_sha256']!=joint.sha(joint.__file__):raise ValueError('Conditional graph no longer has its complete current proof context')
    for name,h in controls['graph_and_metadata_hashes'].items():
        if joint.sha(ROOT/name)!=h:raise ValueError('Changed completed conditional graph')
    cell=ctx['cohort']['cells'][0]
    if len(meta['labels'])!=1 or lp.dual.digest(meta['labels'][0])!=lp.dual.digest(cell):raise ValueError('Wrong complete native conditional label')
    if previous['dependency_binding']!=key or lp.dual.digest(previous['cell'])!=lp.dual.digest(cell):raise ValueError('Changed native LP scope')
    requests=DIRECTORY/'group1_requests.tsv';snapshot=RUN/'group1_snapshot.json';saved=json.loads(snapshot.read_text())
    fresh=interval.live_replay(graph,requests)
    operators,mapping,declared=lp.expand_graph(graph)
    for report in (saved,fresh):
        for field,want in (('graph_sha256',joint.sha(graph)),('graph_metadata_sha256',joint.sha(graph.with_suffix('.json'))),
            ('requests_sha256',joint.sha(requests)),('binary_sha256',interval.TRUSTED_BINARY),('source_sha256',interval.TRUSTED_SOURCE)):
            if report[field]!=want:raise ValueError('Changed live helper binding')
        if report['result']['operators']!=operators or report['result']['original_mapping']!=mapping:raise ValueError('Changed full helper graph')
        binary=joint.HERE/'binaries'/report['binary_sha256']
        if joint.sha(binary)!=report['binary_sha256'] or joint.sha(binary.with_suffix('.cpp'))!=report['source_sha256'] or json.loads(binary.with_suffix('.json').read_text())!=report['build']:raise ValueError('Changed archived runtime')
    if saved['result']['events']!=fresh['result']['events']:raise ValueError('Complete fresh helper execution differs')
    events=saved['result']['events'];lines=requests.read_text().splitlines()
    if len(events)!=1 or len(lines)!=2 or lines[0]!='RISLEY_IBEX_REPLAY_V1 1':raise ValueError('Wrong helper event count')
    event=events[0];words=lines[1].split();asked=tuple(tuple(F(float.fromhex(v)) for v in words[2+2*j:4+2*j]) for j in range(18))
    if len(words)!=38 or int(words[0])!=cell['id'] or event['id']!=cell['id'] or words[1]!='1' or asked!=tuple(tuple(map(F,p)) for p in cell['box']) or event['empty']:raise ValueError('Changed complete original-label request')
    bounds=tuple(tuple(F(float.fromhex(v)) for v in p) for p in event['node_bounds_hex'])
    if len(bounds)!=len(declared) or len(event['node_bounds'])!=len(bounds):raise ValueError('Missing helper coordinate')
    for b,initial,printed in zip(bounds,declared,event['node_bounds']):
        if b[0]>b[1] or b!=tuple(map(F,printed)) or (initial and not initial[0]<=b[0]<=b[1]<=initial[1]):raise ValueError('Invalid exact helper enclosure')
    if bounds[:18]!=tuple(tuple(map(F,p)) for p in event['contracted']) or any(not a<=c<=d<=b for (a,b),(c,d) in zip(asked,bounds[:18])):raise ValueError('Native helper scope enlarged')
    ops,small_bounds,projection=subgraph.project(graph,meta,operators,mapping,declared,bounds,(0,1,2,10,20,35,50,75,100,125,150,199),json.loads(joint.cohort.GRAPH.with_suffix('.json').read_text()))
    rows,box,construction=reduced.construct(ops,small_bounds)
    bindings=dict(ctx['bindings']);bindings.update(controls['graph_and_metadata_hashes'])
    for path in (Path(__file__),Path(subgraph.__file__),Path(reduced.__file__),Path(objective.__file__),Path(interval.__file__),
        controls_path,completed_path,snapshot,requests,PROPOSAL,joint.HERE/'probe_joint_native_objective_bounds.py',joint.HERE/'check_linear_objective_bounds.json'):
        bindings[str(path.relative_to(ROOT))]=joint.sha(path)
    return dict(key=key,cell=cell,bounds=bounds,rows=rows,box=box,projection=projection,construction=construction,bindings=bindings)


def check(proposal,base):
    if proposal['global_recovery_proved'] is not False or proposal['final_independent_native_consumer_required'] is not True:raise ValueError('Overstated objective proposal')
    if proposal['dependency_binding']!=base['key'] or lp.dual.digest(proposal['cell'])!=lp.dual.digest(base['cell']):raise ValueError('Different native scope')
    if proposal['completed_LP_report_sha256']!=COMPLETED_LP_SHA or proposal['source_sha256']!=joint.sha(joint.HERE/'probe_joint_native_objective_bounds.py') or proposal['objective_kernel_sha256']!=joint.sha(objective.__file__):raise ValueError('Changed objective producer/source binding')
    if proposal['exact_outer_rows_binding']!=lp.dual.digest(base['rows']) or proposal['exact_outer_bounds_binding']!=lp.dual.digest(base['box']):raise ValueError('Different exact outer relaxation')
    before=base['bounds'][:18]
    if lp.dual.digest(proposal['original_native_box'])!=lp.dual.digest(before):raise ValueError('Changed original necessary box')
    supports={}
    for item in proposal['coordinate_supports']:
        j,sign=item['native_index'],item['direction'];identity=(j,sign)
        if type(j) is not int or j not in range(9,18) or type(sign) is not int or sign not in (-1,1) or identity in supports:raise ValueError('Missing or repeated coordinate direction')
        projected=base['projection']['original_indices'].index(j);coordinate=base['construction']['retained_original_indices'].index(projected)
        proof=item['certificate']
        if tuple(tuple(v) for v in proof['objective'])!=((coordinate,F(sign)),) or not objective.verify(base['rows'],base['box'],proof):raise ValueError('Exact coordinate support does not verify')
        supports[identity]=F(proof['lower'])
    if len(supports)!=18:raise ValueError('Incomplete objective support list')
    after=list(before)
    for j in range(9,18):after[j]=(max(before[j][0],supports[j,1]),min(before[j][1],-supports[j,-1]))
    if any(a>b for a,b in after):raise ValueError('An empty box needs the separate exclusion consumer')
    if lp.dual.digest(proposal['necessary_native_box'])!=lp.dual.digest(after):raise ValueError('Invented native contraction')
    return tuple(after)


def main():
    output=RUN/'group1_objective_bounds.certificate.json'
    if output.exists():raise FileExistsError(output)
    base=foundations();proposal=decode(json.loads(PROPOSAL.read_text()));after=check(proposal,base);rejected=[]
    for name,mutate in (
        ('invented_distance_lower',lambda p:p.__setitem__('necessary_native_box',tuple((F(100),b) if j==12 else (a,b) for j,(a,b) in enumerate(p['necessary_native_box'])))),
        ('false_global_claim',lambda p:p.__setitem__('global_recovery_proved',True)),
        ('changed_support',lambda p:p['coordinate_supports'][0]['certificate'].__setitem__('lower',F(100))),
        ('missing_direction',lambda p:p.__setitem__('coordinate_supports',p['coordinate_supports'][:-1])),
        ('relabeled_phase',lambda p:p['cell'].__setitem__('phase',0))):
        bad=deepcopy(proposal);mutate(bad)
        try:check(bad,base)
        except ValueError:rejected.append(name)
        else:raise AssertionError('Accepted corrupted objective contraction: '+name)
    if joint.context()[0]!=base['key']:raise ValueError('Native scope changed during verification')
    for name,h in base['bindings'].items():
        if joint.sha(ROOT/name)!=h:raise ValueError('Proof source/artifact changed')
    result=dict(schema='verified_joint_native_objective_contraction.v1',status='VERIFIED_NECESSARY_NATIVE_CONTRACTION',
        original_label=base['cell'],input_and_source_hashes=base['bindings'],dependency_binding=lp.dual.digest(base['bindings']),
        exact_native_box=after,coordinate_supports_recomputed_exactly=18,complete_helper_bounds_freshly_executed=True,
        completed_canonical_graph_receipt_reused=CANONICAL_CONTROLS_SHA,full_original18_label_scope_preserved=True,
        native_labels_excluded=0,all_other_labels_retained=True,tightened_coordinates=[j for j in range(18) if after[j]!=base['bounds'][j]],
        negative_controls=rejected,numerical_objective_values_not_used_as_bounds=True,global_recovery_proved=False)
    output.write_text(json.dumps(result,default=encode,indent=2)+'\n')
    if lp.dual.digest(decode(json.loads(output.read_text())))!=lp.dual.digest(result):raise ValueError('Contraction serialization changed')
    outer=[joint.cohort.native.selection.outward(p) for p in after]
    text='RISLEY_IBEX_FRONTIER_V1 513 1\n'+str(base['cell']['id'])+' '+' '.join(float(v).hex() for p in outer for v in p)+'\n'
    (RUN/'group1_objective_frontier.tsv').write_text(text,encoding='utf8',newline='\n')
    print(json.dumps(dict(status=result['status'],tightened_coordinates=result['tightened_coordinates'],certificate_sha256=joint.sha(output),global_recovery_proved=False)),flush=True)


if __name__=='__main__':main()
