"""Consume the exact native cuts and a complete freshly replayed interval tree."""
from pathlib import Path
from copy import deepcopy
from fractions import Fraction as F
import sys,json
HERE=Path(__file__).resolve().parent;BASE=HERE.parent;ROOT=BASE.parents[1]
sys.path[:0]=[str(ROOT),str(BASE/'ibex'),str(HERE)]
import risley_lattice.validated_arithmetic
import joint_current_native_v3 as joint
from check_sampled_sign_cones import encode,decode
from verify_cover import graph_contract,audit_events,load_prefix,box
from verify_chain import check_binary,local
from verify_signed_later_native_batch import live_events
from linear_dual import digest

RUN=joint.OUT/'runs'
CUTS_SHA='7134c0b753633b74ab58ab97a10e87000187ae03d10b27085952624d377d34c9'
_CACHE={}


def current():
    key,ctx=joint.context();cuts_path=RUN/'group1_objective_bounds.certificate.json'
    if joint.sha(cuts_path)!=CUTS_SHA:raise ValueError('Changed completed native-contraction theorem')
    cuts=decode(json.loads(cuts_path.read_text()));bindings=dict(cuts['input_and_source_hashes'])
    if (cuts['status']!='VERIFIED_NECESSARY_NATIVE_CONTRACTION' or cuts['global_recovery_proved'] is not False or
        cuts['full_original18_label_scope_preserved'] is not True or cuts['coordinate_supports_recomputed_exactly']!=18 or
        cuts['complete_helper_bounds_freshly_executed'] is not True):raise ValueError('Incomplete or wrong-scope native cuts')
    if digest(cuts['original_label'])!=digest(ctx['cohort']['cells'][0]):raise ValueError('Changed native conditional label')
    for path in (Path(__file__),HERE/'verify_cover.py',HERE/'verify_chain.py',HERE/'verify_signed_later_native_batch.py',cuts_path,
        joint.OUT/'group1.tsv',joint.OUT/'group1.json',RUN/'group1_objective_frontier.tsv',RUN/'group1_objective_cover.json',RUN/'group1_objective_cover.cover.jsonl'):
        bindings[str(path.relative_to(ROOT))]=joint.sha(path)
    for name,h in bindings.items():
        if joint.sha(ROOT/name)!=h:raise ValueError('Changed completed cut/cover dependency')
    return digest((key,bindings)),cuts,bindings


def derive():
    initial,cuts,bindings=current()
    if initial in _CACHE:return deepcopy(_CACHE[initial])
    graph=joint.OUT/'group1.tsv';meta=decode(json.loads(graph.with_suffix('.json').read_text()));cell=cuts['original_label']
    if len(meta['labels'])!=1 or digest(meta['labels'][0])!=digest(cell):raise ValueError('Conditional graph applies to another label')
    record=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json';candidate=record.with_name('candidate.json')
    prior,target,base_graph=graph_contract(joint.cohort.GRAPH,record,candidate)
    if graph.read_text().splitlines()[:20]!=joint.cohort.GRAPH.read_text().splitlines()[:20]:raise ValueError('Conditional graph changed original18 headers')
    exact=tuple(tuple(map(F,p)) for p in cuts['exact_native_box']);outer=tuple(joint.cohort.native.selection.outward(p) for p in exact)
    request=RUN/'group1_objective_frontier.tsv';expected='RISLEY_IBEX_FRONTIER_V1 513 1\n'+str(cell['id'])+' '+' '.join(float(v).hex() for p in outer for v in p)+'\n'
    if request.read_text()!=expected:raise ValueError('Cover root differs from proved necessary outer box')
    run=json.loads((RUN/'group1_objective_cover.json').read_text());strategy,slices=check_binary(run)
    if (run['status']!='completed' or run['result']['mode']!='cover' or run['graph_sha256']!=joint.sha(graph) or
        run['resume_sha256']!=joint.sha(request) or local(run['command'][7]).read_text()!=expected or
        joint.sha(local(run['command'][1]))!=joint.sha(graph)):raise ValueError('Executed cover scope changed')
    events,ignored=load_prefix(RUN/'group1_objective_cover.cover.jsonl')
    if ignored:raise ValueError('Truncated cover event')
    state=audit_events(prior,target,events,run['result'],{cell['id']:tuple(tuple(map(F,p)) for p in outer)},513)
    if state['pending'] or state['covered'] or not run['result']['complete_cover']:raise ValueError('Whole native label remains unresolved')
    arithmetic=live_events(graph,events,strategy,slices)
    if current()[0]!=initial:raise ValueError('A complete scope/runtime dependency changed')
    proof=dict(schema='verified_joint_objective_whole_native_label.v1',status='CERTIFIED_WHOLE_NATIVE_LABEL_EXCLUSION',
        native_key=cell['native_key'],phase=cell['phase'],original_full_native_cell=cell['full_original_native_cell'],
        completed_necessary_cut_certificate_sha256=CUTS_SHA,necessary_exact_native_box=exact,executed_outward_native_box=outer,
        complete_closed_interval_tree_replayed=True,all_contractor_events_freshly_executed=True,
        event_arithmetic_binding=arithmetic,visited_nodes=len(events),closed_splits=state['splits'],empty_terminal_nodes=len(state['excluded']),
        pending_cells=0,original_native_unknowns=18,all_other_native_labels_retained=True,
        full_original_label_scope_preserved=True,dependency_binding=initial,input_and_source_hashes=bindings,
        conditional_graph_sha256=joint.sha(graph),original_graph_header_binding=base_graph,
        arithmetic_trust='Exact rational necessary LP cuts; fresh archived directed-IBEX interval calls; exact closed-cover reconstruction',
        global_recovery_proved=False)
    _CACHE[initial]=deepcopy(proof);return deepcopy(proof)


def verify(proof):
    try:return digest(derive())==digest(proof)
    except (ValueError,TypeError,KeyError,ArithmeticError,OSError,RuntimeError):return False


def main():
    output=RUN/'group1_whole_label.certificate.json'
    if output.exists():raise FileExistsError(output)
    proof=derive();assert verify(proof);rejected=[]
    for name,mutate in (
        ('relabeled_phase',lambda p:p.__setitem__('phase',0)),('false_pending_count',lambda p:p.__setitem__('pending_cells',1)),
        ('false_global_claim',lambda p:p.__setitem__('global_recovery_proved',True)),
        ('missing_interval_replay',lambda p:p.__setitem__('all_contractor_events_freshly_executed',False)),
        ('invented_tree_count',lambda p:p.__setitem__('empty_terminal_nodes',0))):
        q=deepcopy(proof);mutate(q);assert not verify(q);rejected.append(name)
    output.write_text(json.dumps(proof,default=encode,indent=2)+'\n');assert verify(decode(json.loads(output.read_text())))
    controls=dict(status='PASS',certificate_sha256=joint.sha(output),source_sha256=joint.sha(__file__),negative_controls=rejected,
        serialized_complete_scope_and_fresh_arithmetic_verified=True,global_recovery_proved=False)
    (RUN/'group1_whole_label.controls.json').write_text(json.dumps(controls,indent=2)+'\n')
    print(json.dumps(dict(status=proof['status'],native_key=proof['native_key'],phase=proof['phase'],visited_nodes=proof['visited_nodes'],certificate_sha256=joint.sha(output))),flush=True)


if __name__=='__main__':main()
