"""Exact structural audit and checkpoint recovery of a native IBEX cover.

This verifies coverage, data binding and target containment. Contractor
arithmetic is a separate obligation; a structurally valid tree is not by
itself an optical exclusion proof. Complete JSONL events survive a hard kill;
an incomplete last event leaves its entire parent pending.
"""
from fractions import Fraction as F
from pathlib import Path
import argparse
from contextlib import redirect_stdout
import hashlib
import io
import json
import math
import os
import sys
from tempfile import TemporaryDirectory

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
if sys.version_info[:2]==(3,12):sys.path.insert(0,str(ROOT/'.codex-deps'))
sys.path.insert(0,str(ROOT))
from risley_lattice.exact_prior import export_prior,NATIVE_NAMES

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def finite(value):
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):
        raise ValueError('Finite binary64 endpoint required')
    return F(value)
def box(value):
    if not isinstance(value,list) or len(value)!=18:raise ValueError('Expected eighteen intervals')
    result=[]
    for pair in value:
        if not isinstance(pair,list) or len(pair)!=2:raise ValueError('Expected an interval pair')
        lo,hi=map(finite,pair)
        if lo>hi:raise ValueError('Reversed interval')
        result.append((lo,hi))
    return tuple(result)
def subset(a,b):return all(c<=lo<=hi<=d for (lo,hi),(c,d) in zip(a,b))
def hexbox(b):return [[float(lo).hex(),float(hi).hex()] for lo,hi in b]

def graph_contract(path,record_path,candidate_path):
    lines=Path(path).read_text().splitlines()
    if lines[:2]!=['RISLEY_IBEX_DAG_V1','18']:raise ValueError('Unsupported graph schema')
    expected=export_prior()['coordinates']
    candidate=json.loads(Path(candidate_path).read_text())['result']['parameters']
    meta=json.loads(Path(path).with_suffix('.json').read_text())
    if meta['graph_sha256']!=sha(path):raise ValueError('Graph hash mismatch')
    if meta['record_sha256']!=sha(record_path):raise ValueError('Record hash mismatch')
    if meta['candidate_sha256']!=sha(candidate_path):raise ValueError('Candidate hash mismatch')
    record=json.loads(Path(record_path).read_text())
    if record['model']!='independent_axis' or record['clock']!='ideal_k_over_20':
        raise ValueError('Model/clock mismatch')
    prior=[];target=[]
    for j,line in enumerate(lines[2:20]):
        fields=line.split()
        if len(fields)!=7 or fields[:2]!=['P',NATIVE_NAMES[j]]:raise ValueError('Parameter order changed')
        values=[float.fromhex(v) for v in fields[2:]]
        lo,hi,center,tl,th=map(finite,values)
        if lo>hi or tl>th:raise ValueError('Reversed graph interval')
        native_lo,native_hi=[F(*p) for p in expected[j]['native_interval']]
        if not lo<=native_lo<=native_hi<=hi:raise ValueError('Original prior was narrowed')
        if center!=F(candidate[j]):raise ValueError('Candidate center changed')
        if not center-F(1,1000)<=tl<=th<=center+F(1,1000):
            raise ValueError('Acceptance box exceeds exact native .001')
        prior.append((lo,hi));target.append((tl,th))
    return tuple(prior),tuple(target),dict(graph_sha256=sha(path),
        record_sha256=sha(record_path),candidate_sha256=sha(candidate_path),
        model=record['model'],clock=record['clock'],exact_native_tolerance='1/1000',
        original_full_prior_covered=True)

def canonical_graph_replay(path):
    """Rebuild the graph from the frozen observations and audited compiler.

    Byte equality prevents a changed optical equation or helper bound from
    acquiring provenance merely by changing an adjacent JSON hash.
    """
    path=Path(path);meta=json.loads(path.with_suffix('.json').read_text())
    sys.path.insert(0,str(HERE.parent/'ibex'))
    if meta.get('schema')=='risley.normalized_native_DAG.v1':
        import normalized_native_graph
        if not normalized_native_graph.verify(path):raise ValueError('Normalized optical compilation or foundations changed')
        return dict(canonical_graph_sha256=sha(path),
                    canonical_exporter_sha256=sha(Path(normalized_native_graph.__file__)),
                    canonical_source_hashes=meta['source_hashes'])
    from export_graph import export
    # Always reconstruct: a stale cache is not evidence for current sources.
    with TemporaryDirectory(dir=HERE) as work:
        rebuilt=Path(work)/'canonical.tsv'
        with redirect_stdout(io.StringIO()):
            export(tuple(meta['indices']),rebuilt,joint_cuts=meta.get('joint_cuts',False),
                   normal_gap=meta.get('normal_gap',False),
                   critical_second=meta.get('critical_second',False),
                   rotor_amplitude=meta.get('rotor_amplitude',False),
                   zero_time_rotor=meta.get('zero_time_rotor',False),
                   zero_time_cell=meta.get('zero_time_cell',False),
                   prefix_amplitude=meta.get('prefix_amplitude',False),
                   separate_prefix_templates=meta.get('separate_prefix_templates'),
                   clip_native_prefix=meta.get('clip_native_prefix',False),
                   stage_prefix=meta.get('stage_prefix',False),
                   actual_port_caps=meta.get('actual_port_caps',False),
                   paired_rotors=meta.get('paired_rotors',False))
        if rebuilt.read_bytes()!=path.read_bytes():raise ValueError('Graph differs from canonical optical compilation')
        fresh=json.loads(rebuilt.with_suffix('.json').read_text())
    for key in ('record_sha256','candidate_sha256','indices','exact_native_tolerance'):
        if fresh[key]!=meta[key]:raise ValueError('Canonical graph input binding changed')
    for proof_key in ('joint_proof','normal_gap_proof','critical_second_proof','rotor_amplitude_proof','zero_time_rotor_proof','zero_time_cell_proof','prefix_amplitude_proof','separate_prefix_proof','stage_prefix_proof','actual_port_caps_proof','paired_rotor_proof'):
        stack=[meta.get(proof_key,{})]
        while stack:
            item=stack.pop()
            if isinstance(item,list):stack.extend(item)
            elif isinstance(item,dict):
                for source,digest in item.get('source_hashes',{}).items():
                    if sha(ROOT/source)!=digest:raise ValueError('Changed graph proof source: '+source)
                stack.extend(value for key,value in item.items() if key!='source_hashes' and isinstance(value,(dict,list)))
    return dict(canonical_graph_sha256=sha(path),
                canonical_exporter_sha256=fresh['exporter_sha256'],
                canonical_source_hashes=fresh['source_hashes'])

def audit_events(prior,target,events,final=None,initial_pending=None,initial_next_id=2):
    pending={1:prior} if initial_pending is None else dict(initial_pending)
    if type(initial_next_id) is not int or initial_next_id<2:
        raise ValueError('Invalid initial node counter')
    if any(type(i) is not int or not 0<i<initial_next_id or not subset(b,prior)
           for i,b in pending.items()):raise ValueError('Invalid initial frontier')
    seen=set(pending);excluded=[];covered=[];splits=0;calls=0
    for event in events:
        if not isinstance(event,dict):raise ValueError('Event object required')
        identity=event.get('id')
        if type(identity) is not int or identity not in pending:raise ValueError('Missing/duplicate pending node')
        original=pending.pop(identity)
        if box(event['input'])!=original:raise ValueError('Input cell differs from covered cell')
        rounds=event['rounds']
        if type(rounds) is not int or rounds<0:raise ValueError('Invalid contractor call count')
        calls+=rounds
        action=event['action'];empty=event['empty']
        if type(empty) is not bool:raise ValueError('Boolean emptiness required')
        if empty:
            if action!='excluded' or 'contracted' in event:raise ValueError('Invalid empty event')
            excluded.append(identity)
            continue
        contracted=box(event['contracted'])
        if not subset(contracted,original):raise ValueError('Contractor enlarged its cell')
        if action=='accuracy_covered':
            if not subset(contracted,target):raise ValueError('Inaccurate cell was accepted')
            covered.append(identity)
        elif action=='split':
            dim=event['dimension'];mid=finite(event['midpoint']);children=event['children']
            if type(dim) is not int or not 0<=dim<18:raise ValueError('Invalid split dimension')
            lo,hi=contracted[dim]
            if not lo<mid<hi:raise ValueError('Split midpoint is not interior')
            if (not isinstance(children,list) or len(children)!=2 or
                    any(type(i) is not int or i<initial_next_id or i in seen for i in children) or children[0]==children[1]):
                raise ValueError('Invalid child identities')
            left,right=list(contracted),list(contracted)
            left[dim]=(lo,mid);right[dim]=(mid,hi)
            pending[children[0]]=tuple(left);pending[children[1]]=tuple(right)
            seen.update(children);splits+=1
        elif action in ('frontier','unsplittable_frontier'):
            pending[identity]=contracted
        else:raise ValueError('Unknown event action')
    if final is not None:
        actual={}
        for entry in final['frontier']:
            identity=entry['id']
            if type(identity) is not int or identity in actual:raise ValueError('Duplicate frontier identity')
            actual[identity]=box(entry['box'])
        if actual!=pending:raise ValueError('Final frontier omits or alters covered cells')
        expected=dict(visited=len(events),excluded=len(excluded),accuracy_covered=len(covered),
                      splits=splits,frontier_count=len(pending),complete_cover=not pending)
        if any(final.get(k)!=v for k,v in expected.items()):raise ValueError('Incorrect cover counters')
        if 'next_id' in final and final['next_id']!=max([initial_next_id-1,*seen])+1:
            raise ValueError('Incorrect next node identity')
    return dict(pending=pending,excluded=excluded,covered=covered,splits=splits,calls=calls,
                next_id=max([initial_next_id-1,*seen])+1,processed=len(events))

def load_prefix(path):
    raw=Path(path).read_bytes();lines=raw.splitlines(keepends=True);events=[];ignored=0
    for j,line in enumerate(lines):
        if not line.endswith(b'\n'):
            if j!=len(lines)-1:raise ValueError('Internal truncated event')
            ignored=len(line);break
        events.append(json.loads(line))
    return events,ignored

def verify(graph,run_path,log_path,record,candidate,initial=None):
    prior,target,binding=graph_contract(graph,record,candidate)
    binding.update(canonical_graph_replay(graph))
    run=json.loads(Path(run_path).read_text())
    if run['graph_sha256']!=binding['graph_sha256']:raise ValueError('Run graph changed')
    events,ignored=load_prefix(log_path)
    final=run.get('result') if run.get('status')=='completed' else None
    if final is not None and final.get('mode') not in ('contract','cover','sweep'):raise ValueError('Not a cover execution')
    if final is not None and ignored:raise ValueError('Completed execution has a truncated event')
    pending=None;next_id=2
    if initial is not None:
        if initial['native_prior_hex']!=hexbox(prior) or initial['target_hex']!=hexbox(target):
            raise ValueError('Checkpoint prior/target changed')
        for key in ('record_sha256','candidate_sha256','model','clock','exact_native_tolerance'):
            if initial['binding'][key]!=binding[key]:raise ValueError('Checkpoint data/model changed')
        pending={cell['id']:box([[float.fromhex(a),float.fromhex(b)] for a,b in cell['box_hex']])
                 for cell in initial['frontier']}
        if len(pending)!=len(initial['frontier']):raise ValueError('Duplicate checkpoint cell')
        next_id=initial['next_id']
    state=audit_events(prior,target,events,final,pending,next_id)
    return dict(schema='risley.ibex.structural_cover.v1',status='STRUCTURAL_COVER_VALID',
        binding=binding,run_sha256=sha(run_path),event_log_sha256=sha(log_path),
        graph_path=str(Path(graph).resolve()),run_path=str(Path(run_path).resolve()),
        event_log_path=str(Path(log_path).resolve()),
        binary_sha256=run['binary_sha256'],contractor_source_sha256=run['source_sha256'],
        complete_partition_retained=True,contractor_arithmetic_replayed=False,
        global_recovery_proved=False,
        interpretation='Only partition/target/data binding verified. Each optical contraction/exclusion still requires trusted contractor replay.',
        processed_events=state['processed'],contractor_calls=state['calls'],
        excluded_leaves=len(state['excluded']),accuracy_covered_leaves=len(state['covered']),
        split_count=state['splits'],frontier_count=len(state['pending']),
        frontier_empty=not state['pending'],ignored_partial_event_bytes=ignored,
        next_id=state['next_id'],native_prior_hex=hexbox(prior),target_hex=hexbox(target),
        frontier=[dict(id=i,box_hex=hexbox(b)) for i,b in sorted(state['pending'].items())])

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--graph',type=Path,required=True)
    parser.add_argument('--run',type=Path,required=True);parser.add_argument('--log',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    discovery=ROOT/'experiments/global_recovery_2026_11_01/discovery'
    result=verify(args.graph,args.run,args.log,discovery/'record.json',discovery/'candidate.json')
    args.output.parent.mkdir(exist_ok=True,parents=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('frontier','native_prior_hex','target_hex')},indent=2))
