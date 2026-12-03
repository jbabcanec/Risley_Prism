"""Replayable continuation of the exact Fourier full-prior partition.

Python checks the complete partition and every binary64 endpoint exactly.
IBEX arithmetic remains an explicitly trusted numerical dependency. A second
execution must reproduce each contraction before this module marks a stage
arithmetically replayed. No partial cover is a global recovery certificate.
"""
from pathlib import Path
from fractions import Fraction as F
from copy import deepcopy
import argparse,json,sys
from verify_cover import (HERE,ROOT,audit_events,box,canonical_graph_replay,
                          graph_contract,hexbox,load_prefix,sha)

IBEX=HERE.parent/'ibex'
DISCOVERY=ROOT/'experiments/global_recovery_2026_11_01/discovery'

def same_checkpoint(fresh,saved):
    # Adding an unused exporter option need not invalidate an earlier graph.
    # canonical_graph_replay has just rebuilt and BYTE-COMPARED that graph.
    # Only the current reconstructor's identity can differ; all graph, data,
    # theorem source, run, replay, coverage and endpoint fields must match.
    fresh,saved=deepcopy(fresh),deepcopy(saved)
    for report in (fresh,saved):report['binding'].pop('canonical_exporter_sha256',None)
    return fresh==saved

def local(path):
    path=str(path)
    linux='/mnt/c/'+str(ROOT).replace('\\','/')[3:]
    if path.startswith(linux+'/'):return ROOT/path[len(linux)+1:]
    return Path(path)

def decoded_frontier(certificate):
    result={}
    for cell in certificate['frontier']:
        identity=cell['id']
        if type(identity) is not int or identity in result:raise ValueError('Duplicate initial cell')
        result[identity]=box([[float.fromhex(lo),float.fromhex(hi)] for lo,hi in cell['box_hex']])
    return result

def check_seed(path):
    from spectral_seed import build
    expected,events=build()
    actual=json.loads(Path(path).read_text())
    if actual!=expected:raise ValueError('Seed differs from exact Fourier proof replay')
    logged,ignored=load_prefix(Path(path).with_suffix('.cover.jsonl'))
    if ignored or logged!=events:raise ValueError('Seed partition log changed')
    return actual

def check_binary(run):
    binary=IBEX/'binaries'/run['binary_sha256']
    if sha(binary)!=run['binary_sha256']:raise ValueError('Binary hash mismatch')
    saved=json.loads(binary.with_suffix('.json').read_text())
    if saved!=run['build_manifest']:raise ValueError('Build manifest changed')
    if sha(binary.with_suffix('.cpp'))!=saved['source_sha256'] or run['source_sha256']!=saved['source_sha256']:
        raise ValueError('Archived contractor source changed')
    runtime=ROOT/'experiments/global_exclusion_continue_2026_11_01/runtime'
    if sha(runtime/'dependency_manifest.json')!=saved['dependency_manifest_sha256']:
        raise ValueError('Runtime manifest changed')
    if sha(runtime/'unpacked/opt/libibex/2.7.4/lib/libibex.so')!=saved['ibex_library_sha256']:
        raise ValueError('IBEX library changed')
    command=run['command']
    if run['status']=='completed':
        if run.get('returncode')!=0 or json.loads(run['stdout'])!=run['result']:
            raise ValueError('Completed execution disagrees with raw process output')
        if command[2]!=run['result']['mode']:raise ValueError('Executed mode differs from reported mode')
    if Path(command[0]).name!=run['binary_sha256']:raise ValueError('Execution binary changed')
    strategy=command[8] if len(command)>8 else 'hc4'
    if strategy not in ('hc4','3bcid_stateless','acid_stateless','firstpoint_then_hc4',
                        'zero_time','zero_time_beam','zero_time_then_hc4','zero_time_beam_then_hc4',
                        'dag_hc4'):
        raise ValueError('Only stateless, replayable contractors accepted')
    return strategy,command[9] if len(command)>9 else '10'

def replay_inputs(path):
    rows=Path(path).read_text().splitlines();header=rows[0].split()
    if header[0]!='RISLEY_IBEX_REPLAY_V1' or len(rows)!=int(header[1])+1:
        raise ValueError('Malformed replay input')
    parsed=[]
    for row in rows[1:]:
        fields=row.split()
        if len(fields)!=38:raise ValueError('Malformed replay row')
        identity,rounds=map(int,fields[:2])
        endpoints=list(map(float.fromhex,fields[2:]))
        parsed.append((identity,rounds,box([endpoints[j:j+2] for j in range(0,36,2)])))
    return parsed

def check_replay(events,replay,run,graph,strategy,slices,request_bytes):
    check_binary(replay)
    if replay['status']!='completed' or replay['result']['mode']!='replay':raise ValueError('Replay did not complete')
    if replay['binary_sha256']!=run['binary_sha256'] or replay['graph_sha256']!=sha(graph):
        raise ValueError('Replay contractor/graph mismatch')
    if replay['command'][2]!='replay':raise ValueError('Execution was not a replay')
    if sha(local(replay['command'][1]))!=sha(graph):raise ValueError('Executed replay graph changed')
    if local(replay['command'][7]).read_bytes()!=request_bytes:raise ValueError('Executed replay request changed')
    if replay['command'][8:10]!=[strategy,slices]:raise ValueError('Replay options changed')
    import hashlib
    if replay['resume_sha256']!=hashlib.sha256(request_bytes).hexdigest():raise ValueError('Replay input changed')
    outputs=replay['result']['events']
    if len(outputs)!=len(events):raise ValueError('Replay dropped an event')
    for event,out in zip(events,outputs):
        expected={k:event[k] for k in ('id','empty')}
        if not event['empty']:expected['contracted']=event['contracted']
        if out!=expected:raise ValueError('Contractor arithmetic did not reproduce logged contraction')

def verify(initial_path,graph,run_path,replay_path=None,request_path=None,ancestors=()):
    initial_path,graph,run_path=map(Path,(initial_path,graph,run_path))
    if initial_path.resolve() in ancestors:raise ValueError('Cyclic checkpoint provenance')
    initial_raw=json.loads(initial_path.read_text())
    if initial_raw['schema']=='risley.exact_fourier_seed.v1':initial=check_seed(initial_path)
    elif initial_raw['schema']=='risley.replayed_cover_chain.v1':
        source=initial_raw['inputs']
        initial=verify(local(source['initial']),local(source['graph']),local(source['run']),
                       local(source['replay']) if source['replay'] else None,
                       ancestors=(*ancestors,initial_path.resolve()))
        if not same_checkpoint(initial,initial_raw):raise ValueError('Checkpoint differs from replayed provenance')
        initial=initial_raw
    elif initial_raw['schema']=='risley.exact_native_cut_cover.v1':
        from native_cut_stage import verify as verify_native
        initial=verify_native(initial_path,ancestors)
        if not same_checkpoint(initial,initial_raw):raise ValueError('Native-cut checkpoint failed replay')
        initial=initial_raw
    elif initial_raw['schema']=='risley.exact_global_beam_cover.v1':
        from beam_lower_stage import verify as verify_beam
        initial=verify_beam(initial_path,ancestors)
        if not same_checkpoint(initial,initial_raw):raise ValueError('Global-beam checkpoint failed replay')
        initial=initial_raw
    elif initial_raw['schema']=='risley.exact_fourier_region_cover.v1':
        from fourier_region_stage import verify as verify_fourier
        initial=verify_fourier(initial_path,ancestors)
        if not same_checkpoint(initial,initial_raw):raise ValueError('Fourier-region checkpoint failed replay')
        initial=initial_raw
    else:raise ValueError('Unsupported initial certificate')
    prior,target,binding=graph_contract(graph,DISCOVERY/'record.json',DISCOVERY/'candidate.json')
    binding.update(canonical_graph_replay(graph))
    if initial['native_prior_hex']!=hexbox(prior) or initial['target_hex']!=hexbox(target):
        raise ValueError('Prior or accuracy target changed between stages')
    for key in ('record_sha256','candidate_sha256','model','clock','exact_native_tolerance'):
        if initial['binding'][key]!=binding[key]:raise ValueError('Record/model changed between stages')
    pending=decoded_frontier(initial);run=json.loads(run_path.read_text())
    strategy,slices=check_binary(run)
    if run['graph_sha256']!=sha(graph):raise ValueError('Run graph changed')
    if sha(local(run['command'][1]))!=sha(graph):raise ValueError('Executed graph differs from verified graph')
    final=run.get('result') if run.get('status')=='completed' else None
    log_path=run_path.with_suffix('.cover.jsonl')
    if final is not None and final['mode']=='replay':
        source=local(run['command'][7])
        if sha(source)!=run['resume_sha256']:raise ValueError('Original replay input changed')
        requested=replay_inputs(source);outputs=final['events']
        if len(requested)!=len(outputs):raise ValueError('Replay count mismatch')
        events=[]
        for (identity,rounds,original),out in zip(requested,outputs):
            if out['id']!=identity:raise ValueError('Replay node order changed')
            event=dict(out,input=[[float(a),float(b)] for a,b in original],rounds=rounds,
                       action='excluded' if out['empty'] else 'frontier')
            events.append(event)
        final=None;ignored=0;log_hash=None
    else:
        events,ignored=load_prefix(log_path);log_hash=sha(log_path)
        if final is not None and ignored:raise ValueError('Completed cover has truncated event')
    state=audit_events(prior,target,events,final,pending,initial['next_id'])
    request=['RISLEY_IBEX_REPLAY_V1 '+str(len(events))]
    for event in events:
        request.append(' '.join([str(event['id']),str(event['rounds']),
                       *[float(v).hex() for pair in event['input'] for v in pair]]))
    request_bytes=('\n'.join(request)+'\n').encode()
    if request_path is not None:
        request_path=Path(request_path)
        if request_path.exists() and request_path.read_bytes()!=request_bytes:raise FileExistsError(request_path)
        request_path.write_bytes(request_bytes)
    replayed=False
    if replay_path:
        check_replay(events,json.loads(Path(replay_path).read_text()),run,graph,strategy,slices,request_bytes)
        replayed=initial['contractor_arithmetic_replayed']
    fraction=F(0)
    for b in state['pending'].values():
        v=F(1)
        for (lo,hi),(a,c) in zip(b,prior):v*=(hi-lo)/(c-a)
        fraction+=v
    inputs=dict(initial=str(initial_path.resolve()),graph=str(graph.resolve()),
                run=str(run_path.resolve()),replay=str(Path(replay_path).resolve()) if replay_path else None)
    return dict(schema='risley.replayed_cover_chain.v1',status='TRUSTED_PARTIAL_COVER' if replayed else 'STRUCTURAL_PARTIAL_COVER',
        inputs=inputs,initial_sha256=sha(initial_path),run_sha256=sha(run_path),event_log_sha256=log_hash,
        replay_sha256=sha(replay_path) if replay_path else None,binding=binding,
        contractor_arithmetic_replayed=replayed,global_recovery_proved=False,
        trust_scope='Exact rational coverage/Fourier replay; trusted pinned IBEX directed interval arithmetic and compiler',
        processed_events=len(events),excluded_leaves=len(state['excluded']),
        accuracy_covered_leaves=len(state['covered']),split_count=state['splits'],
        frontier_count=len(state['pending']),frontier_empty=not state['pending'],
        ignored_partial_event_bytes=ignored,next_id=state['next_id'],
        remaining_prior_volume_fraction=str(fraction),remaining_prior_volume_float=float(fraction),
        volume_interpretation='Geometric coverage diagnostic, not probability or recovery confidence',
        native_prior_hex=hexbox(prior),target_hex=hexbox(target),
        frontier=[dict(id=i,box_hex=hexbox(b)) for i,b in sorted(state['pending'].items())])

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for name in ('initial','graph','run','output'):ap.add_argument('--'+name,type=Path,required=True)
    ap.add_argument('--replay',type=Path);ap.add_argument('--request',type=Path)
    a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    result=verify(a.initial,a.graph,a.run,a.replay,a.request)
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('frontier','native_prior_hex','target_hex','binding')},indent=2))
