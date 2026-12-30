"""Apply exact signed-cone cuts to a verified full-prior checkpoint.

Closed zero splits settle sign conditions. Exact rational contractions are
rounded outward for the native binary64 continuation engine. All other cells
remain in the frontier; overlapping exclusion volumes are never added.
"""
from pathlib import Path
from fractions import Fraction as F
import argparse,hashlib,json,math,sys
from verify_cover import HERE,ROOT,audit_events,box,hexbox,load_prefix,sha
from verify_chain import (check_seed,decoded_frontier,local,same_checkpoint,
                          verify as verify_ibex)
sys.path.insert(0,str(HERE.parent/'algebra'))
from native_signed_cone import SignedConeContractor,digest

def verified_initial(path,ancestors=()):
    path=Path(path)
    if path.resolve() in ancestors:raise ValueError('Cyclic native-cut provenance')
    saved=json.loads(path.read_text())
    if saved['schema']=='risley.exact_fourier_seed.v1':return check_seed(path)
    if saved['schema']=='risley.replayed_cover_chain.v1':
        inputs=saved['inputs']
        fresh=verify_ibex(local(inputs['initial']),local(inputs['graph']),local(inputs['run']),
                         local(inputs['replay']) if inputs['replay'] else None,
                         ancestors=(*ancestors,path.resolve()))
    elif saved['schema']=='risley.exact_native_cut_cover.v1':
        fresh=verify(path,ancestors)
    elif saved['schema']=='risley.exact_global_beam_cover.v1':
        from beam_lower_stage import verify as verify_beam
        fresh=verify_beam(path,ancestors)
    elif saved['schema']=='risley.exact_fourier_region_cover.v1':
        from fourier_region_stage import verify as verify_fourier
        fresh=verify_fourier(path,ancestors)
    else:raise ValueError('Unsupported predecessor')
    if not same_checkpoint(fresh,saved):raise ValueError('Predecessor failed proof replay')
    if not saved['contractor_arithmetic_replayed']:raise ValueError('Predecessor arithmetic not replayed')
    return saved

def outward(exact,original):
    result=[]
    for (lo,hi),(a,c) in zip(exact,original):
        l,u=float(lo),float(hi)
        if F(l)>lo:l=math.nextafter(l,-math.inf)
        if F(u)<hi:u=math.nextafter(u,math.inf)
        result.append((max(F(l),a),min(F(u),c)))
    return tuple(result)

def raw(b):return [[float(a),float(c)] for a,c in b]

def build(initial_path):
    initial=verified_initial(initial_path)
    record=json.loads((ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json').read_text())
    engine=SignedConeContractor(record)
    pending=decoded_frontier(initial);next_id=initial['next_id'];events=[]
    queue=list(reversed(list(pending.items())))
    while queue:
        identity,original=queue.pop();proof=engine.contract(original)
        event=dict(id=identity,input=raw(original),rounds=0,empty=proof['after'] is None,
                   proof_kind='exact_native_signed_cone',proof_digest=digest(proof))
        if proof['after'] is None:event['action']='excluded'
        else:
            b=outward(proof['after'],original);event['contracted']=raw(b)
            dim=engine.split_coordinate(b)
            if dim is None:event['action']='frontier'
            else:
                left,right=list(b),list(b);left[dim]=(b[dim][0],F(0));right[dim]=(F(0),b[dim][1])
                children=[next_id,next_id+1];next_id+=2
                event.update(action='split',dimension=dim,midpoint=0.,children=children)
                queue.extend([(children[1],tuple(right)),(children[0],tuple(left))])
        events.append(event)
    return assemble(initial_path,initial,engine,events),events

def assemble(initial_path,initial,engine,events):
    prior=box([[float.fromhex(a),float.fromhex(c)] for a,c in initial['native_prior_hex']])
    target=box([[float.fromhex(a),float.fromhex(c)] for a,c in initial['target_hex']])
    state=audit_events(prior,target,events,initial_pending=decoded_frontier(initial),initial_next_id=initial['next_id'])
    fraction=F(0)
    for b in state['pending'].values():
        v=F(1)
        for (lo,hi),(a,c) in zip(b,prior):v*=(hi-lo)/(c-a)
        fraction+=v
    return dict(schema='risley.exact_native_cut_cover.v1',status='TRUSTED_PARTIAL_COVER',
        inputs=dict(initial=str(Path(initial_path).resolve())),initial_sha256=sha(initial_path),
        native_cut_certificate_digest=engine.binding,native_cut_source_hashes=engine.certificate['source_hashes'],
        binding=initial['binding'],contractor_arithmetic_replayed=True,global_recovery_proved=False,
        trust_scope='Exact rational signed-cone and coverage replay; inherited predecessor arithmetic trust',
        processed_events=len(events),excluded_leaves=len(state['excluded']),
        accuracy_covered_leaves=len(state['covered']),split_count=state['splits'],
        frontier_count=len(state['pending']),frontier_empty=not state['pending'],next_id=state['next_id'],
        remaining_prior_volume_fraction=str(fraction),remaining_prior_volume_float=float(fraction),
        volume_interpretation='Geometric coverage diagnostic, not probability or recovery confidence',
        native_prior_hex=hexbox(prior),target_hex=hexbox(target),
        frontier=[dict(id=i,box_hex=hexbox(b)) for i,b in sorted(state['pending'].items())])

def verify(path,ancestors=()):
    path=Path(path);saved=json.loads(path.read_text())
    if saved['schema']!='risley.exact_native_cut_cover.v1':raise ValueError('Wrong native-cut schema')
    initial_path=local(saved['inputs']['initial'])
    initial=verified_initial(initial_path,(*ancestors,path.resolve()))
    record=json.loads((ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json').read_text())
    engine=SignedConeContractor(record)
    events,ignored=load_prefix(path.with_suffix('.cover.jsonl'))
    if ignored:raise ValueError('Exact native-cut stage has an incomplete event')
    for event in events:
        if event['rounds']!=0 or event['proof_kind']!='exact_native_signed_cone':
            raise ValueError('Wrong exact native-cut operation')
        # An unchanged cell makes no optical exclusion claim. Its split or
        # retention is still checked against the inherited complete partition
        # by audit_events below. Recomputing an unused optical proof here
        # would dominate large checkpoint replays without proving more.
        if event['empty'] is False and event.get('contracted')==event['input']:
            continue
        before=box(event['input']);proof=engine.contract(before)
        if event['proof_digest']!=digest(proof):
            raise ValueError('Exact native contraction proof changed')
        if event['empty']!=(proof['after'] is None):raise ValueError('Changed native-cut emptiness')
        if proof['after'] is not None and box(event['contracted'])!=outward(proof['after'],before):
            raise ValueError('Changed native contraction endpoint')
    return assemble(initial_path,initial,engine,events)

def write_frontier(path,certificate):
    rows=[f"RISLEY_IBEX_FRONTIER_V1 {certificate['next_id']} {certificate['frontier_count']}"]
    for cell in certificate['frontier']:
        rows.append(' '.join([str(cell['id']),*[v for pair in cell['box_hex'] for v in pair]]))
    Path(path).write_text('\n'.join(rows)+'\n',newline='\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--initial',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    certificate,events=build(a.initial)
    a.output.write_text(json.dumps(certificate,indent=2)+'\n')
    a.output.with_suffix('.cover.jsonl').write_text(''.join(json.dumps(e,separators=(',',':'))+'\n' for e in events))
    assert same_checkpoint(verify(a.output),certificate)
    write_frontier(a.output.with_suffix('.frontier.tsv'),certificate)
    print(json.dumps({k:v for k,v in certificate.items() if k not in ('frontier','binding','native_prior_hex','target_hex','native_cut_source_hashes')},indent=2))
