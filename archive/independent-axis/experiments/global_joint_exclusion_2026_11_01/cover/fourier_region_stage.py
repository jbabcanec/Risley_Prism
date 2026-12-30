"""Carve a proved Fourier region from a complete retained native cover.

The proposed subbox is only a search hint. Replay proves its containment in
the inherited cell and in the exact, observation-bound Fourier exclusion.
Closed binary64 splits keep every complementary point in the frontier.
"""
from pathlib import Path
from fractions import Fraction as F
import argparse,json,math,sys
from verify_cover import HERE,ROOT,audit_events,box,hexbox,load_prefix,sha
from verify_chain import decoded_frontier,local,same_checkpoint
from native_cut_stage import verified_initial,raw,write_frontier
sys.path.insert(0,str(HERE.parent/'spectral'))
from check_sampled_sign_cones import decode
import weighted_fourier_collision as wc
from risley_lattice.validated_arithmetic import DyadicContext


def proof_region(record,proof,cell):
    if proof.get('status')!='excluded' or not wc.verify(record,proof):
        raise ValueError('Fourier exclusion did not replay')
    return contained(proof,cell)


def contained(proof,cell):
    """Sufficient exact containment in the union of all eight sign regions."""
    caps=tuple(map(F,proof['native_wedge_caps']))
    if any(max(abs(a),abs(b))>cap for (a,b),cap in zip(cell[3:6],caps)):return False
    beam=tuple(map(F,proof['beam_sine_interval']));j=proof['native_beam_index']
    ctx=DyadicContext(proof['bits'])
    # Native beam degrees stay in[-25,25], where sine is increasing.
    if ctx.sincos_turns(cell[j][0]/360)[0].lower<beam[0]:return False
    if ctx.sincos_turns(cell[j][1]/360)[0].upper>beam[1]:return False
    common=tuple(map(F,proof['common_interval']));delta=F(proof['signed_speed_deviation'])
    for row in proof['sign_patterns']:
        oriented=[(a,b) if sign==1 else (-b,-a) for (a,b),sign in zip(cell[:3],row['signs'])]
        lo,hi=oriented[0]
        if not common[0]<=lo<=hi<=common[1]:continue
        if all(max(abs(a-hi),abs(b-lo))<=delta for a,b in oriented[1:]):return True
    return False


def inward(cell):
    result=[]
    for a,b in cell:
        lo,hi=float(a),float(b)
        if F(lo)<a:lo=math.nextafter(lo,math.inf)
        if F(hi)>b:hi=math.nextafter(hi,-math.inf)
        if not a<=F(lo)<F(hi)<=b:raise ValueError('No positive-width binary64 subinterval')
        result.append((F(lo),F(hi)))
    return tuple(result)


def carve(identity,parent,cut,next_id):
    if not all(a<=lo<hi<=b for (lo,hi),(a,b) in zip(cut,parent)):
        raise ValueError('Cut leaves parent or has zero width')
    events=[];current=parent
    for j,(lo,hi) in enumerate(cut):
        for midpoint,keep_right in ((lo,True),(hi,False)):
            if midpoint in current[j]:continue
            a,b=current[j]
            if not a<midpoint<b:raise ValueError('Invalid carving split')
            children=[next_id,next_id+1];next_id+=2
            events.append(dict(id=identity,input=raw(current),contracted=raw(current),rounds=0,
                empty=False,action='split',dimension=j,midpoint=float(midpoint),children=children))
            successor=list(current)
            successor[j]=(midpoint,b) if keep_right else (a,midpoint)
            identity=children[1 if keep_right else 0];current=tuple(successor)
    if current!=cut:raise ArithmeticError('Carving did not reach exact proposed subbox')
    events.append(dict(id=identity,input=raw(current),rounds=0,empty=True,action='excluded',
        proof_kind='weighted_fourier_signed_collision_region'))
    return events,next_id


def assemble(initial_path,initial,proof_path,proof,events):
    prior=box([[float.fromhex(a),float.fromhex(b)] for a,b in initial['native_prior_hex']])
    target=box([[float.fromhex(a),float.fromhex(b)] for a,b in initial['target_hex']])
    state=audit_events(prior,target,events,initial_pending=decoded_frontier(initial),initial_next_id=initial['next_id'])
    fraction=F(0)
    for cell in state['pending'].values():
        volume=F(1)
        for (lo,hi),(a,b) in zip(cell,prior):volume*=(hi-lo)/(b-a)
        fraction+=volume
    return dict(schema='risley.exact_fourier_region_cover.v1',status='TRUSTED_PARTIAL_COVER',
        inputs=dict(initial=str(Path(initial_path).resolve()),proof=str(Path(proof_path).resolve())),
        initial_sha256=sha(initial_path),fourier_proof_sha256=sha(proof_path),
        fourier_source_hashes=proof['source_hashes'],binding=initial['binding'],
        contractor_arithmetic_replayed=True,global_recovery_proved=False,
        trust_scope='Exact rational Fourier/coverage replay; inherited predecessor arithmetic trust',
        processed_events=len(events),excluded_leaves=len(state['excluded']),accuracy_covered_leaves=0,
        split_count=state['splits'],frontier_count=len(state['pending']),frontier_empty=not state['pending'],
        next_id=state['next_id'],remaining_prior_volume_fraction=str(fraction),remaining_prior_volume_float=float(fraction),
        volume_interpretation='Geometric coverage diagnostic, not probability or recovery confidence',
        native_prior_hex=hexbox(prior),target_hex=hexbox(target),
        frontier=[dict(id=i,box_hex=hexbox(b)) for i,b in sorted(state['pending'].items())])


def verify(path,ancestors=()):
    path=Path(path);saved=json.loads(path.read_text())
    if saved['schema']!='risley.exact_fourier_region_cover.v1':raise ValueError('Wrong Fourier-region schema')
    initial_path=local(saved['inputs']['initial']);proof_path=local(saved['inputs']['proof'])
    initial=verified_initial(initial_path,(*ancestors,path.resolve()))
    proof=decode(json.loads(proof_path.read_text()))
    record=json.loads((ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json').read_text())
    if proof.get('status')!='excluded' or not wc.verify(record,proof):raise ValueError('Fourier proof failed exact replay')
    events,ignored=load_prefix(path.with_suffix('.cover.jsonl'))
    if ignored:raise ValueError('Incomplete exact carving log')
    for event in events:
        if event['rounds']!=0:raise ValueError('Unexpected numerical contractor')
        if event['empty']:
            if event.get('proof_kind')!='weighted_fourier_signed_collision_region' or not contained(proof,box(event['input'])):
                raise ValueError('Excluded cell not contained in the proved Fourier region')
        elif event.get('contracted')!=event['input']:raise ValueError('Unproved contraction')
    return assemble(initial_path,initial,proof_path,proof,events)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    initial_path=HERE.parent/'ibex/t0beam_sweep_verified.json'
    proof_path=HERE.parent/'spectral/weighted_fourier_moderate6.json'
    initial=verified_initial(initial_path)
    witness=decode(json.loads((HERE.parent/'spectral/weighted_fourier_controls.json').read_text()))['actual_frontier_exclusion_witness']
    parent=decoded_frontier(initial)[witness['frontier_id']]
    if tuple(tuple(map(F,p)) for p in witness['parent_cell'])!=parent:raise ValueError('Search hint parent changed')
    cut=inward(tuple(tuple(map(F,p)) for p in witness['excluded_subbox']))
    proof=decode(json.loads(proof_path.read_text()))
    record=json.loads((ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json').read_text())
    if not proof_region(record,proof,cut):raise ValueError('Search hint failed Fourier containment')
    events,_=carve(witness['frontier_id'],parent,cut,initial['next_id'])
    certificate=assemble(initial_path,initial,proof_path,proof,events)
    args.output.write_text(json.dumps(certificate,indent=2)+'\n')
    args.output.with_suffix('.cover.jsonl').write_text(''.join(json.dumps(e,separators=(',',':'))+'\n' for e in events))
    fresh=verify(args.output)
    if not same_checkpoint(fresh,certificate):raise ValueError('Full chained replay changed result')
    write_frontier(args.output.with_suffix('.frontier.tsv'),certificate)
    print(json.dumps(dict(status='pass',output=str(args.output),frontier_count=certificate['frontier_count'],
        new_excluded_subboxes=certificate['excluded_leaves'],remaining_prior_volume_float=certificate['remaining_prior_volume_float'],
        newly_excluded_prior_volume=float(F(initial['remaining_prior_volume_fraction'])-F(certificate['remaining_prior_volume_fraction'])),
        global_recovery_proved=False)))


if __name__=='__main__':main()
