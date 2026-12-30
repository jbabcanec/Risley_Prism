"""Turn eight exact Fourier exclusions into a complete full-prior frontier.

All complements are retained. This replaces zero cells by sampled points
nowhere: the native box is split by closed intervals and each removed box
has an independently replayed observation-bound Fourier contradiction.
"""
from fractions import Fraction as F
from pathlib import Path
import hashlib,json,sys
from verify_cover import audit_events,graph_contract,hexbox,sha

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE.parent/'spectral'))
from fourier_cell import verify as verify_fourier
from risley_lattice.validated_arithmetic import DyadicContext

def decode(value):
    if isinstance(value,dict):
        if set(value)=={'numerator','denominator'}:return F(value['numerator'],value['denominator'])
        return {k:decode(v) for k,v in value.items()}
    if isinstance(value,list):return [decode(v) for v in value]
    return value
def raw(b):return [[float(a),float(c)] for a,c in b]

def build():
    discovery=ROOT/'experiments/global_recovery_2026_11_01/discovery'
    graph=HERE.parent/'ibex/graph_12.tsv';record_path=discovery/'record.json'
    prior,target,binding=graph_contract(graph,record_path,discovery/'candidate.json')
    record=json.loads(record_path.read_text());proof_path=HERE.parent/'spectral/checks.json'
    proofs=decode(json.loads(proof_path.read_text()))['exclusions']
    assert len(proofs)==8
    sine25=DyadicContext(96).sincos_turns(F(25,360))[0]
    table={}
    for certificate in proofs:
        assert verify_fourier(record,certificate) and certificate['status']=='excluded'
        assert certificate['optical_envelope']['wedge_sine_cap']==F(1,20)
        lo,hi=certificate['initial_beam_sine_interval']
        assert lo<=-sine25.upper and hi>=sine25.upper
        key=tuple(tuple(pair) for pair in certificate['speed_cell'])
        assert key not in table;table[key]=certificate
    # Inner binary64 endpoint is strictly inside native exact14/5 degrees.
    wedge=F(float(2.8));assert wedge<=F(14,5)
    assert wedge*F(22,7)/180<=F(1,20)
    events=[];frontier=[];removed=[];next_id=2
    def split(identity,b,dimension,mid):
        nonlocal next_id
        left_id,right_id=next_id,next_id+1;next_id+=2
        left,right=list(b),list(b);lo,hi=b[dimension]
        assert lo<mid<hi
        left[dimension]=(lo,mid);right[dimension]=(mid,hi)
        events.append(dict(id=identity,input=raw(b),rounds=0,empty=False,contracted=raw(b),
            action='split',dimension=dimension,midpoint=float(mid),children=[left_id,right_id]))
        return (left_id,tuple(left)),(right_id,tuple(right))
    def keep(identity,b):
        events.append(dict(id=identity,input=raw(b),rounds=0,empty=False,contracted=raw(b),action='frontier'))
        frontier.append((identity,b))
    def visit(identity,b,stage):
        if stage==6:
            key=tuple(b[j] for j in range(3));assert key in table
            assert all(-wedge<=lo<=hi<=wedge for lo,hi in b[3:6])
            events.append(dict(id=identity,input=raw(b),rounds=0,empty=True,action='excluded',
                proof_kind='exact_record_fourier',proof_index=list(table).index(key)))
            removed.append(b);return
        dim=stage;cut=F(1,2) if stage<3 else wedge
        left,remainder=split(identity,b,dim,-cut)
        middle,right=split(*remainder,dim,cut)
        if stage<3:
            visit(*left,stage+1);keep(*middle);visit(*right,stage+1)
        else:
            keep(*left);visit(*middle,stage+1);keep(*right)
    visit(1,prior,0)
    final=dict(mode='cover',frontier=[dict(id=i,box=raw(b)) for i,b in frontier],
        visited=len(events),excluded=len(removed),accuracy_covered=0,
        splits=sum(e['action']=='split' for e in events),frontier_count=len(frontier),complete_cover=False)
    state=audit_events(prior,target,events,final)
    volume=F(0)
    for b in removed:
        v=F(1)
        for (lo,hi),(a,c) in zip(b,prior):v*=(hi-lo)/(c-a)
        volume+=v
    certificate=dict(schema='risley.exact_fourier_seed.v1',status='EXACT_PARTIAL_COVER',
        binding=binding,proof_file_sha256=sha(proof_path),source_sha256=sha(Path(__file__)),
        optical_exclusions_replayed=True,contractor_arithmetic_replayed=True,
        all_18_original_priors_preserved=True,global_recovery_proved=False,
        exact_native_wedge_cut=str(wedge),native_sine_conversion='sin(x)<=x; pi<22/7',
        excluded_cells=len(removed),frontier_count=len(frontier),next_id=state['next_id'],
        excluded_native_volume_fraction=dict(numerator=volume.numerator,denominator=volume.denominator),
        excluded_volume_fraction_float=float(volume),
        volume_interpretation='Geometric volume only; every complementary cell is retained, no probability or recovery claim',
        native_prior_hex=hexbox(prior),target_hex=hexbox(target),
        frontier=[dict(id=i,box_hex=hexbox(b)) for i,b in frontier],
        proof_record='spectral/checks.json',result=final)
    return certificate,events

if __name__=='__main__':
    output=HERE/'spectral_seed.json';log=HERE/'spectral_seed.cover.jsonl';resume=HERE/'spectral_seed.frontier.tsv'
    if any(p.exists() for p in (output,log,resume)):raise FileExistsError('Preserve existing seed')
    certificate,events=build()
    output.write_text(json.dumps(certificate,indent=2)+'\n')
    log.write_text(''.join(json.dumps(e,separators=(',',':'))+'\n' for e in events))
    lines=[f"RISLEY_IBEX_FRONTIER_V1 {certificate['next_id']} {certificate['frontier_count']}"]
    for cell in certificate['frontier']:
        lines.append(' '.join([str(cell['id']),*[v for pair in cell['box_hex'] for v in pair]]))
    resume.write_text('\n'.join(lines)+'\n',newline='\n')
    print(json.dumps({k:v for k,v in certificate.items() if k not in ('frontier','native_prior_hex','target_hex','result')},indent=2))
