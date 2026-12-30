"""Independent exact identities, sign controls and complete zero-face replay."""
from pathlib import Path
from fractions import Fraction as F
from copy import deepcopy
import hashlib,json,time,sys
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import zero_face_order_bounds as z
import numpy as np
import sympy as sp
from risley_lattice.validated_arithmetic import DyadicContext

def rejected(call):
    try:call()
    except (ValueError,TypeError,KeyError,ArithmeticError,OSError,IndexError):return True
    return False

def main():
    started=time.perf_counter();target=HERE/'zero_face_order_bounds_verified';record=json.loads(z.RECORD.read_text())
    proof=json.loads((target/'certificate.json').read_text())
    with np.load(target/'bounds.npz',allow_pickle=False) as data:output={k:data[k].copy() for k in data.files}
    assert z.verify(record,proof,output)
    bridge,labels,table=z.foundations(record)
    with np.load(z.WITNESSES,allow_pickle=False) as data:witness={k:data[k].copy() for k in data.files}
    # Independent affine recurrence and glass/air slope comparison identity.
    p,gap,d,t,g1,g2,g3=sp.symbols('p gap d t g1 g2 g3',real=True)
    position=p+6*t
    for glass,distance in ((g1,gap),(g2,gap),(g3,d)):position=position+3*glass+distance*t
    assert sp.expand(position-(p+(6+2*gap+d)*t+3*(g1+g2+g3)))==0
    x,n=sp.symbols('x n',real=True)
    assert sp.expand((n*n-x*x)-n*n*(1-x*x)-(n*n-1)*x*x)==0
    # Fresh 192-bit proof of every one of the 201 tangent thresholds.
    ctx=DyadicContext(192);old=tuple(map(F,proof['report']['eighth_degree_threshold_upper_values']))
    for j,bound in enumerate(old):
        s,c=ctx.sincos_turns(F(j,8*360));actual=5+z.COEFFICIENT*(s/c)
        assert actual.upper<=bound
    # Every stored positive beam bound has a strict exact outward separation.
    eta=F(record['eta']);minimum=None;tested=0
    for axis in (0,1):
        for k,eighth in np.unique(np.stack((output['lower_sample'][:,axis],output['beam_lower_eighth_degrees'][:,axis]),axis=1),axis=0):
            if eighth<0:continue
            assert k>=0
            gap_exact=F(record['positions'][int(k)][axis])-eta-old[int(eighth)]
            assert gap_exact>0;minimum=gap_exact if minimum is None else min(minimum,gap_exact);tested+=1
    # Independently recompute selected rotor endpoint/quarter extrema at192 bits.
    coordinates=z.phase.prior.coordinates(labels['key']);count=0
    chosen=np.linspace(0,len(labels)-1,120,dtype=int)
    for idx in chosen:
        for axis in (0,1):
            for direction in ('lower','upper'):
                k=int(witness[direction+'_sample'][idx,axis])
                if k<0:continue
                for prism in range(3):
                    index=int(coordinates[prism][idx]);speed=index%2800-1400;phase=(int(labels['phase'][idx])>>(3*prism))&7
                    lo=F(2*k*speed-800+200*phase+(4000 if axis==0 else 0),16000)
                    hi=F(2*k*(speed+1)-600+200*phase+(4000 if axis==0 else 0),16000)
                    special={F(0):F(0),F(1,4):F(1),F(1,2):F(0),F(3,4):F(-1)}
                    a=ctx.interval(special[lo%1]) if lo%1 in special else ctx.sincos_turns(lo)[0]
                    b=ctx.interval(special[hi%1]) if hi%1 in special else ctx.sincos_turns(hi)[0]
                    lower=min(a.lower,b.lower);upper=max(a.upper,b.upper)
                    if (lo-F(1,4)).__ceil__()<=(hi-F(1,4)).__floor__():upper=F(1)
                    if (lo-F(3,4)).__ceil__()<=(hi-F(3,4)).__floor__():lower=F(-1)
                    if index<2800:lower,upper=-upper,-lower
                    assert upper<=0 if direction=='lower' else lower>=0
                    count+=1
    bad=[]
    def test(name,change):
        w={k:v.copy() for k,v in witness.items()};change(w)
        assert rejected(lambda:z.replay_witnesses(record,bridge,labels,table,w));bad.append(name)
    test('missing_label',lambda w:[w.__setitem__(k,v[:-1]) for k,v in list(w.items())])
    test('changed_key',lambda w:w['key'].__setitem__(0,int(w['key'][0])+1))
    test('changed_phase',lambda w:w['phase'].__setitem__(0,512))
    test('unqualified_Y_sample',lambda w:w['lower_sample'].__setitem__((0,1),0))
    test('out_of_range_sample',lambda w:w['lower_sample'].__setitem__((0,0),200))
    test('noninteger_samples',lambda w:w.__setitem__('lower_sample',w['lower_sample'].astype(float)))
    # Find a selected physical-sign counterexample to ensure claimed direction is checked.
    w={k:v.copy() for k,v in witness.items()};located=False
    for k in bridge['qualified_samples_by_axis'][1]['qualified_samples']:
        w['upper_sample'][0,1]=k
        if rejected(lambda:z.replay_witnesses(record,bridge,labels,table,w)):located=True;break
    assert located;bad.append('wrong_whole_cell_face_sign')
    changed=deepcopy(proof);changed['bridge']['no_zero_output_strip_assumption']=False
    assert not z.verify(record,changed,output);bad.append('changed_scope')
    changed=deepcopy(record);changed['eta']*=2
    assert not z.verify(changed,proof,output);bad.append('changed_record_eta')
    altered={k:v.copy() for k,v in output.items()};altered['beam_lower_eighth_degrees'][0,1]+=1
    assert not z.verify(record,proof,altered);bad.append('tightened_beam_without_proof')
    assert len(output['key'])==79734 and int(np.sum(output['beam_lower_eighth_degrees'][:,1]>=54))==78474
    report=dict(status='PASS',certificate_sha256=z.sha(target/'certificate.json'),source_sha256=z.sha(z.__file__),
        controls_source_sha256=z.sha(__file__),full_serialized_replay=True,retained_labels=len(labels),
        qualified_Y_beam_at_least_27_over_4=78474,unconstrained_Y_labels=1260,exact_symbolic_identities=2,
        fresh_192bit_tangent_thresholds=201,fresh_192bit_rotor_sign_checks=count,
        distinct_exact_beam_witness_threshold_checks=tested,minimum_exact_threshold_gap=str(minimum),
        tampering_rejected=bad,candidate_read=False,truth_read=False,global_recovery_proved=False,seconds=time.perf_counter()-started)
    out=target/'controls.json'
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)

if __name__=='__main__':main()
