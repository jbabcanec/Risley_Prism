"""Data-free stage-gain replay and negative controls."""
from copy import deepcopy
from fractions import Fraction as F
from pathlib import Path
import hashlib,json,time
import native_stage_gain_caps as m


def main():
    started=time.perf_counter();proof=m.derive();assert m.verify(proof)
    fine=m.derive(bits=192);assert fine['gain_closed_uppers']==proof['gain_closed_uppers']
    identities=0
    for X,domain,G in m.SPECS:
        for B in (domain[0][0],sum(domain[0])/2,domain[0][1]):
            for slope in (F(0),F(1,10),F(1,5),F(13,40)):
                Q=X-slope*B;H=1+slope*slope-Q*Q
                assert H-slope*slope*Q*Q==(1+slope*slope)*(1-Q*Q)>0
                R=(G-1)*B+slope*(G*X-slope*B)
                assert R==G*(B+slope*X)-B*(1+slope*slope)
                if Q>0:assert R>0 and R*R*H-G*G*(B+slope*X)**2*slope*slope*Q*Q>0
                identities+=1
    rejected=[]
    for name in ('dropped_leaf','changed_parent','changed_polynomial','wrong_gain','wrong_incoming','wrong_prior','wrong_source'):
        bad=deepcopy(proof)
        if name=='dropped_leaf':bad['stages'][0]['cover_rows']=bad['stages'][0]['cover_rows'][:-1]
        elif name=='changed_parent':bad['stages'][0]['cover_rows'][1]['cell']=bad['stages'][0]['cover_rows'][0]['cell']
        elif name=='changed_polynomial':bad['stages'][1]['cover_rows'][-1]['P_lower']+=1
        elif name=='wrong_gain':bad['gain_closed_uppers']=(F(1),F(1),F(1))
        elif name=='wrong_incoming':bad['stages'][0]['incoming_horizontal_abs_comparison']=F(1,5)
        elif name=='wrong_prior':bad['original_prior']=bad['original_prior'][:-1]
        else:bad['source_hashes']['invented']='0'*64
        assert not m.verify(bad);rejected.append(name)
    caps=m.gain_caps(proof);assert caps[0]*caps[1]*caps[2]==proof['three_gain_product']
    out=m.HERE/'native_stage_gain_certificate.json'
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(m.plain(proof),indent=2)+'\n',encoding='utf-8')
    assert m.verify(json.loads(out.read_text()))
    report=dict(status='pass',source_hashes=proof['source_hashes'],
        certificate_sha256=hashlib.sha256(out.read_bytes()).hexdigest(),
        check_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        exact_and_serialized_replays=True,finer192_bit_replay=True,
        polynomial_identity_controls=identities,tampering_rejected=rejected,
        global_stage_gain_uppers=list(map(str,caps)),three_gain_product=str(proof['three_gain_product']),
        stage_partition_counts=[r['partition'] for r in proof['stages']],
        optical_records_read=0,candidate_read=False,truth_read=False,
        global_recovery_proved=False,seconds=time.perf_counter()-started)
    target=m.HERE/'native_stage_gain_controls.json'
    if target.exists():raise FileExistsError(target)
    target.write_text(json.dumps(m.plain(report),indent=2)+'\n',encoding='utf-8')
    print(json.dumps(m.plain(report),indent=2),flush=True)


if __name__=='__main__':main()
