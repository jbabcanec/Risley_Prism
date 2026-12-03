"""Data-free exact controls for the global native gain certificate."""
from copy import deepcopy
from fractions import Fraction as F
from pathlib import Path
import hashlib,json,time
import native_gain_cap as m


def main():
    started=time.perf_counter();proof=m.derive();assert m.verify(proof)
    fine=m.derive(bits=192);assert fine['gain_closed_upper']==F(6,5)
    identities=0
    for B in (F(83,100),F(1),F(6,5),F(3,2)):
        for slope in (F(0),F(1,1000),F(1,10),F(1,5),F(13,40)):
            h=2*B+slope*(1-B*B)
            assert h-slope*(1-slope*B)**2==B*(1+slope*slope)*(2-slope*B)>0
            R=F(6,5)*(B+slope)*(2-slope*B)-h
            assert R>0 and R*R-slope*h*(1-slope*B)**2>0
            I=m.DyadicContext(128).interval
            rational=(I(h)+(I(slope*h)).sqrt()*(1-slope*B))/I((B+slope)*(2-slope*B))
            if slope:
                original=(I(B*(1+slope*slope))*I(h).sqrt())/(I(B+slope)*(I(h).sqrt()-I(slope).sqrt()*(1-slope*B)))
                assert max(original.lower,rational.lower)<=min(original.upper,rational.upper)
            else:assert rational.lower<=1<=rational.upper
            identities+=1
    rejected=[]
    for name in ('dropped_leaf','changed_parent','changed_polynomial_bound','wrong_gain','wrong_domain','wrong_prior','wrong_source'):
        bad=deepcopy(proof)
        if name=='dropped_leaf':bad['cover_rows']=bad['cover_rows'][:-1]
        elif name=='changed_parent':bad['cover_rows'][1]['cell']=bad['cover_rows'][0]['cell']
        elif name=='changed_polynomial_bound':bad['cover_rows'][-1]['P_lower']+=1
        elif name=='wrong_gain':bad['gain_closed_upper']=F(11,10)
        elif name=='wrong_domain':bad['outer_contrast_and_face_slope_domain']=((F(1),F(3,2)),(F(0),F(13,40)))
        elif name=='wrong_prior':bad['original_prior']=bad['original_prior'][:-1]
        else:bad['source_hashes']['invented']='0'*64
        assert not m.verify(bad);rejected.append(name)
    assert m.gain_cap(proof)==F(6,5)
    out=m.HERE/'native_gain_certificate.json'
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(m.plain(proof),indent=2)+'\n',encoding='utf-8')
    assert m.verify(json.loads(out.read_text()))
    report=dict(status='pass',source_hashes=proof['source_hashes'],
        certificate_sha256=hashlib.sha256(out.read_bytes()).hexdigest(),
        check_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        exact_and_serialized_replays=True,finer192_bit_replay=True,
        polynomial_and_rationalization_controls=identities,tampering_rejected=rejected,
        global_gain_upper='6/5',proved_rectangles=proof['proved_leaves'],visited_nodes=proof['visited_nodes'],
        complete_outer_rectangle_partition=True,smallest_R_lower=float(proof['smallest_leaf_R_lower']),
        smallest_P_lower=float(proof['smallest_leaf_P_lower']),
        optical_records_read=0,candidate_read=False,truth_read=False,
        global_recovery_proved=False,seconds=time.perf_counter()-started)
    target=m.HERE/'native_gain_controls.json'
    if target.exists():raise FileExistsError(target)
    target.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
