"""Independent generic polynomial/noise checks; no optical imports or values."""
from copy import deepcopy
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from risley_lattice import reference_face_terminal_v17_2026_09_27 as module


def main():
    checks=[]
    def check(name,value):assert bool(value),name;checks.append(name)
    def model(terms=(),error=(0,0)):
        return {'polynomial':tuple(terms),'remainder':tuple(map(F,error))}
    def constant(v):return model((((),F(v)),))
    def row(index,axis,sign,delta,offset=F(0)):
        return dict(axis=axis,sample=index,value=F(0),
            reference=(model((((0,0),F(1)),((1,1),F(1)),((0,),offset))),
                       model((((1,),F(1,10)),)),model((((0,),F(1)),)),constant(1),constant(-1)),
            delta=constant(delta),sign=sign,band=('constant',F(1)),
            declarations={name:True for name in module.REQUIRED})
    rows=(row(0,'x',1,F(1,4),F(1,5)),row(1,'y',-1,-F(1,2)),row(2,'x',1,F(1,8),-F(1,5)))
    qbox=((-F(1,3),F(1,3)),(-F(1,4),F(1,4)))
    zbox=((2,3),(-F(1,2),F(1,2)),(-F(1,10),F(1,10)),(-F(1,10),F(1,10)))
    weights=(1,2,1);rms={'x':F(1,20),'y':F(1,20)}
    cert=module.reference_face_certificate(qbox,zbox,rows,weights,rms,5)
    check('three-row two-axis whole-cell gate excludes',cert['excluded'])
    check('independent score minimum exactly one half',cert['weighted_lower']==F(1,2))
    check('separate original-count squared radii',cert['separate_axis_noise_squared']=={'x':F(1,40),'y':F(1,20)})
    check('all16 common affine corners certified',len(cert['corners'])==16 and all(v['interval'][0]>=F(1,2) for v in cert['corners']))
    check('all three references proved inside band',all(r['reference_in_band_by_enclosure'] for r in cert['row_checks']))
    probes=0
    for q,r,d,g,px,py in product((-F(1,3),0,F(1,3)),(-F(1,4),0,F(1,4)),(2,F(5,2),3),(-F(1,2),0,F(1,2)),(-F(1,10),0,F(1,10)),(-F(1,10),0,F(1,10))):
        q,r,d,g,px,py=map(F,(q,r,d,g,px,py))
        f=q*q+r*r+d*r/10+g*q+px-py;h=q/5
        refs=(f+h,f,f-h);mu=F(3*d-2)/11
        increments=(F(1,4),-F(1,2),F(1,8));signs=(1,-1,1)
        minorant=sum(w*sg*(v+mu*delta) for w,sg,v,delta in zip(weights,signs,refs,increments))
        original=sum(w*sg*(v+F(3,11)*d*delta) for w,sg,v,delta in zip(weights,signs,refs,increments))
        assert minorant==F(11,8)*mu>=F(1,2) and original>=minorant
        assert all(-1<=v<=1 for v in refs)
        probes+=1
    check('729 independent shared product probes',probes==729)
    check('fresh caller-bound replay',module.verify_reference_face_certificate(qbox,zbox,rows,weights,rms,5,cert))
    corrupted=deepcopy(cert);corrupted['source_binding_verified']=True
    check('provenance corruption rejected',not module.verify_reference_face_certificate(qbox,zbox,rows,weights,rms,5,corrupted))
    check('count change rejected',not module.verify_reference_face_certificate(qbox,zbox,rows,weights,rms,6,cert))
    check('weight change rejected',not module.verify_reference_face_certificate(qbox,zbox,rows,(1,1,1),rms,5,cert))
    check('unconditional scope is refused',cert['threshold_only'] and not cert['unconditional_residual_minorant_proved'] and not cert['source_binding_verified'] and not cert['physical_guard_provenance_verified'])
    for name in module.REQUIRED:
        missing=deepcopy(rows);missing[0]['declarations'][name]=False
        result=module.reference_face_certificate(qbox,zbox,missing,weights,rms,5)
        check('missing declaration prevents weighted gate '+name,not result['excluded'] and not result['all_weighted_rows_ready'])
    def scalar(reference,delta,target=F(0),sign=1):
        item=row(0,'x',sign,delta)
        item['reference']=(constant(reference),constant(0),constant(0),constant(0),constant(0))
        item['value']=target
        return item
    def prove(item):return module.reference_face_certificate(qbox,zbox,(item,),(1,),{'x':0,'y':0},5)
    outward=prove(scalar(3,F(1,9)))
    check('outside upper band outward excludes',outward['excluded'] and outward['reason']=='outside_band_order' and not outward['row_checks'][0]['reference_in_band_by_enclosure'])
    check('outside upper band moving inward unresolved',not prove(scalar(3,-F(1,9),sign=-1))['excluded'])
    check('outside lower band outward excludes',prove(scalar(-3,-F(1,9),sign=-1))['excluded'])
    check('in-band allowed endpoint with zero increment survives',not prove(scalar(1,0,target=1))['excluded'])
    check('in-band endpoint with strict outward increment excludes',prove(scalar(1,F(1,9),target=1))['excluded'])
    uncertain=scalar(0,F(1,9));uncertain['reference'][0]['remainder']=(-3,3)
    check('unverified reference band stays unresolved',not prove(uncertain)['excluded'] and not prove(uncertain)['all_weighted_rows_ready'])
    ratio=scalar(0,F(1,9));ratio['band']=('ratio',F(13,8))
    c15=module.reference_face_certificate(qbox,zbox,(ratio,),(1,),{'x':0,'y':0},5,terminal_cap='terminal15')
    check('new flat reference ratio has exact positive slope',c15['row_checks'][0]['derivative_floor']==F(1173,44000) and c15['excluded'])
    check('same ratio invalid for native18 slope',not prove(ratio)['excluded'])
    for L,A,B,expected in ((3,4,1,False),(F(7,2),4,1,True),(1,4,1,False),(-4,4,1,False),(0,0,0,False),(F(1,10),0,0,True),(2,1,1,False)):
        assert module._strict_radical_sum(F(L),F(A),F(B))==expected
    check('seven independent exact radical sign and equality cases',True)
    check('row cap returns unresolved',not module.reference_face_certificate(qbox,zbox,rows,weights,rms,5,max_rows=2)['excluded'])
    check('degree cap returns unresolved',not module.reference_face_certificate(qbox,zbox,rows,weights,rms,5,max_degree=1)['excluded'])
    for label,items,ww in (('duplicate',rows+(rows[0],),weights+(1,)),('negative weight',rows,(-1,2,1))):
        rejected=False
        try:module.reference_face_certificate(qbox,zbox,items,ww,rms,5)
        except ValueError:rejected=True
        check('malformed request refused '+label,rejected)
    paths=('risley_lattice/reference_face_terminal_v17_2026_09_27.py',
        'paper/REFERENCE_FACE_TERMINAL_V17_2026_09_27.md',
        'experiments/reference_face_independent_audit_v17_2026_09_27.py',
        'paper/REFERENCE_FACE_INDEPENDENT_AUDIT_V17_2026_09_27.md')
    report=dict(status='PASS',check_count=len(checks),checks=checks,
        independent_shared_product_probes=probes,independent_noise_axes=2,
        optical_numerical_evaluations=0,observations_instantiated=0,
        source_provenance_is_unverified_hypothesis=True,unconditional_residual_minorant_proved=False,
        full18_recovery_proved=False,
        source_sha256={path:sha256((ROOT/path).read_bytes()).hexdigest() for path in paths})
    target=ROOT/'experiments/results/universal_attack_2026_09_27/reference_face_independent_audit_v17.json'
    target.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',checks=len(checks),independent_probes=probes)))


if __name__=='__main__':main()
