"""Independent scalar coefficient, real-amplitude conversion and tamper controls."""
from pathlib import Path
from fractions import Fraction as F
from copy import deepcopy
from unittest.mock import patch
import json,time
import numpy as np
import signed_native_joint_rows_v2 as rows
from risley_lattice.validated_arithmetic import DyadicContext

PROOF=rows.HERE/'signed_later_native512/lp3/joint_signed_rows.json'
PROOF_SHA='822b34a2c1413578c0328cffb4e91b476e495a7e3964758bc7fabbd8ae77c8e1'


def main():
    start=time.perf_counter()
    assert rows.signed.sha(PROOF)==PROOF_SHA
    proof=json.loads(PROOF.read_text());rows.signed.hashes(proof['input_and_source_hashes'])
    table=np.fromfile(rows.BASE/'algebra/directed_magnitude_tables_16000/sin16000_i64le.bin',dtype='<i8').reshape(16000,2)
    observations=np.fromfile(rows.BASE/'algebra/directed_magnitude_tables/rows_i64le.bin',dtype='<i8').reshape(-1,5)
    ctx=DyadicContext(192);Q=rows.signed.Q;checked=rotor_checks=conversion_checks=0
    def sine(lo,hi):
        assert lo<=hi
        if hi-lo>=16000:return -Q,Q
        lo_values=[];hi_values=[]
        for i in range(lo,hi+1):lo_values.append(int(table[i%16000,0]));hi_values.append(int(table[i%16000,1]))
        return min(lo_values),max(hi_values)
    for label in proof['labels']:
        coarse,remainder=divmod(label['native_key'],64);oldchild,newchild=divmod(remainder,8)
        categories=(coarse//1400**2,(coarse//1400)%1400,coarse%1400)
        speed=[4*(c%700-350)+2*((oldchild>>j)&1)+((newchild>>j)&1) for j,c in enumerate(categories)]
        signs=tuple(1 if c>=700 else -1 for c in categories)
        assert signs==tuple(label['wedge_signs'])
        for row in label['rows']:
            axis,k,l,sign,threshold=map(int,observations[row['row_index']]);assert [axis,k,l,sign,threshold]==row['observation_row']
            cs=[]
            for j,n in enumerate(speed):
                phase=(label['phase']>>(3*j))&7;offset=-800+200*phase+(4000 if axis else 0)
                al,ah=sine((k+l)*n+offset,(k+l)*(n+1)+offset+200);bl,bh=sine((k-l)*n,(k-l)*(n+1))
                products=(al*bl,al*bh,ah*bl,ah*bh);a,b=min(products),max(products)
                rl,rh=((-2*b)//Q,-((2*a)//Q)) if axis==0 else ((2*a)//Q,-((-2*b)//Q))
                h=rh if signs[j]*sign>0 else -rl;coefficient=(512,384,256)[j]*h if h>=0 else (10 if j==2 else 0)*h;cs.append(coefficient)
                for t in (F(1,4),F(1,2),F(3,4)):
                    N=(n+t)/400;ay=-18+F(9,2)*(phase+t)
                    sk,ck=ctx.sincos_turns(N*F(k,20)+ay/360);sl,cl=ctx.sincos_turns(N*F(l,20)+ay/360)
                    h_actual=sign*signs[j]*((sk-sl) if axis else (ck-cl))
                    necessary=((512,384,256)[j]*h_actual.upper if h_actual.upper>=0 else (10 if j==2 else 0)*h_actual.upper)
                    assert necessary<=F(coefficient,Q);rotor_checks+=1
            assert cs==row['integer_coefficients']
            c_native=tuple(F(v) for v in row['native_signed_sine_coefficients'])
            assert c_native==tuple(F(c*signs[j],Q) for j,c in enumerate(cs))
            assert F(row['lower'])==F(threshold,Q)
            assert F(row['absolute_support_upper'])==F(sum(abs(v) for v in cs)*31,100*Q)
            for alpha in ((F(1,10000),F(27,100),F(13,100)),(F(0),F(309,1000),F(1,7))):
                left_integer=sum(c*Q*a for c,a in zip(cs,alpha));left_native=sum(c*signs[j]*alpha[j] for j,c in enumerate(c_native))
                assert left_integer==Q*Q*left_native and F(threshold*Q,Q*Q)==F(row['lower']);conversion_checks+=1
            checked+=1
    # The cold producer checked complete current ancestry before/after deriving
    # these rows. These local controls independently recompute their arithmetic;
    # public schema/serialization corruption uses a fixed authoritative result.
    rejected=[]
    with patch.object(rows,'build',return_value=deepcopy(proof)):
        assert rows.verify(proof)
        for name,mutate in (
            ('changed_coefficient',lambda p:p['labels'][0]['rows'][0]['integer_coefficients'].__setitem__(0,1)),
            ('changed_native_sine_coefficient',lambda p:p['labels'][0]['rows'][0]['native_signed_sine_coefficients'].__setitem__(0,'1')),
            ('changed_threshold',lambda p:p['labels'][0]['rows'][0].__setitem__('lower','1000')),
            ('wrong_label',lambda p:p['labels'][0].__setitem__('phase',511)),
            ('dropped_native_unknown',lambda p:p.__setitem__('original_native_unknowns',17)),
            ('false_global_claim',lambda p:p.__setitem__('global_recovery_proved',True))):
            bad=deepcopy(proof);mutate(bad);assert not rows.verify(bad);rejected.append(name)
    result=dict(status='PASS',proof_sha256=PROOF_SHA,source_sha256=rows.signed.sha(__file__),
        scalar_integer_rows_recomputed=checked,independent_192bit_rotor_checks=rotor_checks,exact_real_amplitude_conversion_checks=conversion_checks,
        negative_controls=rejected,full_ancestry_cold_checked_by_producer_before_and_after=True,
        cached_expected_proof_used_only_for_schema_tamper_controls=True,seconds=time.perf_counter()-start,global_recovery_proved=False)
    out=PROOF.with_name('joint_signed_rows_controls.json')
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':main()
