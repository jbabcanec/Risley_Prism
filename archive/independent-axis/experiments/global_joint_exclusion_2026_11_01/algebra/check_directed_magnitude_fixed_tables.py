"""Independent precision, integer rounding, row and tamper table controls."""
from copy import deepcopy
from fractions import Fraction as F
from pathlib import Path
import hashlib,json,random,sys,time
import directed_magnitude_fixed_tables as fixed
import directed_rotor_magnitude as exact


if __name__=='__main__':
    started=time.perf_counter();record=json.loads(fixed.RECORD.read_text())
    certificate=json.loads((fixed.OUT/'certificate.json').read_text())
    table=fixed.unpack_rows((fixed.OUT/'sin4000_i64le.bin').read_bytes(),2)
    rows=fixed.unpack_rows((fixed.OUT/'rows_i64le.bin').read_bytes(),5)
    assert fixed.verify(record,certificate,point_bits=192)
    assert all(-fixed.Q<=lo<=hi<=fixed.Q and hi-lo<=1 for lo,hi in table)
    assert all(table[(r+2000)%4000]==(-table[r][1],-table[r][0]) for r in range(4000))
    assert table[200]==(331804471,331804472)
    extrema=[((-4000,0),(-fixed.Q,fixed.Q)),((1000,1000),(fixed.Q,fixed.Q)),
        ((-1000,-1000),(-fixed.Q,-fixed.Q)),((-500,1000),(-table[500][1],fixed.Q)),
        ((3000,4500),(-fixed.Q,table[500][1]))]
    for interval,expected in extrema:assert fixed.sine_range(table,*interval)==expected,(interval,expected)
    rng=random.Random(20261101);trig=exact.TrigRanges(192);S=trig.point(F(1,20))[1]
    checked=0
    for _ in range(1024):
        n=rng.randrange(-350,350);k=rng.randrange(1,200);l=rng.randrange(k);axis=rng.randrange(2)
        bound=fixed.rotor_difference(table,n,k,l,axis)
        direct=trig.difference((F(n,100),F(n+1,100)),k,l,axis)[-1]
        assert F(bound[0],fixed.Q)<=direct[0]<=direct[1]<=F(bound[1],fixed.Q)
        for sign in (-1,1):
            upper=fixed.positive_face_upper(table,n,k,l,axis,sign)
            rational=S*max(F(0),direct[1] if sign==1 else -direct[0])
            assert rational<=F(upper,fixed.Q) and 0<=upper<=2*fixed.Q
            checked+=1
    y,eta,prior,radius,qualified=fixed.contract(record)
    for axis,k,l,sign,lower in rows:
        value=fixed.Q*(sign*(y[k][axis]-y[l][axis])-2*eta)
        assert lower<=value<lower+1 and lower>0 and k>l
        assert k in qualified[axis] and l in qualified[axis]
    rejected=[]
    for name in ('caps','source','coordinate_columns','native_phase','qualified_rows'):
        bad=deepcopy(certificate)
        if name=='caps':bad['partial_caps'][0]=4095
        elif name=='source':bad['source_hashes']['invented']='0'*64
        elif name=='coordinate_columns':bad['row_layout']['columns'][0]='wrong_axis'
        elif name=='native_phase':bad['native_phase_interval']=[-17,17]
        else:bad['qualified_samples_by_axis'][0]['samples'].pop()
        assert not fixed.verify(record,bad),name;rejected.append(name)
    changed=deepcopy(record);changed['eta']*=2
    assert not fixed.verify(changed,certificate);rejected.append('eta')
    result=dict(status='PASS_EXACT_FIXED_TABLES',sine_points_independently_revalidated=4000,
        generation_bits=128,independent_bits=192,quarter_turn_cases=len(extrema),
        rational_rotor_intervals_checked=1024,signed_face_upper_checks=checked,
        exact_observation_rows=len(rows),qualified_samples=[len(v) for v in qualified],
        maximum_table_integer_width=max(hi-lo for lo,hi in table),
        tampering_rejected=rejected,certificate_sha256=fixed.sha(fixed.OUT/'certificate.json'),
        source_sha256=fixed.sha(__file__),kernel_source_hashes=fixed.sources(),seconds=time.perf_counter()-started,
        optical_partial_caps_proved_here=False,actual_exclusions_proved=False,global_recovery_proved=False)
    out=fixed.OUT/'controls.json'
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
