"""Independent nuisance-corner and exact replay controls for full beam bounds."""
from fractions import Fraction as F
from copy import deepcopy
from itertools import product
from pathlib import Path
import json,time,sys
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import zero_face_full_beam_bounds as z
import numpy as np
import sympy as sp
from risley_lattice.validated_arithmetic import DyadicContext

def main():
    started=time.perf_counter();record=json.loads(z.old.RECORD.read_text());out=z.OUT
    proof=json.loads((out/'certificate.json').read_text())
    with np.load(out/'bounds.npz',allow_pickle=False) as data:arrays={k:data[k].copy() for k in data.files}
    assert z.verify(record,proof,arrays)
    prior=tuple(tuple(map(F,p)) for p in proof['original_prior']);rows=proof['thresholds'];precise=z.threshold_envelopes(prior,256)
    for a,b in zip(rows,precise):
        for prefix in ('minimum','maximum'):
            assert F(a[prefix+'_lower'])<=b[prefix+'_lower']<=b[prefix+'_upper']<=F(a[prefix+'_upper'])
    beta,n=sp.symbols('beta n',real=True)
    f=sp.sin(beta)/sp.sqrt(n*n-sp.sin(beta)**2)
    claimed=n*n*sp.cos(beta)/(n*n-sp.sin(beta)**2)**sp.Rational(3,2)
    assert sp.simplify(sp.diff(f,beta)-claimed)==0
    # Compute every nuisance corner independently through the flat propagation recurrence.
    ctx=DyadicContext(192);I=ctx.interval;corners=0
    for eighth in (-200,-160,-80,-1,0,1,80,160,200):
        s,c=ctx.sincos_turns(F(eighth,8*360))
        if eighth==0:s=I(0);c=I(1)
        tangent=s/c;row=rows[eighth+200]
        for indices in product((0,1),repeat=6):
            source=prior[16][indices[0]];gap=prior[13][indices[1]];screen=prior[12][indices[2]]
            position=I(source)+6*tangent
            for j,distance in enumerate((gap,gap,screen)):
                glass=prior[9+j][indices[3+j]]
                position=position+3*s/(I(glass*glass)-s*s).sqrt()+I(distance)*tangent
            assert F(row['minimum_lower'])<=position.lower<=position.upper<=F(row['maximum_upper'])
            corners+=1
    # Replay every distinct selected lower/upper inequality with exact observations.
    eta=F(record['eta']);inequalities=0;minimum=None
    for axis in (0,1):
        for direction in ('lower','upper'):
            sample=arrays[direction+'_sample'][:,axis];values=arrays['beam_'+direction+'_eighth_degrees'][:,axis]
            for k,eighth in np.unique(np.stack((sample,values),axis=1),axis=0):
                if k<0 or (direction=='lower' and eighth==-200) or (direction=='upper' and eighth==200):continue
                row=rows[int(eighth)+200];observed=F(record['positions'][int(k)][axis])
                gap=observed-eta-F(row['maximum_upper']) if direction=='lower' else F(row['minimum_lower'])-observed-eta
                assert gap>0;minimum=gap if minimum is None else min(minimum,gap);inequalities+=1
    assert np.all(arrays['beam_lower_eighth_degrees']<=arrays['beam_upper_eighth_degrees'])
    assert len(arrays['key'])==79734 and proof['removed_labels']==0
    # Read-back deep copy and API negative controls, including impossible source/nuisance scope.
    rejected=[]
    for name in ('threshold','scope','native_prior'):
        bad=deepcopy(proof)
        if name=='threshold':bad['thresholds'][0]['maximum_upper']='999'
        elif name=='scope':bad['no_zero_output_strip_assumption']=False
        else:bad['original_prior'][16]=['0','0']
        assert not z.verify(record,bad,arrays);rejected.append(name)
    bad={k:v.copy() for k,v in arrays.items()};bad['beam_upper_eighth_degrees'][0,0]-=1
    assert not z.verify(record,proof,bad);rejected.append('unsupported_upper_tightening')
    bad={k:v.copy() for k,v in arrays.items()};bad['key'][0]+=1
    assert not z.verify(record,proof,bad);rejected.append('changed_parent_label')
    changed=deepcopy(record);changed['eta']*=2
    assert not z.verify(changed,proof,arrays);rejected.append('changed_record_eta')
    report=dict(status='PASS',certificate_sha256=z.sha(out/'certificate.json'),source_sha256=z.sha(z.__file__),
        controls_source_sha256=z.sha(__file__),full_serialized_replay=True,all_parent_labels_retained=79734,
        fresh_256bit_two_sided_thresholds=401,independent_192bit_nuisance_corners=corners,
        exact_glass_slope_derivative_identity=True,distinct_exact_output_inequalities=inequalities,
        minimum_exact_output_inequality_gap=str(minimum),tampering_rejected=rejected,
        candidate_read=False,truth_read=False,global_recovery_proved=False,seconds=time.perf_counter()-started)
    path=out/'controls.json'
    if path.exists():raise FileExistsError(path)
    path.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)

if __name__=='__main__':main()
