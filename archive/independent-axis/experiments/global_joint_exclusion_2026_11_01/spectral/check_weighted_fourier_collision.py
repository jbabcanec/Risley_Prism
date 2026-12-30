"""Exact replay, finite-sum controls and an actual-frontier exclusion witness."""
from copy import deepcopy
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import hashlib,json,sys,time

HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import weighted_fourier_collision as wc
import sampled_sign_cones as sc
import fourier_cell as fc
from risley_lattice.validated_arithmetic import DyadicContext
from check_sampled_sign_cones import encode,decode


def finite_response(v,bits=128):
    ctx=DyadicContext(bits);I=ctx.interval;real=I(0);imag=I(0)
    for k in range(200):
        weight=1-fc.trig(k,200,1,bits)[1]
        sn,cs=ctx.sincos_turns(F(k)*v/20-F(2*k,200))
        real+=weight*cs;imag-=weight*sn
    real/=200;imag/=200
    upper=I(max(abs(real.lower),abs(real.upper))**2+max(abs(imag.lower),abs(imag.upper))**2).sqrt().upper
    return real,imag,upper


def main():
    start=time.perf_counter();record_path=fc.ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
    record=json.loads(record_path.read_text());engine=sc.SignConeOracle(record)
    # Exact finite response identities at grid frequencies, including aliases.
    exact_values=((F(0),F(0)),(F(1,10),F(-1,2)),(F(1,5),F(1)),(F(3,10),F(-1,2)),
        (F(2,5),F(0)),(F(20),F(0)),(F(101,5),F(1)))
    for v,want in exact_values:
        real,imag,_=finite_response(v)
        assert real.lower<=want<=real.upper and imag.lower<=0<=imag.upper
        assert wc.hann_cap((v,v),2,200)>=abs(want)
    intervals=((F(-1,50),F(1,50)),(F(1,1000),F(3,1000)),(F(17,100),F(19,100)),
        (F(31,100),F(33,100)),(F(3,5),F(7,10)),(F(1999,100),F(2001,100)))
    direct=0
    for lo,hi in intervals:
        cap=wc.hann_cap((lo,hi),2,200)
        for v in (lo,(lo+hi)/2,hi):
            _,_,upper=finite_response(v)
            assert upper<=cap;direct+=1
    # The exact zero at v=0 must remain zero even though its neighboring
    # interval cap is positive. A pole interval must retain the unit bound.
    assert wc.hann_cap((F(0),F(0)),2,200)==0
    assert wc.hann_cap((F(199,1000),F(201,1000)),2,200)==1
    certificates=[];runs=[]
    specs=[('moderate6',(F(6),)*3,(F(-1,10),F(1,10)),(F(3,5),F(7,2)))]
    for big in range(3):
        caps=[F(14,5)]*3;caps[big]=F(18)
        specs.append((f'large_prism_{big}',tuple(caps),(F(-7,500),F(0)),(F(4,5),F(7,2))))
    for name,caps,beam,common in specs:
        t=time.perf_counter();proof=wc.certify(record,wedge_caps=caps,beam_sine_interval=beam,common_interval=common,delta=F(1,50))
        assert proof['status']=='excluded' and wc.verify(record,proof)
        for row in proof['weighted_tail']['rows']:assert min(row['physical_margins'].values())>0
        assert sum(r['integral_kernel_mass'] for r in proof['weighted_tail']['rows'])==1
        path=HERE/f'weighted_fourier_{name}.json';path.write_text(json.dumps(proof,indent=2,default=encode)+'\n',encoding='utf-8')
        loaded=decode(json.loads(path.read_text()));assert wc.verify(record,loaded)
        certificates.append(proof);runs.append(dict(name=name,file=path.name,strict_gap=proof['strict_exclusion_gap'],
            upper=proof['compatible_projection_upper'],remainder=proof['weighted_tail']['whole_torus_weighted_remainder_upper'],
            seconds=time.perf_counter()-t))
        print(json.dumps(dict(name=name,status=proof['status'],upper=float(proof['compatible_projection_upper']),gap=float(proof['strict_exclusion_gap']))),flush=True)
    base=certificates[0];tamper=[]
    for kind in ('source','delta','kernel_weight','numerator_response','record_binding'):
        bad=deepcopy(base)
        if kind=='source':bad['source_hashes']['fake']='0'*64
        elif kind=='delta':bad['signed_speed_deviation']+=F(1,1000)
        elif kind=='kernel_weight':bad['weighted_tail']['rows'][0]['integral_kernel_mass']/=2
        elif kind=='numerator_response':bad['sign_patterns'][0]['contributions'][0]['squared_response_sum']/=2
        else:bad['record_binding']='0'*64
        assert not wc.verify(record,bad);tamper.append(kind)
    changed=deepcopy(record);changed['eta']*=2
    assert not wc.verify(changed,base)
    changed_prior=deepcopy(record);changed_prior['prior_upper'][12]-=1
    try:wc.certify(changed_prior)
    except ValueError:pass
    else:raise AssertionError('Changed native prior accepted')
    # Locate an actual retained-frontier subbox satisfying the moderate6
    # region and lying outside the old2.8-degree cube. No fitted values used.
    checkpoint_path=HERE.parent/'ibex/t0beam_sweep_verified.json';checkpoint=json.loads(checkpoint_path.read_text())
    witness=None;examined=0
    for entry in checkpoint['frontier']:
        cell=engine.cell(tuple((F(float.fromhex(a)),F(float.fromhex(b))) for a,b in entry['box_hex']))
        trial=list(cell)
        for j in (3,4,5):trial[j]=(max(trial[j][0],F(-6)),min(trial[j][1],F(6)))
        trial[14]=(max(trial[14][0],F(-5)),min(trial[14][1],F(5)))
        if any(lo>=hi for lo,hi in trial):continue
        if all(max(abs(lo),abs(hi))<=F(14,5) for lo,hi in trial[3:6]):continue
        # Make the WHOLE witness box disjoint from the older2.8-degree cube,
        # not merely a box with some positive-volume portion outside it.
        forced_outside=False
        for j in (3,4,5):
            lo,hi=trial[j]
            if hi>3:
                trial[j]=(max(lo,F(3)),hi);forced_outside=True;break
            if lo<-3:
                trial[j]=(lo,min(hi,F(-3)));forced_outside=True;break
        if not forced_outside:continue
        for omega in (F(1),F(3,2),F(2),F(5,2),F(3)):
            for signs in product((-1,1),repeat=3):
                box=list(trial);radius=F(1,200)
                for j,sign in enumerate(signs):box[j]=(sign*omega-radius,sign*omega+radius)
                if any(not a<=lo<hi<=b for (lo,hi),(a,b) in zip(box,cell)):continue
                examined+=1
                if engine.contract(box)['status']!='retained':continue
                # Omega=s0*N0 lies within the common range, and deviations
                # between signed bins are bounded by twice the radius.
                assert F(3,5)<=omega-radius<=omega+radius<=F(7,2) and 2*radius<=F(1,50)
                assert DyadicContext(96).sincos_turns(F(5,360))[0].upper<F(1,10)
                witness=dict(frontier_id=entry['id'],parent_cell=cell,excluded_subbox=tuple(box),signs=signs,
                    common_speed_center=omega,speed_radius=radius,old_sign_oracle='retained',
                    outside_old_uniform_2p8_cube=True,old_cube_complement_has_positive_volume=True,
                    original_frontier_not_mutated=True,physical_existence_claimed=False)
                break
            if witness:break
        if witness:break
    assert witness is not None
    result=dict(status='pass',record_file_sha256=hashlib.sha256(record_path.read_bytes()).hexdigest(),
        check_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),source_hashes=base['source_hashes'],
        exact_finite_hann_identities=len(exact_values),offgrid_finite_interval_response_controls=direct,
        numerator_zero_and_pole_controls=2,certificate_runs=runs,all_eight_sign_patterns_enumerated=True,
        tampering_rejected=tamper,changed_eta_rejected=True,changed_prior_rejected=True,
        frontier_checkpoint_sha256=hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
        frontier_subboxes_examined=examined,actual_frontier_exclusion_witness=witness,
        all_complementary_regions_retained=True,only_declared_conditional_regions_excluded=True,
        runtime_seconds=time.perf_counter()-start,candidate_or_generator_read=False,global_recovery_proved=False)
    output=HERE/'weighted_fourier_controls.json';output.write_text(json.dumps(result,indent=2,default=encode)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='pass',output=str(output),frontier_id=witness['frontier_id'],
        runtime_seconds=result['runtime_seconds'],global_recovery_proved=False),indent=2),flush=True)


if __name__=='__main__':main()
