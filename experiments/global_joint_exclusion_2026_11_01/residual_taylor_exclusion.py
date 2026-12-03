"""Deterministic local native-box exclusion by a fixed residual functional.

For any FIXED real lambda, compatible data imply g=lambda.(F-y)<=eta||lambda||1.
At an expansion point x, interval AD encloses g(x), its gradient, and every
Hessian along the native box. Exact Fraction reductions retain cancellation
in lambda.Hmid; only the outward Hessian radii use absolute lambda. Therefore
g >= g0_lower + min_box(gradient.delta) - sum_ij |H_ij| r_i r_j/2.
The linear support uses the actual asymmetric prior-clipped box. The AD box
may be larger; all of it must pass the same physical branch guards. No optimum,
statistical assertion, fitted-truth initialization or existence is assumed.
"""
from pathlib import Path
from fractions import Fraction as F
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
import hashlib,json,sys,time
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'experiments/global_exclusion_continue_2026_11_01'),str(HERE/'algebra')]
if sys.version_info[:2]==(3,12):sys.path.insert(0,str(ROOT/'.codex-deps'))
import numpy as np
from local_feasibility import ideal_forward_iv2
from risley_lattice.ivx import MarginError
from risley_lattice.exact_prior import export_prior
from native_direction_caps import plain,digest


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sources():
    paths=[Path(__file__),ROOT/'experiments/global_exclusion_continue_2026_11_01/local_feasibility.py']
    paths += [ROOT/'risley_lattice'/f'{name}.py' for name in ('decision_clock','fmodel','ivx2','ivx','exact_prior')]
    return {str(path.relative_to(ROOT)):sha(path) for path in paths}


def dot_exact(weights,values):
    """Both weights and stored binary64 interval data are exact rational inputs."""
    return sum((a*F(float(b)) for a,b in zip(weights,values)),F(0))


def core(record,center,weights=None):
    if record.get('model')!='independent_axis' or record.get('clock')!='ideal_k_over_20':raise ValueError('Wrong mathematical model/clock')
    y=np.asarray(record['positions'],float);x=np.asarray(center,float);eta=F(record['eta'])
    prior=tuple(tuple(F(*v) for v in row['native_interval']) for row in export_prior()['coordinates'])
    if y.shape!=(200,2) or not np.isfinite(y).all() or x.shape!=(18,) or not np.isfinite(x).all() or eta<0:
        raise ValueError('Expected finite all200 record, native18 center and nonnegative eta')
    exact_x=tuple(F(float(a)) for a in x)
    if any(not lo<=a<=hi for a,(lo,hi) in zip(exact_x,prior)):raise ValueError('Center outside original prior')
    point=ideal_forward_iv2(x,np.zeros(18),200,10.)
    fm,fr,jm,jr,hm,hr,margins=point
    lam=np.asarray(fm-y.ravel() if weights is None else weights,float)
    if lam.shape!=(400,) or not np.isfinite(lam).all() or not np.any(lam):raise ValueError('Finite nonzero fixed functional required')
    w=tuple(F(float(a)) for a in lam);wa=tuple(abs(a) for a in w)
    g0=sum((a*(F(float(b))-F(float(c))) for a,b,c in zip(w,fm,y.ravel())),F(0))-dot_exact(wa,fr)
    gm=tuple(dot_exact(w,jm[:,j]) for j in range(18));gr=tuple(dot_exact(wa,jr[:,j]) for j in range(18))
    G=tuple(tuple(dot_exact(w,hm[:,j,k]) for k in range(18)) for j in range(18))
    return dict(record=record,record_binding=digest(record),center=x,exact_center=exact_x,prior=prior,eta=eta,
        weights=w,absolute_weights=wa,g0_lower=g0,gradient_mid=gm,gradient_rad=gr,hessian_mid=G,
        point_hm=hm,point_values=fm,point_radii=fr,point_margins=margins,source_hashes=sources())


def bound(data,box):
    box=tuple(tuple(F(v) for v in pair) for pair in box);x=data['exact_center']
    if len(box)!=18 or any(len(pair)!=2 for pair in box):raise ValueError('Expected18 native intervals')
    if any(not lo<=a<=v<=b<=hi for v,(a,b),(lo,hi) in zip(x,box,data['prior'])):raise ValueError('Native box must contain center and lie in original prior')
    delta=tuple((a-v,b-v) for v,(a,b) in zip(x,box));radii=tuple(max(abs(a),abs(b)) for a,b in delta)
    outer=[]
    for radius in radii:
        value=float(radius)
        if F(value)<radius:value=np.nextafter(value,np.inf)
        outer.append(value)
    fm,fr,jm,jr,hm,hr,margins=ideal_forward_iv2(data['center'],np.asarray(outer),200,10.)
    if not np.array_equal(hm,data['point_hm']):raise ValueError('AD midpoint changed across the interval box')
    linear=sum((min(a*c,a*d,b*c,b*d) for a,b,(c,d) in
        ((m-r,m+r,pair) for m,r,pair in zip(data['gradient_mid'],data['gradient_rad'],delta))),F(0))
    curvature=F(0)
    for j in range(18):
        for k in range(18):
            radius=dot_exact(data['absolute_weights'],hr[:,j,k])
            curvature+=(abs(data['hessian_mid'][j][k])+radius)*radii[j]*radii[k]/2
    lower=data['g0_lower']+linear-curvature;threshold=data['eta']*sum(data['absolute_weights'],F(0))
    if sources()!=data['source_hashes']:raise ValueError('Taylor proof source changed')
    return plain(dict(schema='deterministic_fixed_functional_native_exclusion.v1',record_binding=data['record_binding'],
        model='independent_axis',clock='ideal_k_over_20',all_samples=True,sample_count=200,center=data['center'].tolist(),
        exact_native_box=box,original_prior=data['prior'],weights=[float(v) for v in data['weights']],
        symmetric_ad_radii=outer,physical_margins=margins,point_physical_margins=data['point_margins'],
        functional_at_center_lower=data['g0_lower'],asymmetric_linear_lower=linear,quadratic_remainder_upper=curvature,
        functional_box_lower=lower,compatible_noise_support_upper=threshold,strict_exclusion_gap=lower-threshold,
        whole_native_box_excluded=lower>threshold,original_prior_complement_unresolved=True,global_recovery_proved=False,
        arithmetic_assumptions='ivx A-fp and A-libm; all weighted reductions and Taylor supports use exact Fraction arithmetic',
        no_statistical_or_optimality_assumption=True,source_hashes=data['source_hashes']))


def derive(record,center,box,weights):return bound(core(record,center,weights),box)


def verify_exclusion(record,certificate):
    try:
        if certificate['whole_native_box_excluded'] is not True or certificate['record_binding']!=digest(record):return False
        rebuilt=derive(record,certificate['center'],certificate['exact_native_box'],certificate['weights'])
        return rebuilt['whole_native_box_excluded'] is True and digest(rebuilt)==digest(certificate)
    except (ValueError,TypeError,KeyError,ArithmeticError,OSError,MarginError):return False


def pilot():
    record_path=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json';diagnostic=HERE/'wrong_order_local_12s.json'
    out=HERE/'residual_taylor_exclusion_pilot.json'
    if out.exists():raise FileExistsError(out)
    record=json.loads(record_path.read_text());saved=json.loads(diagnostic.read_text())
    chosen=max(saved['permutation_results'],key=lambda row:row['best_mse']);center=chosen['best_parameters']
    start=time.perf_counter();data=core(record,center)
    native_radii=tuple(map(F,['.0025']*3+['.5']*6+['.02']*3+['2','1','.5','.5','.5','.5']))
    attempts=[];certificate=None
    for exponent in range(12):
        if time.perf_counter()-start>45:break
        scale=F(1,2**exponent);r=tuple(a*scale for a in native_radii)
        box=tuple((max(lo,x-radius),min(hi,x+radius)) for x,radius,(lo,hi) in zip(data['exact_center'],r,data['prior']))
        try:trial=bound(data,box)
        except MarginError as error:
            attempts.append(dict(scale=str(scale),physical_box_unresolved=str(error)));continue
        attempts.append(dict(scale=str(scale),functional_lower=trial['functional_box_lower'],noise_support=trial['compatible_noise_support_upper'],
            excluded=trial['whole_native_box_excluded']))
        if trial['whole_native_box_excluded']:certificate=trial;break
    controls={}
    if certificate is not None:
        controls['fresh_exact_replay']=verify_exclusion(record,certificate)
        if not controls['fresh_exact_replay']:raise AssertionError('Fresh Taylor certificate replay failed')
        bad=json.loads(json.dumps(certificate));bad['functional_box_lower']='999999';controls['false_lower_rejected']=not verify_exclusion(record,bad)
        wrong=dict(record,clock='binary_arange');controls['wrong_clock_rejected']=not verify_exclusion(wrong,certificate)
        noise=dict(record,eta=1000);controls['changed_noise_rejected']=not verify_exclusion(noise,certificate)
        # At the SAME physical center choose observations enclosing its point
        # values; a fixed functional cannot separate this compatible point.
        near=dict(record,positions=data['point_values'].reshape(200,2).tolist(),eta=float(np.max(data['point_radii'])*2))
        point_box=tuple((v,v) for v in data['exact_center'])
        near_bound=derive(near,center,point_box,[float(v) for v in data['weights']])
        controls['compatible_point_not_excluded']=not near_bound['whole_native_box_excluded']
        if not all(controls.values()):raise AssertionError('Taylor negative control failed')
    report=dict(status='LOCAL_NATIVE_BOX_EXCLUDED' if certificate else 'BOUNDED_PILOT_UNRESOLVED',
        record_sha256=sha(record_path),diagnostic_sha256=sha(diagnostic),chosen_permutation=chosen['permutation'],
        selection='largest saved physical local-fit MSE, without generating truth',initial_native_radii=plain(native_radii),
        attempts=attempts,certificate=certificate,controls=controls,seconds=time.perf_counter()-start,
        all18_box_coordinates_unknown=True,optimizer_failure_not_used_as_proof=True,global_recovery_proved=False)
    out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:report[k] for k in ('status','chosen_permutation','attempts','controls','seconds')}),flush=True)


if __name__=='__main__':pilot()
