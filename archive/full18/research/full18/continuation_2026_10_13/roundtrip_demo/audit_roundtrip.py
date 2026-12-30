"""Independent interval audit of the rounded-record inverse roundtrip.

This checker does not call the generator or solver. It reads their finite
artifacts and implements the Q-scaled Snell circuit directly in scalar
80-digit mpmath interval arithmetic. Exact-decimal truth and exact-dyadic
recovery are never replaced by one another. The unit-ray generator circuit
is used only as a second formulation for interval-overlap consistency checks.
"""
from fractions import Fraction as Q
from pathlib import Path
import hashlib
import json
import math
import sys
import mpmath as mp

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'noise_tolerance'))
from ambiguity_unit_ray_audit import forward as unit_forward
iv=mp.iv
iv.dps=80
PRIOR=[('-3.5','3.5')]*3+[('-18','18')]*6+[('1.3','1.8')]*3
PRIOR += [('-25','25')]*2+[('-5','5')]*2+[('2','15'),('50','200')]


def interval(q):
    q=Q(q)
    return iv.mpf(q.numerator)/q.denominator


def endpoint(value,upper):
    sign,man,exponent,_=value._mpi_[int(upper)]
    q=Q(int(man))*(Q(2)**int(exponent))
    return -q if sign else q


def rational_record(q):
    return {'numerator':q.numerator,'denominator':q.denominator}


def upper_float(q):
    f=float(q)
    return f if Q(f)>=q else math.nextafter(f,math.inf)


def forward(theta,sample):
    """Q-scaled rationalized optics, independent of the unit-ray generator."""
    degree=iv.pi/180
    t=[iv.tan(a*degree) for a in theta[12:14]]
    rho=t[0]**2+t[1]**2
    norm2=1+rho
    X=t[:]
    p=[theta[14+a]+6*t[a] for a in range(2)]
    n=theta[9:12]
    incoming_z=iv.mpf(1)
    guards={}
    def guard(name,value):
        assert value.a>0,(name,sample,value)
        q=endpoint(value,False)
        guards[name]=min(guards.get(name,q),q)
    for j in range(3):
        angle=theta[j]*(2*iv.pi)*(iv.mpf(sample)/20)+theta[6+j]*degree
        tilt=iv.tan(theta[3+j]*degree)
        u=[tilt*iv.cos(angle),tilt*iv.sin(angle)]
        D=1+tilt**2
        rad=n[j]**2+(n[j]**2-1)*rho if j==0 else n[j]**2*norm2-X[0]**2-X[1]**2
        guard('incoming_air_axial_scaled',incoming_z)
        guard('glass_radicand_scaled',rad)
        H=iv.sqrt(rad)
        P=H-u[0]*X[0]-u[1]*X[1]
        guard('incoming_normal_scaled_numerator',P)
        delta=P**2-D*(n[j]**2-1)*norm2
        guard('exit_discriminant_scaled',delta)
        E=iv.sqrt(delta)
        c=(n[j]**2-1)*norm2/(P+E)
        Z=H-c
        Xn=[X[a]+u[a]*c for a in range(2)]
        A=3+u[0]*p[0]+u[1]*p[1]
        guard('internal_traversal_numerator',A)
        guard('outgoing_axial_scaled',Z)
        pe=[p[a]+X[a]*A/P for a in range(2)]
        ext=theta[16 if j<2 else 17]-u[0]*pe[0]-u[1]*pe[1]
        guard('external_axial_travel',ext)
        p=[pe[a]+Xn[a]*ext/Z for a in range(2)]
        X,incoming_z=Xn,Z
    return p,guards


def run():
    truthfile=ROOT/'truth.json';scanfile=ROOT/'scan_input.json'
    solvefile=ROOT/'solver_result.json';comparisonfile=ROOT/'comparison.json'
    truth=json.loads(truthfile.read_text());scan=json.loads(scanfile.read_text())
    solved=json.loads(solvefile.read_text());comparison=json.loads(comparisonfile.read_text())
    assert truth['coordinate_order']==solved['coordinate_order']
    assert truth['source_distance']=='6' and truth['prism_thickness']=='3'
    exact_truth=[Q(v) for v in truth['theta_decimal']]
    exact_recovery=[Q(float(v)) for v in solved['recovered_theta']]
    assert len(exact_truth)==len(exact_recovery)==18
    for p in (exact_truth,exact_recovery):
        assert all(Q(a)<=c<=Q(b) for c,(a,b) in zip(p,PRIOR))
    eta=Q(scan['observation_error_per_coordinate_exact'])
    assert eta==Q(1,2000000) and scan['position_decimal_places']==6
    assert len(scan['samples'])==200
    thetas=[[interval(v) for v in p] for p in (exact_truth,exact_recovery)]
    maximum=[Q(0),Q(0)];at=[None,None];minimum_guards=[{},{}]
    formulation_checks=0
    for k,sample in enumerate(scan['samples']):
        assert sample['sample']==k and Q(sample['time_exact'])==Q(k,20)
        observed=[Q(sample[a]) for a in ('x','y')]
        assert all(v.denominator<=1000000 for v in observed)
        for j,theta in enumerate(thetas):
            values,guards=forward(theta,k)
            for name,value in guards.items():
                minimum_guards[j][name]=min(minimum_guards[j].get(name,value),value)
            unit=unit_forward(theta,k)
            for a,(value,target) in enumerate(zip(values,observed)):
                # Each independent interval must overlap the corresponding
                # unit-ray interval. These checks are supplementary.
                assert value.a<=unit[a].b and unit[a].a<=value.b
                formulation_checks+=1
                residual=max(abs(endpoint(value,False)-target),abs(endpoint(value,True)-target))
                assert residual<eta,(j,k,a,residual)
                if residual>maximum[j]:maximum[j],at[j]=residual,{'sample':k,'axis':'xy'[a]}
    errors=[abs(a-b) for a,b in zip(exact_truth,exact_recovery)]
    assert all(e<Q(1,1000) for e in errors)
    for e,row in zip(errors,comparison['rows']):
        assert e==Q(row['absolute_error_exact']) and row['within_0_001']
    limit=max(range(18),key=errors.__getitem__)
    result={'status':'PASS','scope':'One independently checked synthetic local roundtrip. All eighteen recovered coordinates meet .001 against the held-out truth. This does not establish global uniqueness or blind full-prior recovery.',
            'interval_precision_decimal_digits':80,
            'primary_audit_circuit':'Independent scalar Q-scaled rationalized Snell with exact rational input constants',
            'second_formulation':'Unit incident-ray interval Snell',
            'independent_formulation_overlap_checks':formulation_checks,
            'truth_rounding_checks':400,'recovered_full_record_compatibility_checks':400,
            'hard_input_error_exact':rational_record(eta),
            'max_truth_rounding_error_upper_exact':rational_record(maximum[0]),
            'max_truth_rounding_error_upper':upper_float(maximum[0]),
            'max_truth_rounding_error_at':at[0],
            'max_recovered_full_residual_upper_exact':rational_record(maximum[1]),
            'max_recovered_full_residual_upper':upper_float(maximum[1]),
            'max_recovered_full_residual_at':at[1],
            'both_points_inside_original_prior':True,'both_points_strictly_physical_at_all_samples':True,
            'all_18_native_errors_below_0_001':True,
            'max_native_actual_error_exact':rational_record(errors[limit]),
            'max_native_actual_error_upper':upper_float(errors[limit]),
            'limiting_coordinate':truth['coordinate_order'][limit],
            'native_error_rows':[{'coordinate':name,'absolute_error_exact':rational_record(e),'absolute_error_upper':upper_float(e)} for name,e in zip(truth['coordinate_order'],errors)],
            'physical_guard_minima_exact':[ {name:rational_record(q) for name,q in guards.items()} for guards in minimum_guards]}
    paths=[truthfile,scanfile,solvefile,comparisonfile,Path(__file__),ROOT.parent/'noise_tolerance'/'ambiguity_unit_ray_audit.py']
    result['source_sha256']={str(p.relative_to(ROOT.parent)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    (ROOT/'audit_roundtrip.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ['status','truth_rounding_checks','recovered_full_record_compatibility_checks','max_truth_rounding_error_upper','max_recovered_full_residual_upper','max_native_actual_error_upper','limiting_coordinate']},indent=2))


if __name__=='__main__':run()
