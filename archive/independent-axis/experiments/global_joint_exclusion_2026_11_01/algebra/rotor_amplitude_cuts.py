"""Native rotor/glass amplitude necessities at every observed sample.

For axis a and sign sigma, define
 Z=sigma*sin(beta_a)+sum sqrt(n_i²-1)*max(sigma*s_ia(k),0).
The exact Snell increment is s_ia*(D_i-E_i), with0<=D_i-E_i<=sqrt(n_i²-1).
Consequently Z bounds every reflected prefix horizontal ray component.
If Z<=z in[0,1), monotone slope bounds and the exact affine transfer identity
give sigma*Y<=U(z), defined below. Whenever sigma*observed-eta>U(z), Z>z is
necessary. Closed Z>=z is a sound outer cut. All18 parameters remain unknown.
"""
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path
import hashlib,json
from amplitude_tradeoff import HERE,ROOT,derive as amplitude_foundation,plain,digest,q
from risley_lattice.validated_arithmetic import DyadicContext

G=F(11,8)
SOURCE=5*G**3
AIR=6*G**3+15*(G**2+G)+200
GLASS=3*(G**3+G**2+G)

def source_hashes():
    names=(Path(__file__),HERE/'amplitude_tradeoff.py',HERE/'native_signed_cone.py',HERE/'screen_step.py',
        ROOT/'risley_lattice/validated_arithmetic.py',ROOT/'risley_lattice/exact_prior.py',
        ROOT/'risley_lattice/fmodel.py',ROOT/'paper/RAY_TRANSFER_ELIMINATION.md',
        ROOT/'paper/OPTICAL_SHARED_CUT_2026_09_27.md',
        ROOT/'paper/UNIVERSAL_TRANSFER_GAIN_INDEPENDENT_AUDIT_2026_09_27.md',
        ROOT/'experiments/composed_optical_modulus_algebra_2026_09_27.py')
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in names}

@lru_cache(maxsize=8192)
def output_upper(z,bits=96):
    z=q(z)
    if not 0<=z<1:raise ValueError('Horizontal threshold in[0,1) required')
    ctx=DyadicContext(bits);I=ctx.interval
    air=I(z)/(1-I(z*z)).sqrt()
    glass=I(z)/(I(F(169,100))-I(z*z)).sqrt()
    return (I(SOURCE)+AIR*air+GLASS*glass).upper

def derive(record,*,grid=4096,bits=96):
    if type(grid) is not int or grid<2 or grid%2 or grid>65536:raise ValueError('Even bounded threshold grid')
    foundation=amplitude_foundation(record)
    y=tuple(tuple(map(q,row)) for row in record['positions']);eta=q(record['eta'])
    if len(y)!=record['n_samples'] or any(len(row)!=2 for row in y):raise ValueError('Record dimensions')
    ports=[];reference=[]
    for k,row in enumerate(y):
        for axis,observed in enumerate(row):
            for sign in (1,-1):
                lower=sign*observed-eta
                if lower<=SOURCE:continue
                # Largest eligible grid threshold up to1/2. This is a bounded
                # exact coefficient construction, not a parameter search.
                lo,hi=0,grid//2
                while lo<hi:
                    mid=(lo+hi+1)//2
                    if output_upper(F(mid,grid),bits)<lower:lo=mid
                    else:hi=mid-1
                z=F(lo,grid);upper=output_upper(z,bits)
                assert upper<lower
                ports.append(dict(sample=k,axis=axis,sign=sign,time=F(k,20),observed=observed,
                    threshold=z,record_reflected_lower=lower,proved_output_upper=upper,
                    exact_contradiction_gap=lower-upper,strict_necessary_relation='Z>threshold',
                    closed_outer_relation='Z>=threshold'))
                ref=output_upper(F(1,7),bits)
                if ref<lower:reference.append(dict(sample=k,axis=axis,sign=sign,threshold=F(1,7),gap=lower-ref))
    return dict(format='native_rotor_glass_amplitude_ports_v1',model='independent_axis',clock='ideal_k_over_20',
        canonical_record_sha256=digest(record),exact_eta=eta,n_samples=len(y),grid=grid,bits=bits,
        source_hashes=source_hashes(),foundation_certificate_binding=digest(foundation),
        original_prior=foundation['original_prior'],gain_upper=G,
        source_coefficient=SOURCE,air_coefficient=AIR,glass_coefficient=GLASS,
        ports=tuple(ports),one_seventh_ports=tuple(reference),
        projected_sine='sin(ax_i)*cos(2*pi*N_i*k/20+ay_i*pi/180) forX; sine of phase forY',
        Z='sign*sin(beta_axis)+sum sqrt(ng_i^2-1)*max(sign*projected_sine_i,0)',
        no_unknown_optical_state_variables=True,all18_native_parameters_free=True,
        zero_wedges_and_speed_collisions_retained=True,whole_time_interval_physicality_assumed=False,
        only_actual_sample_physicality_used=True,candidate_read=False,truth_read=False,
        global_recovery_proved=False)

def verify(record,certificate):
    try:
        return digest(derive(record,grid=certificate['grid'],bits=certificate['bits']))==digest(certificate)
    except (ValueError,TypeError,KeyError,ArithmeticError):return False

def select_ports(record,certificate,indices):
    """Replay before exposing per-port native cuts to a graph compiler."""
    if not verify(record,certificate):raise ValueError('Record/certificate/source mismatch')
    indices=tuple(indices)
    if len(set(indices))!=len(indices) or any(type(k) is not int or not 0<=k<record['n_samples'] for k in indices):raise ValueError('Bad selected indices')
    wanted=set(indices)
    return tuple(dict(p) for p in certificate['ports'] if p['sample'] in wanted)

def candidate_cut_intervals(theta,certificate):
    """Rigorous retention control only; candidate never enters derivation."""
    theta=tuple(map(q,theta))
    if len(theta)!=18 or any(not lo<=v<=hi for v,(lo,hi) in zip(theta,certificate['original_prior'])):raise ValueError('Candidate outside prior')
    ctx=DyadicContext(certificate['bits']);I=ctx.interval
    wedge=[ctx.sincos_turns(theta[3+i]/360)[0] for i in range(3)]
    beam=[ctx.sincos_turns(theta[14+a]/360)[0] for a in range(2)]
    glass=[I(theta[9+i]**2-1).sqrt() for i in range(3)]
    results=[]
    for port in certificate['ports']:
        k,axis,sign=port['sample'],port['axis'],port['sign']
        value=sign*beam[axis]
        for i in range(3):
            sn,cs=ctx.sincos_turns(theta[i]*F(k,20)+theta[6+i]/360)
            s=sign*wedge[i]*(cs if axis==0 else sn)
            positive=I(max(F(0),s.lower),max(F(0),s.upper))
            value+=glass[i]*positive
        results.append(dict(sample=k,axis=axis,sign=sign,threshold=port['threshold'],
            Z_interval=(value.lower,value.upper),strict_retention_proved=value.lower>port['threshold']))
    return tuple(results)
