"""Sharper native phase/glass/wedge coupling from the full-prior t0 Y envelope."""
from fractions import Fraction as F
from pathlib import Path
import hashlib,json
from zero_time_beam_bound import HERE,ROOT,derive as beam_proof,verify as verify_beam,GAIN_CAPS,plain,digest,q
from risley_lattice.validated_arithmetic import DyadicContext

def sources():
    names=(Path(__file__),HERE/'zero_time_beam_bound.py',HERE/'native_signed_cone.py',
        ROOT/'risley_lattice/validated_arithmetic.py',ROOT/'risley_lattice/exact_prior.py',
        ROOT/'risley_lattice/fmodel.py',ROOT/'paper/RAY_TRANSFER_ELIMINATION.md',
        ROOT/'paper/OPTICAL_SHARED_CUT_2026_09_27.md')
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in names}

def derive(record):
    parent=beam_proof(record);envelope=parent['prior_Y_envelope'];ctx=DyadicContext(envelope['bits']);I=ctx.interval
    g1,g2,g3=GAIN_CAPS;K=g1*g2*g3;z=F(9,50)
    air=6*K+15*(g3*g2+g3)+200;glass=3*(K+g3*g2+g3)
    upper=(I(5*K)+air*I(z)/(1-I(z*z)).sqrt()+glass*I(z)/I(F(169,100)-z*z).sqrt()).upper
    gap=parent['actual_output_lower']-upper
    if gap<=0:raise ValueError('Sharper t0 amplitude threshold not justified')
    return dict(format='native_t0_sharp_rotor_glass_amplitude_v1',model='independent_axis',clock='ideal_k_over_20',
        record_binding=digest(record),sample=0,axis=1,sign=1,source_hashes=sources(),
        prior_envelope_proof_binding=digest(parent),original_prior=parent['original_prior'],
        stage_exit_root_lowers=tuple(s['exit_root_lower'] for s in envelope['stages']),
        stage_normal_gap_caps=tuple(s['normal_gap_upper'] for s in envelope['stages']),
        variable_glass_coefficient='delta_i(n)=(n^2-1)/(sqrt(n^2-1+e_i^2)+e_i)',
        projected_sine='sin(ax_i)*sin(ay_i) at t=0',
        Z='sin(beam_y)+sum delta_i(ng_i)*max(projected_sine_i,0)',
        threshold=z,strict_necessary_relation='Z>9/50',closed_outer_relation='Z>=9/50',
        per_stage_gain_caps=GAIN_CAPS,source_coefficient=5*K,air_coefficient=air,glass_coefficient=glass,
        hypothetical_output_upper=upper,actual_output_lower=parent['actual_output_lower'],exact_gap=gap,
        all18_native_parameters_free=True,no_optical_state_unknowns=True,
        only_zero_time=True,candidate_read=False,truth_read=False,global_recovery_proved=False)

def verify(record,certificate):
    try:return digest(derive(record))==digest(certificate)
    except (ValueError,TypeError,KeyError,ArithmeticError):return False

def point_retention(theta,certificate):
    theta=tuple(map(q,theta));ctx=DyadicContext(128);I=ctx.interval
    if len(theta)!=18 or any(not q(lo)<=v<=q(hi) for v,(lo,hi) in zip(theta,certificate['original_prior'])):raise ValueError('Native point outside original prior')
    value=ctx.sincos_turns(theta[15]/360)[0]
    for j,e in enumerate(certificate['stage_exit_root_lowers']):
        e=q(e);kappa=theta[9+j]**2-1
        coefficient=I(kappa)/(I(kappa+e*e).sqrt()+e)
        sine=ctx.sincos_turns(theta[3+j]/360)[0]*ctx.sincos_turns(theta[6+j]/360)[0]
        value+=coefficient*I(max(F(0),sine.lower),max(F(0),sine.upper))
    return dict(interval=(value.lower,value.upper),threshold=q(certificate['threshold']),
        retained_strictly=value.lower>q(certificate['threshold']))

def main():
    discovery=ROOT/'experiments/global_recovery_2026_11_01/discovery'
    raw=(discovery/'record.json').read_bytes();record=json.loads(raw)
    proof=derive(record);assert verify(record,proof) and verify(record,plain(proof))
    candidate_path=discovery/'candidate.json'
    theta=json.loads(candidate_path.read_text())['result']['parameters']
    control=point_retention(theta,proof);assert control['retained_strictly']
    report=dict(record_sha256=hashlib.sha256(raw).hexdigest(),certificate=proof,
        exact_and_serialized_replay_passed=True,candidate_interval_control=control,
        candidate_used_only_for_retention=True,candidate_sha256=hashlib.sha256(candidate_path.read_bytes()).hexdigest())
    output=HERE/'zero_time_rotor_certificate.json'
    if output.exists():raise FileExistsError(output)
    output.write_text(json.dumps(plain(report),indent=2)+'\n')
    print(json.dumps(dict(threshold=str(proof['threshold']),output_upper=float(proof['hypothetical_output_upper']),
        gap=float(proof['exact_gap']),retained=control['retained_strictly'],candidate_slack=float(control['interval'][0]-proof['threshold']))))

if __name__=='__main__':main()
