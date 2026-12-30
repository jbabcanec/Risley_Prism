"""Exact native realization of the high first-partial numerical diagnostic.

This is a feasible lower witness for the supremum, not an upper bound and
not a reconstruction of the observation record. At t=0, phases0 make the
X projected faces sin(ax); the Y faces and Y beam are zero and physical.
"""
from fractions import Fraction as F
from pathlib import Path
import hashlib,json,math
from check_later_partial_upper_v2 import differentiated_forward
from native_direction_caps import ROOT,HERE,plain
from risley_lattice.exact_prior import export_prior
from risley_lattice.validated_arithmetic import DyadicContext


def main():
    diagnostic_path=HERE/'first_upper_complete_tree_diagnostic.json';diagnostic=json.loads(diagnostic_path.read_text())
    proposed=diagnostic['largest_found']['native_optical_point'];beam=F(math.degrees(math.asin(proposed[0])))-F(1,10**6)
    vector=(F(1,2),F(1),F(3,2),F(18),F(-18),F(-18),F(0),F(0),F(0),F(1.8),F(1.8),F(1.8),F(200),F(15),beam,F(0),F(-5),F(0))
    prior=tuple(tuple(F(*v) for v in r['native_interval']) for r in export_prior()['coordinates'])
    assert len(vector)==18 and all(a<=x<=b for x,(a,b) in zip(vector,prior))
    record_path=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json';record=json.loads(record_path.read_text())
    radius=max(abs(F(row[0])) for row in record['positions'])+F(record['eta']);checks=[]
    for bits in (128,192):
        ctx=DyadicContext(bits);I=ctx.interval;x=ctx.sincos_turns(beam/360)[0]
        faces=[ctx.sincos_turns(v/360)[0] for v in vector[3:6]];indices=[I(v) for v in vector[9:12]]
        geometry=(vector[16],vector[13],vector[12])
        output=differentiated_forward(x,faces,indices,geometry,0)
        assert -radius<output.x.lower<=output.x.upper<radius and output.d.lower>415 and output.d.upper<416
        flat=differentiated_forward(I(0),[I(0)]*3,indices,(F(0),F(15),F(200)),0)
        assert flat.x.lower<=0<=flat.x.upper
        checks.append(dict(bits=bits,X_output_interval=(output.x.lower,output.x.upper),
            first_projected_face_partial_interval=(output.d.lower,output.d.upper),
            output_strip_upper_gap=radius-output.x.upper,Y_output_interval=(flat.x.lower,flat.x.upper)))
    result=dict(status='EXACT_NATIVE_SCALAR_HIGH_PARTIAL_WITNESS',native_vector=vector,original_native_prior=prior,
        ideal_sample_index=0,output_strip_abs_upper=radius,checks=checks,
        first_partial_greater_than415_proved=True,first_partial_greater_than512_proved=False,
        uniform_512_or768_upper_bound_proved=False,observation_record_compatibility_claimed=False,
        candidate_or_truth_read=False,global_recovery_proved=False,
        diagnostic_sha256=hashlib.sha256(diagnostic_path.read_bytes()).hexdigest(),record_sha256=hashlib.sha256(record_path.read_bytes()).hexdigest(),
        source_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),HERE/'check_later_partial_upper_v2.py',ROOT/'risley_lattice/validated_arithmetic.py',ROOT/'risley_lattice/exact_prior.py')})
    out=HERE/'first_upper_native_high_point.json'
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(plain(result),indent=2)+'\n')
    print(json.dumps(dict(beam_degrees=float(beam),derivative=[float(x) for x in checks[-1]['first_projected_face_partial_interval']],
        X_output=[float(x) for x in checks[-1]['X_output_interval']],strip_gap=float(checks[-1]['output_strip_upper_gap']),status=result['status'])),flush=True)


if __name__=='__main__':main()
