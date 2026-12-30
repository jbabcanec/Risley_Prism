"""Uniform box arithmetic and nonoptical AD controls, no optical records."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from risley_lattice.affine_validated_arithmetic import (ArithmeticDual,
    uniform_affine_arithmetic,_coercer,asin_degree_enclosure,uniform_native_output_error)
from risley_lattice.validated_arithmetic import DyadicContext
from risley_lattice.constructive_error_budget import serializable


def main():
    ctx=DyadicContext(160);coerce=_coercer(ctx)
    x=ArithmeticDual.parameter(F(3,2),0,2,coerce)
    y=ArithmeticDual.parameter(F(2,3),1,2,coerce)
    f=(x*x+3*y)/(x+2*y)
    exact=F(17,4)/F(17,6)
    dx=(3*F(17,6)-F(17,4))/F(17,6)**2
    dy=(3*F(17,6)-2*F(17,4))/F(17,6)**2
    assert f.v.lower<=exact<=f.v.upper
    assert all(v.lower<=truth<=v.upper for v,truth in zip(f.d,(dx,dy)))
    # The independent rational3-4-5 example has root13/6.
    z=ArithmeticDual.parameter(F(5,6),0,1,coerce)
    h=(z*z+4).sqrt()
    assert h.v.lower<=F(13,6)<=h.v.upper
    assert h.d[0].lower<=F(5,13)<=h.d[0].upper
    physical_path=ROOT/'experiments/results/quadratic_physical_2026_09_22/physical_jet_tolerance.json'
    p=json.loads(physical_path.read_text())['startup_boxes'][-1]['certificate']
    radii=tuple(map(F,p['radii']))
    proof=uniform_affine_arithmetic(p['center'],p['radii'],F(1,16),
        shape_step_radii=tuple(r/2 for r in radii),
        midpoint_phase_radian_step_radii=(F(1,1000),)*3,
        frequency_step_radii=(F(1,10000),)*3,bits=192)
    assert proof['maximum_uniform_affine_error']<F(1,10**8)
    for sine,degrees in ((F(0),F(0)),(F(1,2),F(30)),(-F(1,2),-F(30))):
        angle=asin_degree_enclosure(sine)
        assert angle.lower<=degrees<=angle.upper
        assert angle.width<F(1,10**20)
    residual_path=ROOT/'experiments/results/constructive_release_2026_09_22/residual.json'
    physical=json.loads(residual_path.read_text())['physical_hessian']
    output_rounding=uniform_native_output_error(physical)
    assert output_rounding['output_record_error_upper']<F(1,10**8)
    paths=[Path(__file__),physical_path,residual_path,ROOT/'risley_lattice/affine_validated_arithmetic.py',
           ROOT/'risley_lattice/validated_arithmetic.py']
    report=dict(scope='Uniform affine arithmetic proof and rational nonoptical AD controls',
                certificate=proof,native_output_certificate=output_rounding,
                nonoptical_AD_controls=5,inverse_sine_controls=3,optical_record_evaluations=0,
                physical_record_kernel_executed=False,
                hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    path=ROOT/'experiments/results/constructive_turbo_2026_09_22/affine_arithmetic.json'
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(serializable(report),indent=2)+'\n')
    print(json.dumps(dict(output=str(path),uniform_affine_error=float(proof['maximum_uniform_affine_error']),
        native_output_record_error=float(output_rounding['output_record_error_upper']),
        bits=192,optical_record_evaluations=0),indent=2))


if __name__=='__main__':main()
