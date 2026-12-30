"""Finite oblique readout bounds, with no optical observation evaluation."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
import json
import sys
import hashlib
import argparse
from fractions import Fraction as F
from math import comb
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from risley_lattice.constructive_coupling_release_box import oblique_readout_box,nuisance_frequency_box,phase_quadratic_box,_exact_readout,_csum
from risley_lattice.constructive_rotor_tolerances import LABELS,_QI,_cmul
from risley_lattice.physical_jet import CUBIC_POWERS
from risley_lattice.certify_physical_jet import certify_cubic_coefficient_box
from risley_lattice.ivx import madd,mmul,mdiv,msqrt,ihi,ilo


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--covariance',action='store_true',help='Use and independently recertify covariance proposal0')
    args=parser.parse_args()
    source=json.loads((ROOT/'experiments/results/quadratic_physical_2026_09_22/physical_jet_tolerance.json').read_text())
    box=source['startup_boxes'][-1]['certificate']
    covariance_source=ROOT/'experiments/results/constructive_release_2026_09_22/noise.json'
    if args.covariance:
        proposal=json.loads(covariance_source.read_text())['independently_recertified_whitened_proposals'][0]
        box=certify_cubic_coefficient_box(box['center'],box['radii'],
                                         left_inverse=proposal['left_inverse_binary'],epsilon=.0625)
    # Independent direct binomial Laurent expansion verifies all 40 basis
    # polynomials and both axis-to-complex conventions against C D^-1.
    H=_exact_readout(box['left_inverse_binary'],F(1,16))
    checks=0
    for axis in range(2):
        for j,power in enumerate(CUBIC_POWERS):
            expansion=[]
            for m in LABELS:
                value=F(1);negative=0
                for p,v in zip(power,m):
                    if abs(v)>p or (p-v)%2:value=F(0);break
                    count=(p-v)//2;value*=F(comb(p,count),2**p);negative+=count
                if axis:
                    phase=(1-sum(power)+2*negative)%4
                    real=value if phase==0 else -value if phase==2 else 0
                    imag=value if phase==1 else -value if phase==3 else 0
                else:real,imag=value,0
                expansion.append((_QI.make(real),_QI.make(imag)))
            for i in range(12):
                obtained=_csum(_cmul(a,b) for a,b in zip(H[i],expansion))[0]
                expected=F(float(box['left_inverse_binary'][i][axis*20+j]))/F(1,16)**sum(power)
                assert obtained.lo<=expected<=obtained.hi
                checks+=1
    readout=oblique_readout_box(box['center'],box['radii'],box['left_inverse_binary'],F(1,16))
    nuisance=nuisance_frequency_box(box['center'],box['radii'],F(1,16))
    phase=phase_quadratic_box(box['center'],box['radii'],box['left_inverse_binary'],F(1,16),readout,nuisance)
    # This comparison consumes a pre-existing uniform tail certificate. It
    # does not replace its source file or upgrade any old recovery claim.
    bridge=json.loads((ROOT/'experiments/results/constructive_tolerances_2026_09_22/bridge.json').read_text())
    shape=next(c for c in bridge['cases'] if c['box_label']=='broader' and c['epsilon']==.0625)
    assert shape['center']==box['center'] and shape['radii']==box['radii']
    tail=shape['tail'];r=np.array(box['radii'])
    sums=[]
    for axis in range(2):
        value=(0.,0.)
        for j in range(12):
            value=madd(*value,*mmul(tail['remainder_shape_derivative_abs_bound'][axis][j],0.,r[j],0.))
        sums.append(float(ihi(*value)))
    S=float(ihi(*madd(*mmul(sums[0],0.,sums[0],0.),*mmul(sums[1],0.,sums[1],0.))))
    S=float(ihi(*msqrt(S,0.)))
    normalized_gains=ihi(*mdiv(np.array(readout['weighted_point_noise_gain_upper']),0.,float(ilo(*msqrt(2.,0.))),0.))
    qrows=ihi(*madd(np.array(box['weighted_row_norms_upper']),0.,*mmul(normalized_gains,0.,S,0.)))
    Kf=ihi(*mmul(normalized_gains,0.,nuisance['complex_record_frequency_linear_coefficient_upper'],0.))
    Kff=ihi(*mmul(normalized_gains,0.,nuisance['complex_record_frequency_quadratic_coefficient_upper'],0.))
    rotor_sums=[]
    for axis in range(2):
        value=(0.,0.)
        for element in tail['remainder_rotor_derivative_abs_bound'][axis]:value=madd(*value,element,0.)
        rotor_sums.append(float(ihi(*value)))
    rotor_norm=float(ihi(*msqrt(ihi(*madd(*mmul(rotor_sums[0],0.,rotor_sums[0],0.),
                                         *mmul(rotor_sums[1],0.,rotor_sums[1],0.))),0.)))
    Ktail=ihi(*mmul(normalized_gains,0.,rotor_norm,0.))
    paths=[ROOT/'experiments/results/quadratic_physical_2026_09_22/physical_jet_tolerance.json',
           ROOT/'experiments/results/constructive_tolerances_2026_09_22/bridge.json',
           ROOT/'risley_lattice/constructive_coupling_release_box.py']
    if args.covariance:paths.append(covariance_source)
    result=dict(readout=readout,nuisance=nuisance,phase=phase,
                preconditioner='independently recertified covariance proposal0' if args.covariance else 'original broad-box preconditioner',
                left_inverse_binary=box['left_inverse_binary'],
                coefficient_map_contraction_upper=box['weighted_contraction_upper'],
                coefficient_map_weighted_row_norms_upper=box['weighted_row_norms_upper'],
                coefficient_map_independently_recertified_in_this_run=bool(args.covariance),
                fixed_estimated_rotor_shape_contraction_rows=qrows.tolist(),
                fixed_estimated_rotor_shape_contraction_upper=float(max(qrows)),
                shape_frequency_linear_coefficients=Kf.tolist(),
                shape_frequency_quadratic_coefficients=Kff.tolist(),
                shape_tail_rotor_coefficients=Ktail.tolist(),
                complete_shape_mismatch_formula='K_frequency*f + K_frequency2*f^2 + K_phase*p^2 + K_tail*(p+40*f)',
                frequency_error_is_componentwise_hz=True,phase_error_is_midpoint_radians=True,
                complex_tail_shape_weighted_lipschitz=S,complex_tail_rotor_lipschitz=rotor_norm,
                initializer_and_rotor_update_bounds_still_required=True,
                independent_exact_basis_reproduction_checks=checks,
                source_sha256={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest()
                               for path in paths},
                optical_record_evaluations=0,full18_recovery_certified=False)
    assert readout['augmented_design_singular_min_lower']>.9
    assert max(qrows)<1
    assert nuisance['complex_record_frequency_linear_coefficient_upper']<.0011
    filename='coupling_release_covariance_box.json' if args.covariance else 'coupling_release_box.json'
    target=ROOT/'experiments/results/constructive_tolerances_2026_09_22'/filename
    target.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(q=float(max(qrows)),frequency_linear=float(max(Kf)),
                         frequency_quadratic=float(max(Kff)),
                         phase_quadratic=phase['maximum_weighted_phase_quadratic_coefficient'],
                         optical_tail_rotor=float(max(Ktail)),
                         weighted_noise=readout['maximum_weighted_point_noise_gain_upper'],
                         augmented_singular_min=readout['augmented_design_singular_min_lower'],
                         phase_cells=readout['phase_cells'],report=str(target)),indent=2))


if __name__=='__main__':main()
