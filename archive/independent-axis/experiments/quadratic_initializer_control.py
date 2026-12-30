"""Exact readout and polynomial-grid controls; no optical inverse experiment.

The grid fixture is explicitly a degree-three polynomial, not a regenerated
optical observation. The spectral minor is a rational-circle algebra control.
Neither test demonstrates full18 recovery on the exact optical forward map.
"""
import os
for _key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[_key] = '1'

from fractions import Fraction as F
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
import sympy as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from risley_lattice.quadratic_init import (
    INDEX, POWERS, QuadraticSeedError, fit_native_jets,
    normal_quadratic_readout, propose_quadratic_seeds,
)


def exact_jet(amplitude, glass, d, g, p):
    c = [n-1 for n in glass]
    B = [a*ci for a,ci in zip(amplitude,c)]
    lever = [d+2*g+3/glass[1]+3/glass[2],d+g+3/glass[2],d]
    return ([B[i]*lever[i] for i in range(3)],
            [-p*amplitude[i]**2*c[i] for i in range(3)],
            [-p*B[i]*B[j]/glass[j] for i,j in ((0,1),(0,2),(1,2))])


def exact_readout_control():
    a = [F(1,10),F(-3,25),F(3,20)]
    n = [F(7,5),F(3,2),F(17,10)]
    d,g,p = F(100),F(8),F(2)
    linear,diag,mixed = exact_jet(a,n,d,g,p)
    q12,q13,q23 = mixed
    rho = q12*q23/(q13*diag[1])
    assert 1/(1-rho) == n[1]
    assert 1+q12*q12*n[1]**2/(diag[0]*diag[1]*(n[1]-1)) == n[0]
    R = diag[1]*diag[2]*(n[1]-1)/(q23*q23)
    assert n[2]**2-R*n[2]+R == 0
    assert 1 < n[2] < 2 < R-n[2]
    b = [-q/p for q in diag]
    assert all(b[i]/(n[i]-1) == a[i]*a[i] for i in range(3))
    lever = [linear[i]/(a[i]*(n[i]-1)) for i in range(3)]
    assert lever[2] == d and lever[1]-d-3/n[2] == g
    assert lever[0]-2*lever[1]+lever[2] == 3/n[1]-3/n[2]
    errors=[]
    for source in (F(2),F(-3)):
        l,q,m = exact_jet(a,n,d,g,source)
        result=normal_quadratic_readout(source,l,q,m)
        actual=np.r_[result['wedge_sines'],result['glass'],result['d'],result['gap']]
        expected=np.array([*a,*n,d,g],float)
        errors.append(float(np.max(np.abs(actual-expected))))
        assert errors[-1] < 2e-10
    refused=[]
    for source,diagonal in ((0,diag),(p,[0,diag[1],diag[2]]),(p,[-diag[0],diag[1],diag[2]])):
        try:
            normal_quadratic_readout(source,linear,diagonal,mixed)
        except QuadraticSeedError:
            refused.append(True)
        else:
            raise AssertionError('Invalid quadratic chart was accepted')
    return dict(exact_identities='PASS',floating_readout_max_error=max(errors),
                negative_controls=len(refused))


def polynomial_grid_control():
    a=[F(1,10),F(-3,25),F(3,20)]
    n=[F(7,5),F(3,2),F(17,10)]
    d,g=F(100),F(8)
    speed=np.array([1.21,-.73,.37])
    phase=np.array([3.,-8.,11.])
    angle=2*np.pi*np.arange(200)[:,None]*.05*speed+np.deg2rad(phase)
    coefficient_truth=[]
    y=np.empty((200,2))
    for axis,states in enumerate((np.cos(angle),np.sin(angle))):
        p=(F(2),F(-3))[axis]
        l,q,m=exact_jet(a,n,d,g,p)
        coeff=np.zeros(len(POWERS)); coeff[INDEX[(0,0,0)]]=float(p)
        for i in range(3):
            power=[0,0,0];power[i]=1;coeff[INDEX[tuple(power)]]=float(l[i])
            power[i]=2;coeff[INDEX[tuple(power)]]=float(q[i])
        for value,(i,j) in zip(m,((0,1),(0,2),(1,2))):
            power=[0,0,0];power[i]=power[j]=1;coeff[INDEX[tuple(power)]]=float(value)
        # Deliberate polynomial nuisance, not an asserted optical cubic term.
        coeff[INDEX[(3,0,0)]]=.01*(axis+1)
        coefficient_truth.append(coeff)
        design=np.column_stack([np.prod(states**power,axis=1) for power in POWERS])
        y[:,axis]=design@coeff
    fitted,diagnostics=fit_native_jets(y,speed,phase)
    coefficient_error=float(np.max(np.abs(fitted-np.array(coefficient_truth))))
    assert coefficient_error < 2e-10
    # Input spectral phase for a negative signed wedge includes 180 degrees.
    observed_phase=phase.copy();observed_phase[1]+=180
    proposals,meta=propose_quadratic_seeds(y,speed,observed_phase)
    truth=np.r_[speed,np.rad2deg(np.arcsin(np.array(a,float))),phase,np.array(n,float),
                float(d),float(g),0.,0.,2.,-3.]
    matched=[p for p in proposals if p['order']==[0,1,2]]
    assert len(matched)==2
    parameter_error=max(float(np.max(np.abs(p['parameters']-truth))) for p in matched)
    assert parameter_error < 2e-7
    try:
        fit_native_jets(y,[1.,1.,1.],[0.,0.,0.])
    except QuadraticSeedError:
        collision_refused=True
    else:
        raise AssertionError('Rank-deficient rotor design was accepted')
    assert meta['accuracy_certified'] is False and meta['physical_validity_checked'] is False
    return dict(scope='exact polynomial-grid fixture, not optical observations',
                samples=200,seconds=10,coefficient_error=coefficient_error,
                matching_order_proposal_error=parameter_error,
                proposals=len(proposals),projection=diagnostics,
                collision_rank_negative_control=collision_refused)


def det_mod(matrix,prime):
    a=[row[:] for row in matrix];det=1
    for col in range(len(a)):
        pivot=next((r for r in range(col,len(a)) if a[r][col]%prime),None)
        if pivot is None:return 0
        if pivot!=col:a[col],a[pivot]=a[pivot],a[col];det=-det
        value=a[col][col]%prime;det=det*value%prime;inv=pow(value,-1,prime)
        for row in range(col+1,len(a)):
            scale=a[row][col]*inv%prime
            for j in range(col,len(a)):
                a[row][j]=(a[row][j]-scale*a[col][j])%prime
    return det%prime


def confluent_spectral_control():
    # Rational unit-circle steps, all with |speed|<10/3 Hz at dt=1/20.
    # Complex i is mapped into a prime field only for the exact minor check.
    prime=1_000_000_009
    assert sp.isprime(prime)
    imag=int(sp.sqrt_mod(-1,prime))
    assert imag*imag%prime==prime-1
    circles=[(3,4,5),(12,-5,13),(15,8,17)]
    assert all(x*x+y*y==den*den for x,y,den in circles)
    lam=[(x+y*imag)*pow(den,-1,prime)%prime for x,y,den in circles]
    labels=[k for k in product(range(-3,4),repeat=3) if sum(abs(x) for x in k)<=3]
    assert len(labels)==63
    nodes=[]
    for k in labels:
        value=1
        for base,power in zip(lam,k):value=value*pow(base,power,prime)%prime
        nodes.append(value)
    assert len(set(nodes))==63
    matrix=[[pow(node,t,prime) for node in nodes]+[t*pow(base,t,prime)%prime for base in lam]
            for t in range(66)]
    determinant=det_mod(matrix,prime)
    assert determinant!=0
    # Another exact witness is orthogonal on the original 200-point grid.
    # Frequencies=(24,7,2)/10 Hz give DFT bins dot(label,(24,7,2)).
    # Distinct bins modulo200 imply V^*V=200I by the geometric-series identity.
    dft_bins=[24*k[0]+7*k[1]+2*k[2] for k in labels]
    assert len(set(b%200 for b in dft_bins))==63
    return dict(scope='rational-circle cubic spectral dictionary plus frequency tangents',
                circle_steps=circles,prime=prime,imaginary_unit_mod_prime=imag,
                ordinary_columns=63,confluent_columns=3,samples_used=66,
                selected_minor_determinant_mod_prime=determinant,
                exact_nonalias_and_rank='PASS',
                orthogonal_witness=dict(speeds_hz=[2.4,.7,.2],samples=200,
                                        distinct_dft_bins=63,gram='200 times identity'))


def main():
    result=dict(scope='symbolic/algebraic and polynomial controls only; no optical recovery',
                readout=exact_readout_control(),polynomial_grid=polynomial_grid_control(),
                spectral=confluent_spectral_control())
    path=ROOT/'experiments/results/quadratic_physical_2026_09_22/initializer.json'
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
