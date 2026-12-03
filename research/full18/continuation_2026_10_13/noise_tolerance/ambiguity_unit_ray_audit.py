"""Independent 80-digit interval unit-ray audit of both ambiguity records.

No Q-scaled circuit, automatic differentiation, or NumPy interval arithmetic
is imported. Pure scalar mpmath.iv unit-ray Snell/traversal is used for all
400 coordinates of each candidate and the exact nominal record.
"""
from pathlib import Path
import hashlib
import json
import mpmath as mp
import numpy as np

ROOT=Path(__file__).resolve().parent
iv=mp.iv
iv.dps=80


def nominal():
    wedge=180/iv.pi*iv.atan2(iv.mpf(1),iv.sqrt(99))
    beam=180/iv.pi*iv.atan2(iv.mpf(1),iv.mpf(3))
    return ([iv.mpf(1)/20,iv.mpf(7)/20,iv.mpf(49)/20]+[wedge]*3+[iv.mpf(0)]*3+
            [iv.sqrt(iv.mpf(17)/8),iv.sqrt(iv.mpf(233)/125),iv.sqrt(iv.mpf(13)/5)]+
            [beam,iv.mpf(0),iv.mpf(1),iv.mpf(2),iv.mpf(3),iv.mpf(100)])


def forward(theta,sample):
    n=theta[9:12];b=theta[14:16];g,d=theta[16:18]
    degree=iv.pi/180
    slopes=[iv.tan(v*degree) for v in theta[12:14]]
    norm=iv.sqrt(1+sum(t*t for t in slopes))
    q=[t/norm for t in slopes]
    p=[b[a]+6*slopes[a] for a in range(2)]
    for j in range(3):
        phase=theta[j]*2*iv.pi*(iv.mpf(sample)/20)+theta[6+j]*degree
        w=iv.tan(theta[3+j]*degree)
        u=[w*iv.cos(phase),w*iv.sin(phase)]
        H=iv.sqrt(n[j]**2-q[0]**2-q[1]**2)
        P=H-sum(u[a]*q[a] for a in range(2))
        delta=P**2-(1+w**2)*(n[j]**2-1)
        assert delta.a>0 and P.a>0
        R=iv.sqrt(delta);c=(n[j]**2-1)/(P+R)
        Z=H-c;qn=[q[a]+u[a]*c for a in range(2)]
        A=3+sum(u[a]*p[a] for a in range(2))
        pe=[p[a]+q[a]*A/P for a in range(2)]
        B=(g if j<2 else d)-sum(u[a]*pe[a] for a in range(2))
        assert Z.a>0 and A.a>0 and B.a>0
        p=[pe[a]+qn[a]*B/Z for a in range(2)]
        q=qn
    return p


def run():
    certificate=ROOT/'ambiguity_certificate.json'
    claim=json.loads(certificate.read_text())
    z=np.load(ROOT/'ambiguity_optical_enclosures.npz')
    theta=[nominal()]+[[iv.mpf(r['numerator'])/r['denominator'] for r in p['theta_exact_dyadics']]
                       for p in claim['points']]
    eta=iv.mpf(claim['observation_allowance']['numerator'])/claim['observation_allowance']['denominator']
    checks=0;maximum=[iv.mpf(0),iv.mpf(0)]
    for k in range(200):
        values=[forward(t,k) for t in theta]
        for i,value in enumerate(values):
            lo=z['target_lower' if i==0 else f'point_{i-1}_value_lower']
            hi=z['target_upper' if i==0 else f'point_{i-1}_value_upper']
            for a in range(2):
                assert iv.mpf(float(lo[2*k+a]))<=value[a].a<=value[a].b<=iv.mpf(float(hi[2*k+a]))
                checks+=1
        for i in range(2):
            for a in range(2):
                r=abs(values[i+1][a]-values[0][a])
                assert r.b<eta.a
                if r.b>maximum[i].b:maximum[i]=r
    output={'status':'PASS','interval_precision_decimal_digits':80,'coordinate_containment_checks':checks,
            'direct_independent_nominal_compatibility_checks':800,
            'independent_residual_max_intervals':[str(v) for v in maximum],
            'circuit':'Unit incident ray and scalar mpmath.iv; independent of the Q-scaled outward NumPy implementation',
            'certificate_sha256':hashlib.sha256(certificate.read_bytes()).hexdigest(),
            'audit_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (ROOT/'ambiguity_unit_ray_audit.json').write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps(output,indent=2))


if __name__=='__main__':run()
