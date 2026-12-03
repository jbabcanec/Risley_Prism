"""Numerical diagnostics only: inspect pending lower10 cells, never certify."""
from pathlib import Path
from fractions import Fraction as F
import json,itertools,hashlib
import numpy as np


def main():
    here=Path(__file__).resolve().parent;source=here/'first_partial_lower10_scaled_03.json'
    output=here/'first_partial_lower10_pending_diagnostic.json'
    if output.exists():raise FileExistsError(output)
    proof=json.loads(source.read_text());R=float(F(proof['output_strip_abs_upper']))
    pending=proof['pending'];ids=np.unique(np.linspace(0,len(pending)-1,min(10000,len(pending)),dtype=int))
    z=np.asarray([[float((F(a)+F(b))/2) for a,b in pending[i]['cell']] for i in ids])
    n=z[:,4:];x=z[:,0];incoming=z[:,:3];u=z[:,1:4]
    B=np.sqrt(n*n-incoming*incoming);v=np.sqrt(1-u*u)
    norm=np.sqrt((u-incoming)**2+(B-v)**2);s=(u-incoming)/norm;c=(B-v)/norm
    E=c*v-s*u
    ok=(np.abs(x)<=np.sin(np.deg2rad(25)))&np.all(np.abs(s)<=np.sin(np.deg2rad(18)),axis=1)&np.all(E>0,axis=1)
    z=z[ok];s=s[ok];n=n[ok];best=None;qualified=0
    for source_pos,gap,screen in itertools.product((-5.,0.,5.),(2.,15.),(50.,200.)):
        x=z[:,0].astype(complex);pos=source_pos+6*x/np.sqrt(1-x*x)
        for j in range(3):
            face=s[:,j].astype(complex)+(1e-20j if j==0 else 0);normal=np.sqrt(1-face*face)
            B=np.sqrt(n[:,j]*n[:,j]-x*x);q=normal*x+face*B;D=normal*B-face*x;E=np.sqrt(1-q*q)
            u=normal*q-face*E;v=face*q+normal*E
            pos=B*E/(v*D)*(pos+3*x/B)+(screen if j==2 else gap)*u/v;x=u
        valid=np.abs(pos.real)<R;qualified+=int(valid.sum())
        if not np.any(valid):continue
        derivative=pos.imag/1e-20;at=np.flatnonzero(valid)[np.argmin(derivative[valid])]
        if best is None or derivative[at]<best['numerical_partial']:
            best=dict(numerical_partial=float(derivative[at]),output=float(pos[at].real),air_point=z[at].tolist(),
                      projected_faces=s[at].tolist(),geometry=[source_pos,gap,screen])
    report=dict(schema='pending_first_lower10_numerical_diagnostic.v1',sampled_cells=len(ids),physical_centers=len(z),
        qualified_point_geometry_combinations=qualified,smallest_found=best,rigorous_bound_claimed=False,
        global_recovery_proved=False,source_checkpoint_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':main()
