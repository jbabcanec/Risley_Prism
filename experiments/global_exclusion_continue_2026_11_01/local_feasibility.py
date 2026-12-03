"""Bounded local noise/accuracy control on the frozen actual record.

No global conclusion is drawn. The production certificate/model files are
unmodified. This isolated process supplies det2 with the same second-order
interval trace on enclosed exact rational times, for BOTH point and box runs.
"""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='1'
import argparse
from fractions import Fraction as F
import hashlib
import importlib
import json
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
if '--local-deps' in sys.argv:sys.path.insert(0,str(ROOT/'.codex-deps'))
import numpy as np
import scipy
from risley_lattice.decision_clock import rational_times,forward_point_ideal,assess_point_ideal
from risley_lattice.fmodel import _c,_DEG,_TWO_PI,_trace_axis
from risley_lattice.ivx2 import IvDual2,unpack
from risley_lattice.model import RG,N_PAR
from risley_lattice.precision import smooth_jacobian
from risley_lattice.ambiguity_search import find_actual_ambiguity


def plain(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,dict):return {k:plain(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [plain(v) for v in value]
    return value


def ideal_forward_iv2(theta,radii,n_points=200,time_limit=10.,smask=None):
    if time_limit!=n_points/20:raise ValueError('Only ideal 20Hz clock supported')
    theta=np.asarray(theta,float);radii=np.asarray(radii,float);K=N_PAR
    bad=~np.asarray(smask,bool) if smask is not None else np.zeros(n_points,bool)
    tm,tr=rational_times(n_points)
    tc=IvDual2.const(tm,K,tr)
    pv=[IvDual2.param(theta[k],radii[k],k,K) for k in range(K)]
    deg=_c(_DEG,K,exact=False,cls=IvDual2);twopi=_c(_TWO_PI,K,exact=False,cls=IvDual2)
    cs=[];sn=[]
    for j in range(3):
        angle=(pv[j]*twopi)*tc+pv[6+j]*deg
        tx=(pv[3+j]*deg).tan()
        cs.append(angle.cos()*tx);sn.append(angle.sin()*tx)
    margins={'tir':np.inf,'fwd':np.inf,'graze':np.inf}
    px=_trace_axis(K,tm,cs,sn,pv[9:12],pv[13],pv[12],pv[14],pv[16],margins,bad,cls=IvDual2)
    py=_trace_axis(K,tm,sn,cs,pv[9:12],pv[13],pv[12],pv[15],pv[17],margins,bad,cls=IvDual2)
    m=2*n_points
    fm,fr=np.empty(m),np.empty(m);jm,jr=np.empty((m,K)),np.empty((m,K))
    hm,hr=np.empty((m,K,K)),np.empty((m,K,K))
    for s,p in ((slice(0,None,2),px),(slice(1,None,2),py)):
        fm[s],fr[s],jm[s],jr[s]=p.vm,p.vr,p.gm.T,p.gr.T
        hm[s]=np.moveaxis(unpack(p.hm,K),2,0);hr[s]=np.moveaxis(unpack(p.hr,K),2,0)
    return fm,fr,jm,jr,hm,hr,margins


def work(output):
    start=time.monotonic();discovery=ROOT/'experiments/global_recovery_2026_11_01/discovery'
    rp=discovery/'record.json';cp=discovery/'candidate.json'
    record=json.loads(rp.read_text());x=np.array(json.loads(cp.read_text())['result']['parameters'])
    y=np.array(record['positions']);eta=record['eta'];tau=F(1,1000)
    module=importlib.import_module('risley_lattice.certify_det2')
    files=[Path(__file__)]+[ROOT/'risley_lattice'/f'{n}.py' for n in
        ('certify_det2','decision_clock','fmodel','ivx2','ivx','ambiguity_search','precision')]
    report=dict(record_sha256=hashlib.sha256(rp.read_bytes()).hexdigest(),
        candidate_sha256=hashlib.sha256(cp.read_bytes()).hexdigest(),
        source_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        clock='ideal_k_over_20',eta=str(F(eta)),exact_native_tolerance='1/1000',truth_read=False,
        global_recovery_proved=False,original_prior_changed=False,
        runtime=dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__),
        point_check=assess_point_ideal(x,y,eta=eta))
    J=smooth_jacobian(x,len(y),len(y)/20)
    singular=np.linalg.svd(J*.001,compute_uv=False)
    report['linearized_diagnostics']=dict(singular_values_for_native_tau_scaled_jacobian=singular,
        eta_times_pseudoinverse_row_l1=eta*np.sum(abs(np.linalg.pinv(J)),axis=1),
        scope='Numerical local sensitivity only; not uncertainty bounds')
    # Smoke-check the replacement's point values against independently invoked
    # first-order ideal-clock enclosures before the certificate uses it.
    f2,r2,*_=ideal_forward_iv2(x,np.zeros(18),len(y),len(y)/20)
    f1,r1,_=forward_point_ideal(x,len(y))
    assert np.all(abs(f1-f2)<=r1+r2)
    report['ideal_second_order_value_enclosures_overlap_point_enclosures']=True
    original=module.forward_iv2
    try:
        module.forward_iv2=ideal_forward_iv2
        core=module._core2(x,y,np.ones(len(y),bool),time_limit=len(y)/20)
        core['grid']['clock']='ideal_k_over_20'
        core['grid']['timestamp_convention']='exact rational k/20 enclosed by decision_clock.rational_times'
        cert=module._certify_at2(core,eta,grow=False) if 'err' not in core else dict(ok=False,reason=core['err'])
    finally:
        module.forward_iv2=original
    report['local_certificate']=cert
    passed=bool(cert.get('ok') and all(F(float(b))<=tau for b in cert['b']))
    report['local_exact_target_met']=passed
    if cert.get('ok'):
        radius=cert.get('r_x',cert['r_close'])
        report['local_membership_condition']=dict(center=x,scaled_radii=radius,native_scale=RG,
            exact_definition='For every j, abs(theta_j-center_j)<=scaled_radii_j*native_scale_j',
            scope='Conditional on membership in this displayed local box; full-prior exterior remains unresolved')
        report['maximum_native_bound']=float(max(cert['b']))
    report['seconds_before_optional_ambiguity']=time.monotonic()-start
    output.write_text(json.dumps(plain(report),indent=2))
    if not passed and time.monotonic()-start<20:
        ambiguity=find_actual_ambiguity(x,y,eta=eta,tolerance=.001,clock='ideal_k_over_20',
            max_seconds=min(6.,25-(time.monotonic()-start)),max_directions=3,max_nfev=80)
        report['ambiguity_search']=ambiguity
    report['seconds']=time.monotonic()-start
    report['interpretation']='Local noise/accuracy condition verified; global exterior exclusion still required' if passed else 'Local control unresolved; no impossibility inferred'
    output.write_text(json.dumps(plain(report),indent=2))
    print(json.dumps(dict(local_exact_target_met=passed,max_native_bound=report.get('maximum_native_bound'),
        seconds=report['seconds'])),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--worker',action='store_true');ap.add_argument('--local-deps',action='store_true')
    args=ap.parse_args();output=HERE/'local_feasibility.json'
    if args.worker:work(output)
    else:
        if output.exists():raise FileExistsError(output)
        cmd=[sys.executable,str(Path(__file__)),'--worker']+(['--local-deps'] if args.local_deps else [])
        start=time.monotonic()
        try:
            run=subprocess.run(cmd,capture_output=True,text=True,timeout=30,
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            print(run.stdout);print(run.stderr if run.returncode else '',end='')
            if run.returncode:raise RuntimeError('Local control failed')
        except subprocess.TimeoutExpired:
            report=json.loads(output.read_text()) if output.exists() else {}
            report.update(process_status='timeout',wall_cap_seconds=30,global_recovery_proved=False,
                local_exact_target_met=report.get('local_exact_target_met',False),
                interpretation='Only completed checks retained; timeout supplies no mathematical inference')
            output.write_text(json.dumps(report,indent=2));print('Local control timed out')
