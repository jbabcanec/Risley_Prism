"""Bounded growth audit of the explicitly conditional local certificate."""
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
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
if '--local-deps' in sys.argv:sys.path.insert(0,str(ROOT/'.codex-deps'))
import local_feasibility as local
import numpy as np
from risley_lattice.model import RG,NAMES


def worker(output):
    start=time.monotonic();discovery=ROOT/'experiments/global_recovery_2026_11_01/discovery'
    rp,cp=discovery/'record.json',discovery/'candidate.json'
    record=json.loads(rp.read_text());x=np.array(json.loads(cp.read_text())['result']['parameters'])
    y=np.array(record['positions']);eta=record['eta'];tau=F(1,1000)
    certifier=importlib.import_module('risley_lattice.certify_det2')
    before=certifier.forward_iv2
    try:
        certifier.forward_iv2=local.ideal_forward_iv2
        core=certifier._core2(x,y,np.ones(len(y),bool),time_limit=len(y)/20)
        core['grid']['clock']='ideal_k_over_20'
        core['grid']['timestamp_convention']='exact rational k/20 enclosed by decision_clock.rational_times'
        cert=certifier._certify_at2(core,eta,grow=True) if 'err' not in core else dict(ok=False,reason=core['err'])
    finally:certifier.forward_iv2=before
    radii=cert.get('r_x')
    if radii is None:radii=cert.get('r_close')
    rows=[]
    if radii is not None:
        for name,radius,span in zip(NAMES,radii,RG):
            native=F(float(radius))*F(float(span))
            rows.append(dict(name=name,scaled_radius=float(radius),native_radius_exact=str(native),
                native_radius_approx=float(native),contains_native_plus_minus_tau=native>=tau))
    contains=bool(len(rows)==18 and all(row['contains_native_plus_minus_tau'] for row in rows))
    source_paths=[Path(__file__),Path(local.__file__),ROOT/'risley_lattice/certify_det2.py',
                  ROOT/'risley_lattice/decision_clock.py',ROOT/'risley_lattice/fmodel.py',ROOT/'risley_lattice/ivx2.py']
    result=dict(clock='ideal_k_over_20',eta=str(F(eta)),exact_native_tolerance='1/1000',
        record_sha256=hashlib.sha256(rp.read_bytes()).hexdigest(),
        candidate_sha256=hashlib.sha256(cp.read_bytes()).hexdigest(),
        source_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths},
        truth_read=False,original_prior_changed=False,local_certificate=cert,
        coordinate_membership_radii=rows,contains_native_plus_minus_001_on_all18=contains,
        coordinates_not_covering_001=[row['name'] for row in rows if not row['contains_native_plus_minus_tau']],
        local_box_center=x,maximum_conditional_native_error_bound=float(max(cert['b'])) if cert.get('ok') else None,
        exact_local_box_definition='abs(theta_j-center_j)<=scaled_radius_j*RG_j for every j',
        global_recovery_proved=False,whole_local_branch_resolved=False,
        native_001_neighborhood_resolved=False,
        interpretation='Conditional on the displayed anisotropic local box. This does not establish accuracy throughout a native +/-0.001 neighborhood or the entire local branch.',
        seconds=time.monotonic()-start)
    output.write_text(json.dumps(local.plain(result),indent=2))
    print(json.dumps(dict(seconds=result['seconds'],contains_native_001_all18=contains,
        excluded_coordinates=result['coordinates_not_covering_001'],
        minimum_native_radius=min(row['native_radius_approx'] for row in rows) if rows else None,
        maximum_native_radius=max(row['native_radius_approx'] for row in rows) if rows else None)),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--worker',action='store_true');ap.add_argument('--local-deps',action='store_true')
    args=ap.parse_args();output=HERE/'local_feasibility_grown.json'
    if args.worker:worker(output)
    else:
        if output.exists():raise FileExistsError(output)
        command=[sys.executable,str(Path(__file__)),'--worker']+(['--local-deps'] if args.local_deps else [])
        try:
            completed=subprocess.run(command,capture_output=True,text=True,timeout=20,
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            print(completed.stdout);print(completed.stderr if completed.returncode else '',end='')
            if completed.returncode:raise RuntimeError('Local growth audit failed')
        except subprocess.TimeoutExpired:
            output.write_text(json.dumps(dict(status='timeout',wall_cap_seconds=20,
                native_001_neighborhood_resolved=False,whole_local_branch_resolved=False,
                global_recovery_proved=False,interpretation='No new mathematical result; previous narrow certificate unchanged'),indent=2))
            print('Local growth control timed out')
