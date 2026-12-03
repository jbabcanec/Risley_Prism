"""Adversarial controls for inherited interval and label conservation."""
from pathlib import Path
import json, hashlib
import verify_signed_amplitude_resume as gate
import numpy as np


def main():
    out=gate.BASE/'ibex/global_magnitude/signed_lower10_resume_controls.json'
    if out.exists(): raise FileExistsError(out)
    parent=gate.BASE/'ibex/global_magnitude/signed_second_lower10_full.remaining.bin'
    identity=gate.BASE/'ibex/global_magnitude/signed_lower10_resume_zero.remaining.bin'
    receipt=gate.BASE/'ibex/global_magnitude/signed_lower10_resume_zero.independent.json'
    r=json.loads(receipt.read_text())
    if (r['status']!='CERTIFIED_PARTIAL_GLOBAL_EXCLUSION' or
        r['predecessor_independent_certificate_sha256']!=gate.parent_gate.SCAN_SHA or
        r['counts']['bound_updates'] or r['counts']['removed_phase_cells'] or
        parent.read_bytes()!=identity.read_bytes()):
        raise ValueError('Zero-step continuation is not exact identity')
    states=np.fromfile(parent,dtype=gate.core.STATE_DTYPE)
    table=np.fromfile(gate.BASE/'algebra/directed_magnitude_tables_16000/sin16000_i64le.bin',dtype='<i8').reshape(16000,2)
    rows=np.fromfile(gate.BASE/'algebra/directed_magnitude_tables/rows_i64le.bin',dtype='<i8').reshape(-1,5)
    empty=np.zeros(0,dtype=gate.core.TRACE_DTYPE)
    args=(table,rows,0,0,(512,384,256),(0,10,10))
    gate.replay(states,empty,states.copy(),*args)
    rejected=[]
    def rejects(name,action):
        try: action()
        except (ValueError,IndexError): rejected.append(name); return
        raise AssertionError('Accepted invalid inherited cover: '+name)
    rejects('missing_unvisited_label',lambda:gate.replay(states,empty,states[:-1],*args))
    rejects('duplicate_retained_label',lambda:gate.replay(states,empty,np.r_[states,states[-1:]],*args))
    altered=states.copy(); altered['a0'][0]+=1
    rejects('unjustified_inherited_amplitude_cut',lambda:gate.replay(states,empty,altered,*args))
    false=np.zeros(1,dtype=gate.core.TRACE_DTYPE)
    false['key'][0]=states['key'][0];false['phase'][0]=states['phase'][0]
    false['kind'][0]=3
    rejects('event_outside_processed_prefix',lambda:gate.replay(states,false,states,*args))
    # Closed equality is not a strict contradiction; real endpoints are outward.
    b=np.array([[0,2],[0,2],[0,2]],dtype=np.int64)
    rejects('nonstrict_support_exclusion',lambda:gate.core.apply_event(b.copy(),(1,1,1),6,3,0,0))
    c=b.copy();gate.core.apply_event(c,(2,0,0),3,0,1,2)
    if c[0].tolist()!=[1,2]:raise AssertionError('Real amplitude lower endpoint rounded inward')
    d=b.copy();gate.core.apply_event(d,(-2,0,0),-1,0,0,1)
    if d[0].tolist()!=[0,1]:raise AssertionError('Real amplitude upper endpoint rounded inward')
    report=dict(status='PASS',identity_parent_labels=len(states),negative_controls=rejected,
        fractional_real_amplitude_outward_rounding_controls=2,
        zero_scan_receipt_sha256=gate.core.sha(receipt),checker_source_sha256=gate.core.sha(Path(gate.__file__)),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),global_recovery_proved=False)
    out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':main()
