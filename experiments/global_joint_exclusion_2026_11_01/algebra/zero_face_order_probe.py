"""Observation-only diagnostic of comparable zero-face reference outputs.

No exclusions are emitted here. Witness indices identify where all projected
faces have one rigorous sign throughout a retained speed/phase/wedge cell.
"""
from pathlib import Path
import os,sys,json,time,hashlib
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];BASE=HERE.parent
sys.path[:0]=[str(ROOT),str(ROOT/'.codex-deps'),str(BASE/'cover')]
import numpy as np
import verify_magnitude_phase_eighths as phase


def main():
    start=time.perf_counter();parent=BASE/'ibex/global_magnitude/phase_eighth_full.remaining.bin'
    record_path=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json';record=json.loads(record_path.read_text())
    optical_path=HERE/'directed_magnitude_v3_proved/optical_certificate.json';optical=json.loads(optical_path.read_text())
    table_path=HERE/'directed_magnitude_tables_16000/sin16000_i64le.bin';table=np.fromfile(table_path,dtype='<i8').reshape(16000,2)
    labels=np.fromfile(parent,dtype=np.dtype([('key','<u8'),('phase','<u4')],align=False));coordinates=phase.prior.coordinates(labels['key'])
    observations=np.array(record['positions']);eta=record['eta'];N=len(labels)
    lower=np.full((N,2),-np.inf);upper=np.full((N,2),np.inf);lk=np.full((N,2),-1,dtype=np.int16);uk=lk.copy()
    for axis_info in optical['qualified_samples_by_axis']:
        axis=axis_info['axis']
        for k in axis_info['qualified_samples']:
            all_negative=np.ones(N,dtype=bool);all_positive=np.ones(N,dtype=bool)
            for j,index in enumerate(coordinates):
                n=(index%2800).astype(np.int64)-1400;p=((labels['phase']>>(3*j))&7).astype(np.int64)
                a=2*k*n-800+200*p+(4000 if axis==0 else 0);b=2*k*(n+1)-600+200*p+(4000 if axis==0 else 0)
                lo,hi=phase.prior.sine(table,a,b);positive=index>=2800
                face_lo=np.where(positive,lo,-hi);face_hi=np.where(positive,hi,-lo)
                all_negative&=face_hi<=0;all_positive&=face_lo>=0
            lo=float(observations[k,axis])-eta;hi=float(observations[k,axis])+eta
            changed=all_negative&(lo>lower[:,axis]);lower[changed,axis]=lo;lk[changed,axis]=k
            changed=all_positive&(hi<upper[:,axis]);upper[changed,axis]=hi;uk[changed,axis]=k
    # Bind only witness choices; exact observed values are reconstructed later.
    output=HERE/'zero_face_order_probe_witnesses.npz';np.savez(output,key=labels['key'],phase=labels['phase'],lower_sample=lk,upper_sample=uk)
    rows=[]
    for axis in range(2):
        valid=np.isfinite(lower[:,axis]);validhi=np.isfinite(upper[:,axis]);both=valid&validhi
        beamlo=np.degrees(np.arctan(np.maximum(0,lower[valid,axis]-5)/(236+90/13)))
        rows.append(dict(axis=axis,lower_witness_labels=int(valid.sum()),upper_witness_labels=int(validhi.sum()),both=int(both.sum()),
            lower_output_quantiles=np.quantile(lower[valid,axis],[0,.1,.5,.9,1]).tolist() if valid.any() else None,
            positive_beam_lower_quantiles= np.quantile(beamlo,[0,.1,.5,.9,1]).tolist() if valid.any() else None,
            output_interval_width_quantiles=np.quantile(upper[both,axis]-lower[both,axis],[0,.1,.5,.9,1]).tolist() if both.any() else None))
    result=dict(status='DIAGNOSTIC_ONLY',labels=N,axes=rows,whole_cell_order_contradictions=int(np.any(lower>upper,axis=1).sum()),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),input_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (parent,record_path,optical_path,table_path)},
        witness_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),no_native_region_excluded=True,global_recovery_proved=False,seconds=time.perf_counter()-start)
    (HERE/'zero_face_order_probe.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':main()
