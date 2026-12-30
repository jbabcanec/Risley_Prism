"""Conditional X plus Y-pairs with record-proved second-root margins."""
from pair_order_grid import *
import critical_second_margin as cm
import struct
ap=argparse.ArgumentParser();ap.add_argument('--step',default='.05');a=ap.parse_args();step=F(a.step)
out=HERE/'pair_order'/f'cube_{step.numerator}_{step.denominator}_qualified';out.mkdir(exist_ok=True,parents=True)
record=json.loads(RECORD.read_text());sc.SignConeOracle(record);cert=cm.certify_record(record,axis=1,epsilon=F(1,6));assert cm.verify(record,cert)
qualified=set(cert['qualified_samples']);start=time.perf_counter();rows,rb,third,checks,n=masks(record,step);M=2*n;W=(M+63)//64
selected=[p for p,(k,l,axis,obs) in enumerate(rows) if axis==0 or k in qualified and l in qualified]
raw=bytearray(struct.pack('<II',M,len(selected)))
for p in selected:raw.extend((third[-1][p]|(third[1][p]<<n)).to_bytes(W*8,'little'))
(out/'masks.bin').write_bytes(raw)
report=dict(step=step,bins=n,axis='x_and_qualified_y',pair_rows=len(selected),qualified_y_samples=sorted(qualified),scalar_exact_controls=checks,
 mask_seconds=time.perf_counter()-start,assumption='UNPROVED_FACE_MONOTONICITY',monotonicity_proved=False,exclusion_certificate_allowed=False,
 phases=[-18,18],ordered_prisms_preserved=True,candidate_or_generator_read=False,input_sha256=hashlib.sha256(raw).hexdigest(),
 record_sha256=hashlib.sha256(RECORD.read_bytes()).hexdigest(),root_margin_certificate=cert,
 source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),HERE/'pair_order_grid.py',HERE/'pair_cube.cpp')})
save(out/'input.json',report);save(out/'pairs.json',[rows[p] for p in selected]);print(json.dumps(dict(qualified=len(qualified),pair_rows=len(selected),mask_seconds=report['mask_seconds'])),flush=True)
