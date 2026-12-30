import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
import json,hashlib
from pathlib import Path
from raw_frozen_validation import physical,battery_cases,vec2pat,np
HERE=Path(__file__).resolve().parent
rows=[]
for start,stop in ((0,4),(4,8),(8,12)):
    rows.extend(json.loads(line) for line in (HERE/f'raw_frozen_seed20261101_{start}_{stop}.jsonl').read_text().splitlines())
cases=battery_cases(n=12,seed=20261101)
for row in rows:
    row['truth_physical_all_samples']=physical(cases[row['i']],vec2pat(cases[row['i']]))
summary=dict(scope='independent-axis canonical model; raw-line rung alone; not integrated solver',
    seed=20261101,n=12,zero_based_ids=list(range(12)),nfev_per_attempt=400,
    rule='pencil then fft; top3 raw amplitude among finite positive-amplitude nonzero in-prior lines; raw phases; nominal_rest; no truth-fed initialization',
    recovered=sum(r['err']<1e-3 for r in rows),accepted=sum(r['mse']<1e-12 for r in rows),
    recovered_ids=[r['i'] for r in rows if r['err']<1e-3],
    truth_margins_pass_ids=[r['i'] for r in rows if r['truth_physical_all_samples']['status']=='all_sample_margins_positive'],
    truth_proved_violation_ids=[r['i'] for r in rows if r['truth_physical_all_samples'].get('proved_violation')],
    false_accepted_ids=[r['i'] for r in rows if r['mse']<1e-12 and r['err']>=1e-3],
    max_recovered_error=max(r['err'] for r in rows if r['err']<1e-3),
    summed_case_seconds=sum(r['elapsed'] for r in rows),median_case_seconds=float(np.median([r['elapsed'] for r in rows])),
    source_sha256=hashlib.sha256((HERE/'raw_frozen_validation.py').read_bytes()).hexdigest(),
    rows=rows)
(HERE/'raw_frozen_validation_summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps({k:v for k,v in summary.items() if k!='rows'},indent=2))
