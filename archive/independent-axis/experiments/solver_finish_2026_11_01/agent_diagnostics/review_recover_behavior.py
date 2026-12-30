"""Independent behavioral review of full-record gates and rescue edge paths."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
import sys,json
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
import numpy as np
import risley_lattice.solve as S
from risley_lattice import battery_cases,vec2pat,assess18,recover18

results=[]
truth=battery_cases()[17];record=vec2pat(truth)
assessed=assess18(truth,record,eta=1e-7,certify=False)
results.append(dict(name='physical_exact_record',passed=assessed['compatibility']['status']=='proved_compatible',assessment=assessed))

bad=record.copy();bad[-1,0]+=1.
mask=np.ones(200,bool);mask[-1]=False
with patch.object(S,'solve18',return_value=(truth,0.,'mock-masked',{'mask':mask})):
    assessed=recover18(bad,eta=1e-7,polish=False,certify=False)
results.append(dict(name='masked_fit_cannot_hide_corrupted_last_sample',passed=assessed['compatibility']['status']=='proved_incompatible' and assessed['grid']['all_samples'],assessment=assessed))

invalid=battery_cases()[9]
assessed=assess18(invalid,vec2pat(invalid),eta=1e-7,certify=False)
results.append(dict(name='clipped_exact_fit_is_physically_rejected',passed=assessed['physical_branch']['status']=='proved_invalid' and assessed['compatibility']['status']=='proved_incompatible',assessment=assessed))

partial={'frontend':'pencil','lines':np.array([.2,.4]),'line_amplitudes':np.ones(2),'line_phases':np.zeros(2)}
with patch.object(S,'extract_speeds',return_value=(None,partial)):
    x,mse,route,trials=S._raw_line_rescue(record,partial,np.r_[np.ones(3)*1.55,125,8.5,0,0,0,0],record.ravel(),np.ones(400,bool))
results.append(dict(name='fewer_than_three_lines_is_graceful',passed=x is None and not trials))

with patch.object(S,'_prep',return_value=(None,None,None,None,partial)),patch.object(S,'_raw_line_rescue',side_effect=AssertionError('called with raw disabled')):
    x,mse,route,info=S.solve18(record,raw_lines=False)
results.append(dict(name='disabled_raw_no_speeds_preserves_failure_path',passed=x is None and route=='no-speeds'))

with patch.object(S,'_prep',return_value=(None,None,None,None,dict(partial))),patch.object(S,'_raw_line_rescue',return_value=(truth,0.,'mock-raw',[])):
    x,mse,route,info=S.solve18(record,raw_lines=True)
results.append(dict(name='raw_rescue_allowed_when_lattice_has_no_speeds',passed=x is not None and route=='mock-raw' and len(info['mask'])==200))

with patch.object(S,'solve18',return_value=(None,1e30,'mock-no-fit',{})):
    try:
        recover18(record,eta=1e-7,tolerance=np.nan,certify=False)
        rejected=False
    except ValueError:
        rejected=True
results.append(dict(name='invalid_tolerance_rejected_before_search_outcome',passed=rejected))

Path(__file__).with_suffix('.json').write_text(json.dumps(results,indent=2))
print(json.dumps([dict(name=r['name'],passed=r['passed']) for r in results],indent=2))
