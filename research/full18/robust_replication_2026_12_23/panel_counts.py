"""Combine the existing continuous-path witnesses with independent lower bounds."""
import csv
import gzip
import json
from fractions import Fraction as F
from pathlib import Path
from math import isqrt
import sys

HERE = Path(__file__).resolve().parent
FIELD = HERE.parent/'direct_inverse_2026_12_22'/'field_replay'
sys.path.insert(0,str(HERE.parents[2]))
sys.path.insert(0,str(FIELD))
from research.full18.window_inverse_2026_12_22 import hull
from replay import read
import verify_scans

def counts():
    data = json.loads(gzip.decompress((FIELD/'coordinates.json.gz').read_bytes()))
    scans = read(FIELD/'clock_study.json')
    for key,v in sorted(data.items()):
        pitch = F(v["pitch"])
        r2 = F(v['original_radius_squared'])/(pitch*pitch)
        # Outward upper on tolerance in pixels, keeping irrational radii safe.
        t2 = r2/400
        t = F(isqrt(int(t2*10**16))+1,10**8)
        assert t*t >= t2
        proof = hull.exclude(v['grid'],t)
        if proof:
            assert hull.verify(v['grid'],t,proof)
            one = F(proof['strict_error_lower_squared'])
            assert one >= t2
        record = scans[key]
        item = record['trials'][record['selected']]
        x = list(map(F,map(str,item['proposal']['x'])))
        assert sum(x[i+3]>0 and x[i+9]>1 for i in range(3))==2
        assert not item['interval']['extended']
        assert item['schedule']['ripple_upper'] <= .2
        upper = F(item['interval']['hausdorff_mm'][1])/pitch
        fits = upper*upper <= t2
        assert fits==item['pass_5pct']
        yield dict(panel=key,input_sha256=record['mask_sha256'],
                   tolerance_squared_px=str(t2),one_wedge_strict_lower_squared_px=str(one) if proof else '',
                   hull_witness_index=proof['point'] if proof else '',
                   checked_two_wedge_upper_px=str(upper),
                   constant=not any(map(any,item['interval']['sine_turns']+item['interval']['cosine_turns'])),
                   lower_count=2 if proof else 1,upper_count=2 if fits else '',
                   certified_minimum=2 if proof and fits else '')

if __name__=='__main__':
    if not __debug__:
        raise RuntimeError("Use standard Python with assertions")
    verify_scans.check()
    rows = list(counts())
    for v in rows:
        print(v['panel'],v['lower_count'],v['upper_count'] or '?',v['certified_minimum'] or '?')
    with (HERE/'panel_counts.csv').open('w',newline='') as f:
        table = csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        table.writeheader()
        table.writerows(rows)
