"""Uniform programmed reproduction test on the original coordinate archive."""
import argparse
import csv
from pathlib import Path
from fractions import Fraction as F
from math import isqrt
import gzip
import json
from collections import defaultdict
from hashlib import sha256

from planner import tour, squared, schedule
from drive import compile_drive,verify

HERE = Path(__file__).resolve().parent
FIELD = HERE.parent/'direct_inverse_2026_12_22'/'field_replay'

def cover(points,e):
    """Return points from the input. Every original has a representative within e."""
    bins = defaultdict(list)
    out = []
    for x,y in sorted(points):
        a,b = x//e,y//e
        if not any(squared((x,y),p)<=e*e for i in range(a-1,a+2) for j in range(b-1,b+2)
                   for p in bins[i,j]):
            bins[a,b].append((x,y))
            out.append((x,y))
    return out

def prepare(v,three_px=False):
    p = v['grid']
    pitch = F(v['pitch'])
    a,b = map(F,v['origin'])
    points = [(a+x*pitch,b+y*pitch) for x,y in p]
    assert max(x*x+y*y for x,y in points)<64
    target2 = F(v['original_radius_squared'])/400
    t = F(isqrt(int(target2*10**16)),10**8)
    assert t*t<=target2
    if three_px:
        t = 3*pitch
    e,r = t*F(2,3),t/3
    if three_px and not tour(p,2):
        e,r = t*F(5,6),t/6
    for scale in [F(1),F(3,4),F(1,2),F(1,4),F(0)]:
        subset = cover(p,e*scale/pitch) if scale else p
        selected = [(a+x*pitch,b+y*pitch) for x,y in subset]
        if tour(selected,e):
            # Check the full original again using exact integer grid distances.
            cells = defaultdict(list)
            step = e/pitch
            for x,y in subset:
                cells[x//step,y//step].append((x,y))
            square = int(step*step)
            for x,y in p:
                i,j=x//step,y//step
                assert any(squared((x,y),q)<=square for m in range(i-1,i+2)
                           for n in range(j-1,j+2) for q in cells[m,n])
            return selected,e,r
    raise ValueError('insufficient geometric allowance for this construction')

def run(mode,three_px=False):
    if not __debug__:
        raise RuntimeError("Use standard Python with assertions")
    data = json.loads(gzip.decompress((FIELD/'coordinates.json.gz').read_bytes()))
    rows = []
    for key,v in sorted(data.items()):
        if '_' in key:
            continue
        three = tour(v['grid'],3) is not None
        if three_px and not three:
            print(key,'NO at 3 px, disconnected',flush=True)
            continue
        pts,e,r = prepare(v,three_px)
        n,steps,size = schedule(pts,e,r)
        print(key,len(pts),size,size//n,'turns, three-pixel connectivity',three,flush=True)
        if mode=='plan':
            continue
        file = HERE/('controls_3px' if three_px else 'controls')/(key+'.json.gz')
        if mode=='build':
            file.parent.mkdir(exist_ok=True)
            prog = compile_drive(pts,e,r)
            buf = json.dumps(prog,separators=(',',':')).encode()
            file.write_bytes(gzip.compress(buf,mtime=0))
        buf = gzip.decompress(file.read_bytes())
        info = verify(pts,e,r,json.loads(buf))
        bound = F(info['total_upper_mm'])
        if three_px:
            assert bound<=3*F(v['pitch'])
        else:
            assert 400*bound*bound<=F(v['original_radius_squared'])
        assert F(info['max_fractional_speed_change'])<=F(1,5)
        rows.append(dict(panel=key,original_pixels=len(v['grid']),representatives=len(pts),
                         three_px_connected=three,verified_turns=info['turns'],knots=size,
                         upper_mm_rounded_up=str(F(-(-bound*10**6//1),10**6)),
                         upper_pixels_rounded_up=f"{-(-1000*bound/F(v['pitch'])//1)/1000:.3f}",
                         upper_percent_radius_rounded_up=f"{(isqrt(int(10**10*bound**2/F(v['original_radius_squared'])))+1)/1000:.3f}",
                         max_ripple_percent_rounded_up=(-(-100000*F(info['max_fractional_speed_change'])//1))/1000,
                         program_sha256=sha256(buf).hexdigest()))
    if rows:
        import io
        f=io.StringIO()
        csvfile = csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        csvfile.writeheader()
        csvfile.writerows(rows)
        path=HERE/('field_drive_3px.csv' if three_px else 'field_drive.csv')
        if mode in ('build','index'):
            path.write_text(f.getvalue(),encoding='ascii')
        else:
            assert path.read_text(encoding='ascii')==f.getvalue()
        print('Replayed',len(rows),'original masks at', '3 pixels' if three_px else '5%', 'using one three-wedge design.')

if __name__=='__main__':
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument('mode',choices=['plan','build','index','replay'])
    arg.add_argument('--three-px',action='store_true')
    cli = arg.parse_args()
    run(cli.mode,cli.three_px)
