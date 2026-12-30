"""Combine complete field manifests and compute the sharp geometric threshold."""
from fractions import Fraction as F
from math import sqrt
import csv
import json
import gzip
from pathlib import Path
from crosscheck import components, ARCHIVE, require

HERE = Path(__file__).resolve().parent

def read_rows(name):
    with (HERE/name).open() as stream:
        return {r['panel']:r for r in csv.DictReader(stream)}

def bottleneck(grid):
    if len(set(map(tuple,grid)))==1:
        return 0
    lo,hi = 0,1
    while len(components(grid,hi))>1:
        lo,hi = hi,2*hi
    while hi-lo>1:
        mid=(lo+hi)//2
        if len(components(grid,mid))==1:
            hi=mid
        else:
            lo=mid
    require(len(components(grid,hi))==1 and (hi==1 or len(components(grid,hi-1))>1),
            'invalid threshold bracket')
    return hi

def table():
    archive = json.loads(gzip.decompress(ARCHIVE.read_bytes()))
    five,three,prior = map(read_rows,['field_drive.csv','field_drive_3px.csv','panel_counts.csv'])
    require(set(five)=={k for k in archive if '_' not in k},'panel inventory')
    for k,r in sorted(five.items()):
        p = prior[k]
        mask = archive[k]
        grid = mask['grid']
        b = bottleneck(grid)
        require((b<=36)==(k in three),'inconsistent three-pixel decision')
        require(p['lower_count']=='2' and F(p['one_wedge_strict_lower_squared_px']) >=
                F(p['tolerance_squared_px']) > 9,'one-active exclusion')
        lo = F(p['one_wedge_strict_lower_squared_px'])
        require(lo>=F(b,4),'one-wedge bound')
        require(F(r['upper_percent_radius_rounded_up'])<=5,'five percent bound')
        if k in three:
            require(F(three[k]['upper_pixels_rounded_up'])<=3,'three pixel bound')
        yield dict(panel=k,pixels=len(grid),
                   min_active_at_5pct=p['certified_minimum'] or '2 to 3',
                   verified_two_active_at_5pct=('constant' if p['constant']=='True' else 'programmed')
                   if p['certified_minimum'] else 'unresolved',
                   programmed_three_active_upper_pct=r['upper_percent_radius_rounded_up'],
                   programmed_three_active_upper_px_at_3px=three[k]['upper_pixels_rounded_up'] if k in three else 'impossible',
                   sharp_ideal_error_squared_px=str(F(b,4)),
                   sharp_ideal_error_px_display=f'{sqrt(b)/2:.5f}',
                   component_sizes_at_3px='+'.join(map(str,components(grid,36))))

if __name__=='__main__':
    rows = list(table())
    with (HERE/'Summary.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print((HERE/'Summary.csv').read_text())
