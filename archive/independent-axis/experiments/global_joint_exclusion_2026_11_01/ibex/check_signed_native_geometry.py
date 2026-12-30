"""Independent closed-cell/index/rounding controls for the native bridge."""
from fractions import Fraction as F
from pathlib import Path
import json,math
import signed_native_selection as native
HERE=native.HERE;D=HERE/'signed_native512'

def main():
    selected=native.decode(json.loads((D/'selection.json').read_text()))
    if native.sha(D/'selection.json')!='c6552c15e33c4f050d7652861075fd5b29f17c069da7a3c7ec15e2a9576a76e2':raise ValueError('Changed verified selection')
    child_controls=0
    for categories in ((0,699,700),(1399,0,1399),(350,1049,1100)):
        root=(categories[0]*1400+categories[1])*1400+categories[2]
        intervals=[set() for _ in range(3)]
        for first in range(8):
            for second in range(8):
                key=(root*8+first)*8+second;cell,got=native.native_cell(key,0)
                if got!=categories:raise AssertionError('Physical order changed')
                for j,c in enumerate(categories):
                    n=4*(c%700-350)+2*((first//(2**j))%2)+((second//(2**j))%2)
                    if cell[j]!=(F(n,400),F(n+1,400)):raise AssertionError('Depth2 speed formula changed')
                    intervals[j].add(cell[j]);child_controls+=1
        for j,c in enumerate(categories):
            cells=sorted(intervals[j]);lo=F(c%700-350,100);hi=lo+F(1,100)
            if len(cells)!=4 or cells[0][0]!=lo or cells[-1][1]!=hi or any(a[1]!=b[0] for a,b in zip(cells,cells[1:])):raise AssertionError('Closed speed-child cover has gap')
    phases=[set() for _ in range(3)]
    for phase in range(512):
        cell,_=native.native_cell(0,phase)
        for j in range(3):phases[j].add(cell[6+j])
    for cells in phases:
        cells=sorted(cells)
        if len(cells)!=8 or cells[0][0]!=-18 or cells[-1][1]!=18 or any(a[1]!=b[0] for a,b in zip(cells,cells[1:])):raise AssertionError('Closed phase cover has gap')
    outer_controls=0
    for n in range(-1400,1400):
        exact=(F(n,400),F(n+1,400));a,b=native.outward(exact)
        if not F(a)<=exact[0]<=exact[1]<=F(b):raise AssertionError('Inward request endpoint')
        outer_controls+=1
    for row in selected['cells']:
        full,categories=native.native_cell(row['native_key'],row['phase'])
        if tuple(map(tuple,row['full_original_native_cell']))!=full:raise AssertionError('Selected original scope differs')
        for j,c in enumerate(categories):
            a,b=(F(v,128) for v in row['absolute_angle_degree_indices'][j]);want=(a,b) if c>=700 else (-b,-a)
            if tuple(row['exact_native_cell'][3+j])!=want:raise AssertionError('Negative wedge reflected incorrectly')
        for exact,outer in zip(row['exact_native_cell'],row['box']):
            if tuple(outer)!=native.outward(exact):raise AssertionError('Selected outward box differs')
        for j in (*range(3),*range(6,15),16,17):
            if tuple(row['exact_native_cell'][j])!=full[j]:raise AssertionError('Hidden nuisance prior restriction')
    rejected=[]
    for label,key,phase in (('negative_key',-1,0),('large_key',64*1400**3,0),('boolean_key',True,0),('negative_phase',0,-1),('large_phase',0,512),('boolean_phase',0,True)):
        try:native.native_cell(key,phase)
        except ValueError:rejected.append(label)
        else:raise AssertionError('Invalid native label accepted')
    result=dict(status='PASS',ordered_speed_child_controls=child_controls,full_phase_labels=512,closed_outward_speed_bin_controls=outer_controls,
        all512_selected_original_scopes_and_signed_angle_reflections=True,all_unproved_nuisance_ranges_unchanged=True,
        invalid_label_controls=rejected,selection_sha256=native.sha(D/'selection.json'),selector_source_sha256=native.sha(Path(native.__file__)),
        controls_source_sha256=native.sha(Path(__file__)),full_scientific_prerequisites_verified_by_selection_builder=True,
        these_controls_do_not_replace_optical_theorem_replay=True,global_recovery_proved=False)
    (D/'geometry_controls.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
if __name__=='__main__':main()
