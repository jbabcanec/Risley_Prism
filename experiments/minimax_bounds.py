#!/usr/bin/env python3
"""Paired deterministic certificate tightening on the saved seed-2026 battery.

Reuses stored solver estimates so only certificate choice changes. This does
not re-run or claim additional inverse recoveries. No statistical guarantees.
"""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import sys,json,time,argparse
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'.codex-deps'),str(ROOT)]
import numpy as np
from risley_lattice import battery_cases,vec2pat,RG,NAMES
from risley_lattice.certify_det2 import _core2,_certify_at2
from risley_lattice.minimax import minimax_left_inverse,coordinate_witnesses
from risley_lattice.fmodel import forward_iv
from risley_lattice.spectral import deglitch_mask
from risley_lattice.ivx import _up,U


def battery(which=None,noise=1e-7):
    estimates={r['case']:r for r in map(json.loads,(ROOT/'experiments/results/separable_battery.jsonl').read_text().splitlines()) if r['mode']=='standard' and r['success']}
    historical={r['case']:r for r in map(json.loads,(ROOT/'experiments/results/certify_det2.jsonl').read_text().splitlines())}
    records=[]
    for ci,truth in enumerate(battery_cases(),1):
        if which and ci not in which:continue
        if ci not in estimates:
            records.append(dict(case=ci,solved=False));continue
        p=vec2pat(truth);x=np.asarray(estimates[ci]['parameters']);mask=deglitch_mask(p)
        begin=time.perf_counter()
        old=_core2(x,p,mask);new=_core2(x,p,mask,'minimax')
        if 'err' in old or 'err' in new:
            records.append(dict(case=ci,solved=True,refused=old.get('err',new.get('err'))));continue
        row=dict(case=ci,solved=True,retained_samples=int(mask.sum()),
            preconditioner_info=new['preconditioner_info'],
            linear_gain=(old['l1C']/new['l1C']).tolist(),levels=[])
        levels=[historical[ci]['eta_use'],noise,historical[ci]['eta_star2']]
        for eta in levels:
            c1=_certify_at2(old,eta,grow=False);c2=_certify_at2(new,eta,grow=False)
            item=dict(eta=eta,pinv_ok=c1['ok'],minimax_ok=c2['ok'])
            for name,cert in [('pinv',c1),('minimax',c2)]:
                if cert['ok']:
                    err=np.abs(x-truth)
                    inside=bool(np.all(err<=cert['r_close']*RG))
                    covered=bool(np.all(err<=cert['b']))
                    assert not inside or covered,(ci,eta,name)
                    item[name]=dict(b=cert['b'].tolist(),r_close=cert['r_close'].tolist(),
                        beta=cert['beta'],truth_inside=inside,covered=covered)
            if c1['ok'] and c2['ok']:
                item['improvement']=(c1['b']/c2['b']).tolist()
            row['levels'].append(item)
            print('CASE',ci,'eta',f'{eta:.3e}','old/new',c1['ok'],c2['ok'],
                'median gain',np.median(item.get('improvement',[np.nan])),flush=True)
        row['seconds']=time.perf_counter()-begin;records.append(row)
    return records


def witness_case(ci,eta=1e-7):
    records=[json.loads(l) for l in (ROOT/'experiments/results/separable_battery.jsonl').read_text().splitlines()]
    record=next(r for r in records if r['mode']=='standard' and r['case']==ci and r['success'])
    x=np.array(record['parameters']);p=vec2pat(battery_cases()[ci-1])
    mask=deglitch_mask(p)
    _,_,J,_,_=forward_iv(x,np.zeros(18),smask=mask)
    J=J[np.repeat(mask,2)]
    C,directions,info=minimax_left_inverse(J*RG)
    cert=_certify_at2(_core2(x,p,mask,C),eta,grow=False)
    witnesses=coordinate_witnesses(x,directions,eta,mask,pattern=p)
    if cert['ok']:
        for w in witnesses['coordinates']:
            if w['certified_pair']:
                inside=bool(np.all(np.abs(np.asarray(w['minus'])-x)<=cert['r_close']*RG) and
                            np.all(np.abs(np.asarray(w['plus'])-x)<=cert['r_close']*RG))
                w['inside_certificate_box']=inside
                assert inside
    return dict(case=ci,eta=eta,certificate=({k:np.asarray(cert[k]).tolist() for k in ['b','r_close']} if cert['ok'] else cert),
                witnesses=witnesses,preconditioner_info=info)


def accuracy_sheets():
    from risley_lattice.hardware import formula_sheet2_at
    old={r['case']:r for r in map(json.loads,(ROOT/'experiments/results/hardware_map2.jsonl').read_text().splitlines()) if r.get('sheet')}
    estimates={r['case']:r for r in map(json.loads,(ROOT/'experiments/results/separable_battery.jsonl').read_text().splitlines()) if r['mode']=='standard' and r['success']}
    cases=battery_cases();out=[]
    for ci,row in old.items():
        x=np.array(estimates[ci]['parameters']);p=vec2pat(cases[ci-1]);mask=deglitch_mask(p)
        sheet=formula_sheet2_at(x,p,row['eta_star2'],mask,preconditioner='minimax')
        record=dict(case=ci,ok=sheet['ok'],old_eta_ceiling=row['eta_star2'])
        if sheet['ok']:
            record.update(A=sheet['A'].tolist(),B=sheet['B'].tolist(),beta=sheet['beta'],
                          region=sheet['r_x'].tolist(),accuracy={})
            for eps in [1e-7,1e-5,1e-4]:
                bound=_up((sheet['A']+eps*sheet['B'])*(1+8*U))
                valid=eps<=sheet['eta_star']
                record['accuracy'][str(eps)]=dict(within_ceiling=valid,
                    meets_tolerance=bool(valid and np.max(bound)<=1e-3),
                    max_scaled_bound=float(np.max(bound)))
        else:record['reason']=sheet.get('reason','')
        print('SHEET',ci,json.dumps(record.get('accuracy',record)),flush=True)
        out.append(record)
    return out


def summarize():
    """Derive aggregates from saved measurements; no new solver runs."""
    results=ROOT/'experiments/results'
    records=json.loads((results/'minimax_bounds.json').read_text())
    rows=[r for r in records if r.get('levels')]
    out=dict(evaluated=len(rows),solver_recovery_count_unchanged=26,
             case30_retained_samples=next(r['retained_samples'] for r in rows if r['case']==30),
             levels=[],witnesses=[])
    for k,label in enumerate(['stored numerical data floor','fixed eta=1e-7','stored prior eta ceiling']):
        levels=[r['levels'][k] for r in rows]
        gains=np.concatenate([r['improvement'] for r in levels if 'improvement' in r])
        for r in levels:
            if r['minimax_ok']:assert r['minimax']['truth_inside'] and r['minimax']['covered']
        out['levels'].append(dict(protocol=label,
            pinv_closed=sum(r['pinv_ok'] for r in levels),
            minimax_closed=sum(r['minimax_ok'] for r in levels),
            minimax_covered=sum(r.get('minimax',{}).get('covered',False) for r in levels),
            parameter_gain_min=float(gains.min()),parameter_gain_median=float(np.median(gains)),
            parameter_gain_max=float(gains.max()),parameter_regressions=int(np.sum(gains<1))))
    for ci in [1,20,22]:
        row=json.loads((results/f'minimax_witness_case{ci}.json').read_text())
        pairs=[w for w in row['witnesses']['coordinates'] if w['certified_pair']]
        ratios=np.array([row['certificate']['b'][w['parameter']]/w['floor'] for w in pairs])
        out['witnesses'].append(dict(case=ci,pairs=len(pairs),
            all_fit_actual_data=all(w['both_fit_observation'] for w in pairs),
            all_inside_box=all(w['inside_certificate_box'] for w in pairs),
            upper_over_lower_min=float(ratios.min()),upper_over_lower_median=float(np.median(ratios)),
            upper_over_lower_max=float(ratios.max())))
    sheets=json.loads((results/'minimax_accuracy_sheets.json').read_text())
    accuracy=[]
    for eps in [1e-7,1e-5,1e-4]:
        within=[];solved=[]
        for row in sheets:
            if not row['ok'] or eps>row['old_eta_ceiling']:continue
            within.append(row['case'])
            bound=_up((np.array(row['A'])+eps*np.array(row['B']))*(1+8*U))
            if np.all(bound<=1e-3):solved.append(row['case'])
        accuracy.append(dict(eps=eps,within_confirmed_ceiling=len(within),
            meets_scaled_tolerance=len(solved),solved_cases=solved))
    out['accuracy_sheets']=dict(scaled_tolerance=1e-3,confirmed=sum(r['ok'] for r in sheets),
        protocol='Fresh minimax sheets at unchanged historical noise ceilings',levels=accuracy)
    return out


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--cases',default='')
    ap.add_argument('--witness',type=int)
    ap.add_argument('--sheets',action='store_true')
    ap.add_argument('--summarize',action='store_true')
    ap.add_argument('--output',default='minimax_bounds.json')
    a=ap.parse_args()
    result=summarize() if a.summarize else accuracy_sheets() if a.sheets else witness_case(a.witness) if a.witness else battery([int(x) for x in a.cases.split(',') if x])
    if a.summarize and a.output=='minimax_bounds.json':a.output='minimax_summary.json'
    (ROOT/'experiments/results'/a.output).write_text(json.dumps(result,indent=2)+'\n')
    print('Saved',a.output,flush=True)
