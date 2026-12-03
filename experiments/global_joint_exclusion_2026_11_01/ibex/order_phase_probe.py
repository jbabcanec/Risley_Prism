"""UNPROVED conditional diagnostic: output order under face monotonicity.

This module deliberately cannot issue an exclusion certificate. Every new
assertion is guarded by UNPROVED_FACE_MONOTONICITY and checked only under
that assumption. It tests whether a proposed theorem would be useful.
"""
from pathlib import Path
from fractions import Fraction as F
import hashlib,json,sys,time,argparse
from amplitude_phase import ROOT,HERE,RECORD,decode,encode,sl,sc,fc,rat,join,save
OUT=HERE/'order_phase';OUT.mkdir(exist_ok=True)
GATE='UNPROVED_FACE_MONOTONICITY'

def band(variable,lo,hi,sign):
    choices=[]
    for lower,upper in sl.strict_bands(lo,hi,sign):
        terms=[]
        if lo<=lower:terms.append(f'(> {variable} {rat(lower)})')
        if hi>=upper:terms.append(f'(< {variable} {rat(upper)})')
        choices.append(join('and',terms))
    return join('or',choices)

def pairs(record):
    eta=F(record['eta']);choices=[]
    for axis in (0,1):
        for lag in (1,2,5,10):
            for k in range(lag,len(record['positions'])):
                l=k-lag;difference=F(record['positions'][k][axis])-F(record['positions'][l][axis])
                if abs(difference)>2*eta:choices.append(dict(k=k,l=l,axis=axis,sign=1 if difference>0 else -1,observed_difference=difference))
    key=lambda r:(-abs(r['observed_difference']),r['axis'],r['k'],r['l'])
    # Preserve both coordinate derivatives and large longer-lag changes.
    selected=[]
    for axis in (0,1):selected+=sorted((r for r in choices if r['axis']==axis and r['k']-r['l']==1),key=key)[:16]
    taken={(r['axis'],r['k'],r['l']) for r in selected}
    selected+=sorted((r for r in choices if (r['axis'],r['k'],r['l']) not in taken),key=key)[:32]
    return selected

def build(engine,cell,selected):
    z3,_=sl.backend();_,base,scope=sl.build(engine,cell);wedges=scope['wedge_signs'];commands=[f'(declare-const {GATE} Bool)']
    for row in selected:
        k,l,axis,obs=row['k'],row['l'],row['axis'],row['sign'];alternatives=[]
        for j in range(3):
            d=F(k-l,40);s=F(k+l,40);shift=F(1,4) if axis==1 else F(0)
            dv=f'(* {rat(d)} N{j+1})';sv=f'(+ (* {rat(s)} N{j+1}) (* (/ 1 360) ay{j+1}) {rat(shift)})'
            dlo,dhi=d*cell[j][0],d*cell[j][1]
            slo,shi=s*cell[j][0]+cell[6+j][0]/360+shift,s*cell[j][1]+cell[6+j][1]/360+shift
            coefficient=obs*wedges[j]*(1 if axis==1 else -1)
            for ds in (-1,1):alternatives.append(join('and',[band(dv,dlo,dhi,ds),band(sv,slo,shi,ds*coefficient)]))
        commands.append(f'(assert (=> {GATE} {join("or",alternatives)}))')
    payload=base.removesuffix('(check-sat)\n')+'\n'.join(commands)+'\n'
    solver=z3.SolverFor('QF_LRA');solver.from_string(payload)
    query=payload+f'(check-sat-assuming ({GATE}))\n'
    return solver,query,scope

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--assume-monotone-for-diagnostic',action='store_true');a=ap.parse_args()
    if not a.assume_monotone_for_diagnostic:raise ValueError('Unproved assumption must be explicitly acknowledged')
    record=json.loads(RECORD.read_text());engine=sc.SignConeOracle(record)
    invpath=HERE/'temporal_signatures/inventory.json';inv=decode(json.loads(invpath.read_text()))
    selected=pairs(record);start=time.perf_counter();rows=[];z3,backend=sl.backend()
    for index in inv['selected_indices']:
        if time.perf_counter()-start>=60:break
        group=inv['groups'][index];before=time.perf_counter();solver,query,scope=build(engine,group['scope_cell'],selected)
        build_time=time.perf_counter()-before;solver.set(timeout=2000);before=time.perf_counter();answer=solver.check(z3.Bool(GATE));solve=time.perf_counter()-before
        status='conditional_unsat' if answer==z3.unsat else 'conditional_sat' if answer==z3.sat else 'unresolved'
        qpath=OUT/f'query_{index:04d}.smt2';qpath.write_text(query,encoding='utf8',newline='\n')
        row=dict(signature_index=index,scope=scope,status=status,backend_answer=str(answer),build_seconds=build_time,solve_seconds=solve,
            native_cells=len(group['native_ids']),native_volume=group['native_volume'],query_sha256=hashlib.sha256(query.encode()).hexdigest(),
            assumption=GATE,monotonicity_proved=False,exclusion_certificate_allowed=False,global_recovery_proved=False)
        save(OUT/f'report_{index:04d}.json',row);rows.append(row)
        print(json.dumps(dict(signature=index,status=status,seconds=build_time+solve)),flush=True)
    summary=dict(assumption=GATE,monotonicity_proved=False,exclusion_certificate_allowed=False,
        tested=len(rows),selected=len(inv['selected_indices']),pair_rows=selected,
        status_counts={s:sum(r['status']==s for r in rows) for s in ('conditional_unsat','conditional_sat','unresolved')},
        runtime_seconds=time.perf_counter()-start,wall_budget_seconds=60,per_query_timeout_ms=2000,
        backend=backend,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        inventory_sha256=hashlib.sha256(invpath.read_bytes()).hexdigest(),record_sha256=hashlib.sha256(RECORD.read_bytes()).hexdigest(),
        no_actual_frontier_cells_removed=True,candidate_or_generator_read=False,global_recovery_proved=False)
    save(OUT/'summary.json',summary);print(json.dumps({k:v for k,v in summary.items() if k!='pair_rows'},default=encode),flush=True)

if __name__=='__main__':main()
