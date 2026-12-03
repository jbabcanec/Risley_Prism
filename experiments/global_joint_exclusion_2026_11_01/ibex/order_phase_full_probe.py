"""Bounded fuller pair-order diagnostic under an explicitly unproved gate."""
from order_phase_probe import ROOT,HERE,RECORD,F,sl,sc,fc,rat,join,band,GATE,encode,decode,save
from pathlib import Path
import json,hashlib,time,argparse
OUT=HERE/'order_phase_full';OUT.mkdir(exist_ok=True)

def pair_rows(record,adjacent):
    y=tuple(tuple(map(F,row)) for row in record['positions']);eta=F(record['eta']);rows=[]
    for k in range(1,len(y)):
        for l in (range(k-1,k) if adjacent else range(k)):
            for axis in (0,1):
                d=y[k][axis]-y[l][axis]
                if abs(d)>2*eta:rows.append((k,l,axis,1 if d>0 else -1))
    return rows

def build(engine,cell,rows,deadline):
    z3,_=sl.backend();_,base,scope=sl.build(engine,cell);wedges=scope['wedge_signs'];commands=[f'(declare-const {GATE} Bool)']
    active=processed=constant_false=0
    for k,l,axis,obs in rows:
        if time.perf_counter()>=deadline:break
        processed+=1;alternatives=[];d=F(k-l,40);s=F(k+l,40);shift=F(1,4) if axis==1 else F(0)
        for j in range(3):
            dv=f'(* {rat(d)} N{j+1})';sv=f'(+ (* {rat(s)} N{j+1}) (* (/ 1 360) ay{j+1}) {rat(shift)})'
            dlo,dhi=d*cell[j][0],d*cell[j][1]
            slo,shi=s*cell[j][0]+cell[6+j][0]/360+shift,s*cell[j][1]+cell[6+j][1]/360+shift
            coefficient=obs*wedges[j]*(1 if axis==1 else -1)
            for ds in (-1,1):
                first=band(dv,dlo,dhi,ds)
                if first=='false':continue
                second=band(sv,slo,shi,ds*coefficient)
                if second=='false':continue
                alternatives.append(join('and',[first,second]))
                if first==second=='true':break
            if 'true' in alternatives:break
        clause=join('or',alternatives)
        if clause=='true':continue
        if clause=='false':constant_false+=1
        active+=1;commands.append(f'(assert (=> {GATE} {clause}))')
    payload=base.removesuffix('(check-sat)\n')+'\n'.join(commands)+'\n';solver=z3.SolverFor('QF_LRA');solver.from_string(payload)
    return solver,payload+f'(check-sat-assuming ({GATE}))\n',dict(scope=scope,requested_pairs=len(rows),processed_pairs=processed,active_pairs=active,constant_false_pairs=constant_false)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--assume-monotone-for-diagnostic',action='store_true');a=ap.parse_args()
    if not a.assume_monotone_for_diagnostic:raise ValueError('Unproved gate acknowledgement required')
    record=json.loads(RECORD.read_text());engine=sc.SignConeOracle(record);z3,backend=sl.backend()
    inventory=decode(json.loads((HERE/'temporal_signatures/inventory.json').read_text()))
    fine_source=HERE.parent/'spectral/sign_coherence_lra_checks.json';fine=decode(json.loads(fine_source.read_text()))
    coarse=[('coarse_'+str(i),inventory['groups'][i]['scope_cell'],True) for i in (0,1,2,3,2438,2527,2616)]
    fine_cases=[('fine_'+str(c['index']),c['result']['scope']['cell'],False) for c in fine['cases'] if c['result']['status']=='necessary_conditions_satisfiable'][:4]
    # Fine cells are run first: they test whether ordering is useful after speed localization.
    tasks=fine_cases+coarse;start=time.perf_counter();deadline=start+60;reports=[]
    for name,cell,adjacent in tasks:
        if time.perf_counter()>=deadline:break
        before=time.perf_counter();solver,query,meta=build(engine,cell,pair_rows(record,adjacent),min(deadline,time.perf_counter()+12));build_s=time.perf_counter()-before
        solver.set(timeout=2000);before=time.perf_counter();answer=solver.check(z3.Bool(GATE));solve_s=time.perf_counter()-before
        status='conditional_unsat' if answer==z3.unsat else 'conditional_sat' if answer==z3.sat else 'unresolved'
        qpath=OUT/(name+'.smt2');qpath.write_text(query,encoding='utf8',newline='\n')
        report=dict(name=name,status=status,metadata=meta,query_sha256=hashlib.sha256(query.encode()).hexdigest(),
            build_seconds=build_s,solve_seconds=solve_s,assumption=GATE,monotonicity_proved=False,
            exclusion_certificate_allowed=False,global_recovery_proved=False)
        save(OUT/(name+'.json'),report);reports.append(report)
        print(json.dumps(dict(name=name,status=status,pairs_processed=meta['processed_pairs'],pairs_requested=meta['requested_pairs'],active=meta['active_pairs'],constant_false=meta['constant_false_pairs'],seconds=build_s+solve_s)),flush=True)
    summary=dict(tested=len(reports),planned=len(tasks),status_counts={s:sum(r['status']==s for r in reports) for s in ('conditional_unsat','conditional_sat','unresolved')},
        runtime_seconds=time.perf_counter()-start,wall_budget_seconds=60,per_build_budget_seconds=12,
        assumption=GATE,monotonicity_proved=False,exclusion_certificate_allowed=False,
        no_actual_frontier_cells_removed=True,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        fine_source_sha256=hashlib.sha256(fine_source.read_bytes()).hexdigest(),global_recovery_proved=False)
    save(OUT/'summary.json',summary);print(json.dumps(summary),flush=True)

if __name__=='__main__':main()
