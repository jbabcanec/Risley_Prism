"""Exact rational rotor-band necessities from record amplitude and native cells."""
from pathlib import Path
from fractions import Fraction as F
from functools import lru_cache
import hashlib,json,os,sys,time,argparse
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
if sys.version_info[:2]==(3,12):sys.path.insert(0,str(ROOT/'.codex-deps'))
sys.path[:0]=[str(ROOT),str(HERE.parent/'spectral'),str(HERE.parent/'algebra')]
import sign_coherence_lra as sl
import sampled_sign_cones as sc
import rotor_amplitude_cuts as amp
import fourier_cell as fc
from check_sampled_sign_cones import encode,decode
from risley_lattice.validated_arithmetic import DyadicContext
RECORD=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
CHECKPOINT=HERE/'t0beam_sweep_verified.json';OUT=HERE/'amplitude_phase';OUT.mkdir(exist_ok=True)
INVENTORY=OUT/'inventory_caps.json'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def save(path,value):
    if path.exists():raise FileExistsError(path)
    path.write_text(json.dumps(value,indent=2,default=encode)+'\n')
def volume(box):
    value=F(1)
    for lo,hi in box:value*=hi-lo
    return value
def rat(v):
    v=F(v);n=str(v.numerator) if v.numerator>=0 else f'(- {-v.numerator})'
    return n if v.denominator==1 else f'(/ {n} {v.denominator})'
def join(op,terms):
    if op=='or':
        if 'true' in terms:return 'true'
        terms=[t for t in terms if t!='false']
    return ('true' if op=='and' else 'false') if not terms else terms[0] if len(terms)==1 else '('+op+' '+' '.join(terms)+')'

class Oracle:
    def __init__(self,record):
        self.record=record;self.engine=sc.SignConeOracle(record);self.ctx=DyadicContext(96)
        self.cert_path=HERE.parent/'algebra/rotor_amplitude_certificate.json'
        self.certificate=json.loads(self.cert_path.read_text())['certificate']
        if not amp.verify(record,self.certificate):raise ValueError('Changed amplitude record/source certificate')
        self.sources=dict(sl.sources(),**self.certificate['source_hashes'])
        self.sources[str(Path(__file__).relative_to(ROOT))]=sha(Path(__file__))
    @lru_cache(maxsize=4096)
    def sine_upper(self,m):
        return F(0) if m==0 else F(1) if m==1024 else self.ctx.sincos_turns(F(m,4096))[0].upper
    @lru_cache(maxsize=16384)
    def angle_sine(self,lo,hi):
        if not -25<=lo<=hi<=25:raise ValueError('Angle outside native monotone range')
        return self.ctx.interval(self.ctx.sincos_turns(lo/360)[0].lower,self.ctx.sincos_turns(hi/360)[0].upper)
    @lru_cache(maxsize=16384)
    def threshold(self,b,a,z):
        if b>z:return None
        lo,hi=0,1024
        while lo<hi:
            mid=(lo+hi+1)//2
            if b+a*self.sine_upper(mid)<=z:lo=mid
            else:hi=mid-1
        assert b+a*self.sine_upper(lo)<=z
        return lo
    def build(self,cell):
        cell=self.engine.cell(cell);z3,_=sl.backend();_,base,base_scope=sl.build(self.engine,cell)
        wedges=tuple(sl._native_sign(cell[3+j]) for j in range(3));I=self.ctx.interval
        coefficients=[]
        for j in range(3):
            wedge=self.angle_sine(*cell[3+j]);a=max(abs(wedge.lower),abs(wedge.upper))
            coefficients.append(a*I(cell[9+j][1]**2-1).sqrt().upper)
        extra=[];rows=[]
        for port in self.certificate['ports']:
            k,axis,sign=port['sample'],port['axis'],port['sign'];z=F(port['threshold'])
            beam=sign*self.angle_sine(*cell[14+axis]);b=beam.upper
            m=self.threshold(b,sum(coefficients,F(0)),z)
            if m is None:continue
            h=F(m,4096);shift=F(1,4) if axis==0 else F(0);alternatives=[]
            for j in range(3):
                if coefficients[j]==0:continue
                lo=F(k,20)*cell[j][0]+cell[6+j][0]/360+shift
                hi=F(k,20)*cell[j][1]+cell[6+j][1]/360+shift
                offset=F(0) if sign*wedges[j]>0 else F(1,2)
                variable=f'(+ (* {rat(F(k,20))} N{j+1}) (* (/ 1 360) ay{j+1}) {rat(shift)})'
                terms=[]
                for turn in range(lo.__floor__()-1,hi.__floor__()+2):
                    lower=F(turn)+offset+h;upper=F(turn)+offset+F(1,2)-h
                    if lower>=upper or hi<=lower or lo>=upper:continue
                    tests=[]
                    if lo<=lower:tests.append(f'(> {variable} {rat(lower)})')
                    if hi>=upper:tests.append(f'(< {variable} {rat(upper)})')
                    terms.append(join('and',tests))
                alternatives.append(join('or',terms))
            clause=join('or',alternatives)
            if clause!='true':extra.append('(assert '+clause+')')
            rows.append(dict(sample=k,axis=axis,sign=sign,threshold=z,beam_upper=b,coefficient_uppers=tuple(coefficients),
                rational_turn_margin=h,sine_margin_upper=self.sine_upper(m),strict_rotor_bands=True,constant_clause=clause if clause in ('true','false') else None))
        payload=base.removesuffix('(check-sat)\n')+'\n'.join(extra)+'\n';query=payload+'(check-sat)\n'
        solver=z3.SolverFor('QF_LRA');solver.from_string(payload)
        scope=dict(cell=cell,base_scope=base_scope,amplitude_ports=rows,additional_nontrivial_clauses=len(extra),
            source_hashes=self.sources,amplitude_certificate_sha256=sha(self.cert_path),query_sha256=hashlib.sha256(query.encode()).hexdigest(),
            rule='All adjusted rotors<=sin(2pi*h) implies Z<=beam_upper+sum(coefficients)*sin_upper<=record threshold; hence some rotor is strictly greater')
        return solver,query,scope
    def decide(self,cell,timeout_ms=250):
        z3,backend=sl.backend();start=time.perf_counter();solver,query,scope=self.build(cell);build=time.perf_counter()-start
        solver.set(timeout=timeout_ms);start=time.perf_counter();answer=solver.check();elapsed=time.perf_counter()-start
        status='excluded' if answer==z3.unsat else 'necessary_conditions_satisfiable' if answer==z3.sat else 'unresolved'
        return dict(status=status,scope=scope,backend=backend,backend_answer=str(answer),build_seconds=build,solve_seconds=elapsed,
            unknown_reason=solver.reason_unknown() if answer==z3.unknown else None,timeout_ms=timeout_ms,
            candidate_or_generator_read=False,global_recovery_proved=False),query

def prepare():
    oracle=Oracle(json.loads(RECORD.read_text()));engine=oracle.engine;checkpoint=json.loads(CHECKPOINT.read_text());groups={};crossing=[]
    prior_volume=volume(engine.prior);port_signs={a:{p['sign'] for p in oracle.certificate['ports'] if p['axis']==a} for a in (0,1)}
    for c in checkpoint['frontier']:
        cell=engine.cell([(F(float.fromhex(a)),F(float.fromhex(b))) for a,b in c['box_hex']]);broad=list(engine.prior)
        try:wedges=[sl._native_sign(cell[3+j]) for j in range(3)];[sl._native_sign(cell[j]) for j in (14,15)]
        except ValueError:crossing.append(c['id']);continue
        for j in (0,1,2,6,7,8):broad[j]=cell[j]
        for axis in (0,1):
            j=14+axis;s=sl._native_sign(cell[j])
            lo=cell[j][0] if -1 in port_signs[axis] else (F(0) if s>0 else engine.prior[j][0])
            hi=cell[j][1] if 1 in port_signs[axis] else (engine.prior[j][1] if s>0 else F(0))
            broad[j]=(lo,hi)
        for j,s in enumerate(wedges):
            cap=max(abs(v) for v in cell[3+j]);broad[3+j]=(F(0),cap) if s>0 else (-cap,F(0))
            broad[9+j]=(engine.prior[9+j][0],cell[9+j][1])
        broad=engine.cell(broad);key=fc.digest(broad)
        assert all(a<=lo<=hi<=b for (lo,hi),(a,b) in zip(cell,broad))
        if key not in groups:groups[key]=dict(signature_sha256=key,scope_cell=broad,native_ids=[],native_volume=F(0))
        groups[key]['native_ids'].append(c['id']);groups[key]['native_volume']+=volume(cell)/prior_volume
    ordered=sorted(groups.values(),key=lambda g:(-g['native_volume'],g['signature_sha256']))
    for j,g in enumerate(ordered):g['index']=j
    selected=list(range(min(32,len(ordered))))
    if len(ordered)>32:selected +=[32+j*(len(ordered)-33)//31 for j in range(32)]
    report=dict(checkpoint_sha256=sha(CHECKPOINT),record_sha256=sha(RECORD),source_hashes=oracle.sources,
        frontier_count=len(checkpoint['frontier']),unique_cap_signatures=len(ordered),groups=ordered,
        crossing_sign_cells_retained=crossing,selected_indices=selected,
        scope='Exact speed/phase; only beam endpoints used by actual amplitude-port signs; sign-half wedge magnitude uppers; glass uppers; all geometry/source fullprior',
        selection='32 largest aggregate-volume signatures plus32 spaced through remainder',candidate_or_generator_read=False,global_recovery_proved=False)
    save(INVENTORY,report);print(json.dumps({k:v for k,v in report.items() if k not in ('groups','source_hashes','crossing_sign_cells_retained')}),flush=True)

def probe():
    inv=decode(json.loads(INVENTORY.read_text()));oracle=Oracle(json.loads(RECORD.read_text()))
    assert inv['checkpoint_sha256']==sha(CHECKPOINT) and inv['record_sha256']==sha(RECORD) and inv['source_hashes']==oracle.sources
    start=time.perf_counter();rows=[]
    for index in inv['selected_indices']:
        if time.perf_counter()-start>=90:break
        group=inv['groups'][index];report,query=oracle.decide(group['scope_cell']);replayed=False
        if report['status']=='excluded':
            solver,fresh,scope=oracle.build(group['scope_cell']);assert fresh==query and fc.digest(scope)==fc.digest(report['scope'])
            solver.set(timeout=1000);assert solver.check()==sl.backend()[0].unsat;replayed=True
        qpath=OUT/f'query_{index:05d}.smt2';qpath.write_text(query,encoding='utf8',newline='\n')
        row=dict(signature_index=index,native_ids=group['native_ids'],native_volume=group['native_volume'],result=report,exclusion_replayed=replayed)
        save(OUT/f'report_{index:05d}.json',row);rows.append(row)
        print(json.dumps(dict(signature=index,matched_cells=len(group['native_ids']),status=report['status'],amplitude_clauses=report['scope']['additional_nontrivial_clauses'],seconds=report['build_seconds']+report['solve_seconds'])),flush=True)
    summary=dict(inventory_sha256=sha(INVENTORY),tested=len(rows),selected=len(inv['selected_indices']),
        status_counts={s:sum(r['result']['status']==s for r in rows) for s in ('excluded','necessary_conditions_satisfiable','unresolved')},
        excluded_matched_cells=sum(len(r['native_ids']) for r in rows if r['exclusion_replayed']),
        excluded_matched_volume=sum((r['native_volume'] for r in rows if r['exclusion_replayed']),F(0)),
        runtime_seconds=time.perf_counter()-start,wall_budget_seconds=90,source_hashes=oracle.sources,
        candidate_or_generator_read=False,not_applied_to_primary_frontier=True,global_recovery_proved=False)
    save(OUT/'probe_summary.json',summary);print(json.dumps(summary,default=encode),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=('prepare','probe'));a=ap.parse_args()
    prepare() if a.action=='prepare' else probe()
