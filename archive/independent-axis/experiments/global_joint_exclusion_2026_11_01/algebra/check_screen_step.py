"""Exact terminal-screen identities, record binding, tamper controls, DAG export."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
from copy import deepcopy
from fractions import Fraction as F
import hashlib,json,sys
from pathlib import Path
from screen_step import HERE,ROOT,RECORD_SHA,derive,replay,attach,digest
import sympy as S
sys.path.insert(0,str(HERE.parent/'ibex'))
import export_graph as exporter

def main():
    discovery=ROOT/'experiments/global_recovery_2026_11_01/discovery'
    raw=(discovery/'record.json').read_bytes();assert hashlib.sha256(raw).hexdigest()==RECORD_SHA
    record=json.loads(raw);cert=derive(record);assert replay(record,cert)
    d,m,P,T,A,q,Y=S.symbols('d m P T A q Y')
    assert S.expand(d-m*(P+(d-m*P)*T)-(d-m*P)*(1-m*T))==0
    # Gain-ratio identity follows exactly from D=Q(B-mx), E=Q(t-mu).
    B,Q,u,t,x=S.symbols('B Q u t x',nonzero=True)
    gain=B*(Q*t-Q*m*u)/(t*(Q*B-Q*m*x))
    assert S.cancel((1-m*u/t)-gain*(1-m*x/B))==0
    # Closed zero-step and negative-step branches contradict the actual record
    # because K=d-mY>0, H>=0, and L*H=K. No intermediate path premise.
    assert all(F(p['screen_height_lower'])>0 and F(p['positive_step_lower'])>0 for p in cert['ports'])
    tamper=[]
    for field in ('eta','clock','prior_lower','positions'):
        r=deepcopy(record)
        if field=='eta':r[field]*=2
        elif field=='clock':r[field]='binary64_clock'
        elif field=='prior_lower':r[field][12]=49
        else:r[field][65][0]+=1
        try:ok=replay(r,cert)
        except (ValueError,KeyError):ok=False
        assert not ok;tamper.append('record_'+field)
    changed=deepcopy(cert);changed['ports'][0]['positive_step_lower']='100000'
    assert not replay(record,changed);tamper.append('stored_cut')
    proofpath=HERE/'screen_step_certificate.json'
    if proofpath.exists():raise FileExistsError(proofpath)
    proofpath.write_text(json.dumps(dict(record_sha256=RECORD_SHA,certificate=cert,
        exact_symbolic_identities_passed=True,exact_gain_replay_passed=True,
        record_tamper_controls=tamper,global_recovery_proved=False),indent=2)+'\n')
    original=exporter.build_query;captured=[]
    def build(*args,**kwargs):
        query=original(*args,**kwargs);binding=attach(query,args[0],cert);captured.append(binding);return query
    exporter.build_query=build
    for count,indices in ((12,(0,1,2,10,20,35,50,75,100,125,150,199)),(200,None)):
        path=HERE/f'screen_graph_{count}.tsv'
        exporter.export(indices,path)
        meta=json.loads(path.with_suffix('.json').read_text());meta['terminal_screen_cut']=captured[-1]
        meta['terminal_screen_certificate_sha256']=hashlib.sha256(proofpath.read_bytes()).hexdigest()
        meta['terminal_screen_adapter_sha256']=hashlib.sha256((HERE/'screen_step.py').read_bytes()).hexdigest()
        path.with_suffix('.json').write_text(json.dumps(meta,indent=2)+'\n')
    # Exact full-source linkage fails closed if a row or observed band changes.
    candidate=json.loads((discovery/'candidate.json').read_text())['result']['parameters']
    query=original(record,candidate,indices=(65,),encoding='equality',margin_bounds=True)
    for mode in ('definition','bound','eta','observation'):
        test=deepcopy(query)
        if mode=='definition':test['definitions'][-1]['op']='-'
        elif mode=='bound':test['node_enclosures'][-1]['upper']=[10000,1]
        elif mode=='eta':test['input_binding']['eta']=[0,1]
        else:test['input_binding']['observations'][0][1][0]=[1000,1]
        try:attach(test,record,cert)
        except ValueError:tamper.append('query_'+mode)
        else:raise AssertionError('Tampered graph accepted')
    result=dict(record_sha256=RECORD_SHA,certificate_sha256=hashlib.sha256(proofpath.read_bytes()).hexdigest(),
        ports=len(cert['ports']),minimum_last_step_lower=cert['minimum_last_step_lower'],
        minimum_last_step_lower_approx=float(F(cert['minimum_last_step_lower'])),
        maximum_radius_approx=max(float(F(p['radius'])) for p in cert['ports']),
        exact_algebra_controls=2,gain_bernstein_cells=3,tamper_controls=tamper,
        no_travel_direction_assumption=True,physical_ranges_not_yet_contracted=True,
        candidate_used_only_for_existing_accuracy_target=True,truth_used=False,global_recovery_proved=False,
        runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (HERE/'screen_step_controls.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))

if __name__=='__main__':main()
