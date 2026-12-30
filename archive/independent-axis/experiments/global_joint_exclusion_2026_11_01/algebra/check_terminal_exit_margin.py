"""Exact terminal-root proof controls, followed by candidate retention only."""
from copy import deepcopy
from fractions import Fraction as F
from pathlib import Path
import hashlib,json,time
import terminal_exit_margin as m


def candidate_exit_roots(theta,count,bits=128):
    theta=tuple(map(F,theta));ctx=m.DyadicContext(bits);I=ctx.interval
    wedge=[ctx.sincos_turns(theta[3+j]/360)[0] for j in range(3)]
    beam=[ctx.sincos_turns(theta[14+a]/360)[0] for a in range(2)]
    minima=[F(1),F(1)]
    for k in range(count):
        rotors=[ctx.sincos_turns(theta[j]*F(k,20)+theta[6+j]/360) for j in range(3)]
        for axis in range(2):
            x=beam[axis]
            for j in range(3):
                s=wedge[j]*rotors[j][1 if axis==0 else 0];c=(1-s*s).sqrt()
                B=(I(theta[9+j]**2)-x*x).sqrt();q=c*x+s*B
                E=(1-q*q).sqrt()
                assert (c*B-s*x).lower>0 and (s*q+c*E).lower>0
                x=c*q-s*E
            minima[axis]=min(minima[axis],E.lower)
    return minima


def main():
    start=time.perf_counter();path=m.ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
    record=json.loads(path.read_text());proof=m.derive(record);assert m.verify(record,proof)
    fine=m.derive(record,bits=192)
    assert all(row['exact_contradiction_gap']>0 for row in fine['axes'])
    assert proof['axes'][0]['proof']['first_gap_endpoint']==15
    assert proof['axes'][1]['proof']['first_gap_endpoint']==2
    assert proof['qualified_ports']==400 and len(m.select_ports(record,proof,(0,199)))==4
    # Exact quotient derivative numerator identity, including a negative last
    # face and the critical e=0 branch. These controls do not select a theorem.
    identities=0
    for t in (F(0),F(1,20),F(1,10),F(1,5)):
        q=(1-t*t)/(1+t*t);e=2*t/(1+t*t)
        for D in (F(1),F(3,2)):
            L=F(10);A=50*q-L*e;B=e*(50+L*q/D)
            assert B*e+q*A==50+L*e*q*(e/D-1)>0
            identities+=1
    rejected=[]
    for name in ('root_bound','port','data','eta','prior','source'):
        bad=deepcopy(proof);changed=deepcopy(record)
        if name=='root_bound':bad['axes'][0]['strict_normal_exit_root_lower']=F(1,2)
        elif name=='port':bad['ports'][0]['axis']=1
        elif name=='data':changed['positions'][199][0]+=1
        elif name=='eta':changed['eta']*=2
        elif name=='prior':bad['original_prior']=bad['original_prior'][:-1]
        else:bad['source_hashes']['invented']='0'*64
        assert not m.verify(changed,bad);rejected.append(name)
    out=m.HERE/'terminal_exit_certificate.json'
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(m.plain(proof),indent=2)+'\n',encoding='utf-8')
    assert m.verify(record,json.loads(out.read_text()))
    # The record-only fitted candidate is read only after derivation/save.
    candidate_path=path.with_name('candidate.json');candidate=json.loads(candidate_path.read_text())['result']['parameters']
    minima=candidate_exit_roots(candidate,record['n_samples'])
    assert all(value>cap for value,cap in zip(minima,m.CAPS))
    report=dict(status='pass',source_hashes=proof['source_hashes'],
        certificate_sha256=hashlib.sha256(out.read_bytes()).hexdigest(),
        check_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        record_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        exact_and_serialized_replays=True,finer192_bit_replay=True,
        terminal_derivative_controls=identities,tampering_rejected=rejected,
        strict_root_margins=list(map(str,m.CAPS)),qualified_ports=proof['qualified_ports'],
        reflected_output_lowers=[float(row['proof']['reflected_output_lower']) for row in proof['axes']],
        exact_compatible_output_radii=[float(row['exact_compatible_output_radius']) for row in proof['axes']],
        contradiction_gaps=[float(row['exact_contradiction_gap']) for row in proof['axes']],
        candidate_read_only_for_retention=True,candidate_sha256=hashlib.sha256(candidate_path.read_bytes()).hexdigest(),
        candidate_terminal_root_lowers=list(map(str,minima)),truth_read=False,
        global_recovery_proved=False,seconds=time.perf_counter()-start)
    target=m.HERE/'terminal_exit_controls.json'
    if target.exists():raise FileExistsError(target)
    target.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
