"""Exact branch, endpoint, provenance and tamper controls for gain floors."""
from copy import deepcopy
from fractions import Fraction as F
from pathlib import Path
import hashlib,json,time
import pointwise_gain_lowers as proof
from native_direction_caps import ROOT,HERE,plain
from risley_lattice.validated_arithmetic import DyadicContext


if __name__=='__main__':
    started=time.perf_counter();record=json.loads((ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json').read_text())
    certificate_path=HERE/'pointwise_gain_lower_certificate.json';certificate=json.loads(certificate_path.read_text())
    assert proof.verify(record,certificate)
    fine=proof.derive(record,bits=192);coarse=proof.derive(record,bits=128)
    for old,new in zip(coarse['endpoint_proofs'],fine['endpoint_proofs']):
        a,b=old['transfer_gain_lower_interval'];c,d=new['transfer_gain_lower_interval']
        assert a<=c<=d<=b and c>old['closed_gain_lower']
    I=DyadicContext(192).interval;physical_positive=physical_negative=nonforward=0;identity_checks=0
    prior=coarse['original_prior']
    for stage,(e,lower) in enumerate(zip(proof.FLOORS,proof.LOWERS)):
        cap=I(1-e*e).sqrt().lower
        qvalues=sorted({F(0),cap,*[cap*F(j,8) for j in range(1,8)]})
        for q in qvalues:
            for n in (prior[9+stage][0],sum(prior[9+stage])/2,prior[9+stage][1]):
                D=I(n*n-q*q).sqrt();E=I(1-q*q).sqrt()
                assert n*n-q*q>=n*n*(1-q*q)
                assert q*(n*n*(1-q*q)-(n*n-q*q))==-(n*n-1)*q**3
                identity_checks+=1
                for m in (-proof.M,-proof.M/2,F(0),proof.M/2,proof.M):
                    c=1/I(1+m*m).sqrt();s=m*c;B=c*D+s*q;v=c*E+s*q
                    if v.upper<=0:nonforward+=1;continue
                    assert v.lower>0 and B.lower>0
                    A=B*E/(v*D);reduced=(1+m*q/D)/(1+m*q/E)
                    assert max(A.lower,reduced.lower)<=min(A.upper,reduced.upper)
                    assert A.lower>=lower
                    if m*q<0:
                        assert A.lower>=1;physical_negative+=1
                    else:physical_positive+=1
    rejected=[]
    for name in ('gain_floor','normal_floor','scope','source','tangent','endpoint','promotion'):
        bad=deepcopy(certificate)
        if name=='gain_floor':bad['lower_gain_bounds'][1]='1/2'
        elif name=='normal_floor':bad['normal_root_closed_lowers'][1]='1/3'
        elif name=='scope':bad['scope']='unconditional all scalar native states'
        elif name=='source':bad['source_hashes']['invented']='0'*64
        elif name=='tangent':bad['native_tangent_upper']='3/10'
        elif name=='endpoint':bad['endpoint_proofs'][1]['transfer_gain_lower_interval'][0]='1/2'
        else:bad['first_partial_upper_proved_here']=True
        assert not proof.verify(record,bad),name;rejected.append(name)
    altered=deepcopy(record);altered['eta']*=2;assert not proof.verify(altered,certificate);rejected.append('eta')
    report=dict(status='PASS_EXACT_POINTWISE_GAIN_LOWERS',lower_gain_bounds=plain(proof.LOWERS),
        independent_endpoint_precisions=[128,192],positive_mq_branch_points=physical_positive,
        negative_mq_physical_branch_points=physical_negative,nonforward_comparison_points_not_used=nonforward,
        exact_derivative_identity_checks=identity_checks,serialized_proof_replay=True,tampering_rejected=rejected,
        certificate_sha256=hashlib.sha256(certificate_path.read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        theorem_source_hashes=coarse['source_hashes'],seconds=time.perf_counter()-started,
        helper_gain_lower_bounds_proved=True,first_partial_upper_proved_here=False,global_recovery_proved=False)
    out=HERE/'pointwise_gain_lower_controls.json'
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='theorem_source_hashes'}),flush=True)
