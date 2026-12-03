"""Independent point arithmetic and fail-closed canonical graph controls."""
from pathlib import Path
from fractions import Fraction as F
from copy import deepcopy
import json,math,random,sys,tempfile
import normalized_native_graph as model
from risley_lattice.validated_arithmetic import DyadicContext

HERE=Path(__file__).resolve().parent;ROOT=model.ROOT


def exact_point(v,indices,bits):
    ctx=DyadicContext(bits);I=ctx.interval;v=tuple(F(x) for x in v)
    wedge=[ctx.sincos_turns(v[3+j]/360)[0] for j in range(3)]
    beam=[ctx.sincos_turns(v[14+a]/360) for a in (0,1)]
    out=[];margins=[]
    for k in indices:
        phases=[ctx.sincos_turns(v[j]*F(k,20)+v[6+j]/360) for j in range(3)]
        row=[]
        for axis in (0,1):
            x,beam_v=beam[axis];pos=I(v[16+axis])+6*x/beam_v
            for j in range(3):
                s=wedge[j]*phases[j][1-axis];c=(1-s*s).sqrt();n=I(v[9+j])
                B=(n*n-x*x).sqrt();q=c*x+s*B;D=c*B-s*x;E=(1-q*q).sqrt()
                w=(n*n-1)/(D+E);u=x+s*w;z=s*q+c*E
                gain=B*E/(z*D);pos=gain*(pos+3*x/B)+v[12 if j==2 else 13]*u/z
                margins.extend((B.lower,D.lower,E.lower,z.lower));x=u
            row.append(pos)
        out.append(row)
    return out,min(margins)


def float_compare(v,k):
    """Independent literal original tan/normal/exit-intersection equations."""
    projected=[]
    for j in range(3):
        a=math.tan(math.radians(v[3+j]));phase=2*math.pi*v[j]*k/20+math.radians(v[6+j])
        projected.append((a*math.cos(phase),a*math.sin(phase),math.sqrt(1+a*a)))
    differences=[]
    for axis in (0,1):
        slope=math.tan(math.radians(v[14+axis]));x=slope/math.sqrt(1+slope*slope)
        pos=v[16+axis]+6*slope;xn=math.sin(math.radians(v[14+axis]));pn=pos
        for j in range(3):
            u=projected[j][axis];other=projected[j][1-axis];norm=projected[j][2]
            Q=math.sqrt(1+other*other);n=v[9+j];B=math.sqrt(n*n-x*x)
            a=(Q*x+u*B)/norm
            if 1-a*a<=0:raise ValueError('Nontransmission')
            e=math.sqrt(1-a*a);xo=(Q*a-u*e)/norm;zo=(u*a+Q*e)/norm
            D=Q*B-u*x
            if zo<=0 or D<=0:raise ValueError('Nonforward')
            exit_pos=Q*(B*pos+3*x)/D;distance=v[12 if j==2 else 13]
            pos=exit_pos+(distance-u/Q*exit_pos)*xo/zo;x=xo
            s=u/norm;c=math.sqrt(1-s*s);bn=math.sqrt(n*n-xn*xn)
            q=c*xn+s*bn;dn=c*bn-s*xn;en=math.sqrt(1-q*q);w=(n*n-1)/(dn+en)
            un=xn+s*w;vn=s*q+c*en;gain=bn*en/(vn*dn)
            pn=gain*(pn+3*xn/bn)+distance*un/vn;xn=un
            differences.extend((abs(x-xn),abs(pos-pn)))
    return max(differences)


def main():
    discovery=ROOT/'experiments/global_recovery_2026_11_01/discovery'
    record=json.loads((discovery/'record.json').read_text());candidate=json.loads((discovery/'candidate.json').read_text())['result']['parameters']
    out=HERE/'normalized';graph=out/'graph_12_v3.tsv'
    if not graph.exists():
        indices=json.loads((out/'graph_12.json').read_text())['indices'];model.export(indices,graph)
    assert model.verify(graph)
    assert graph.read_text().splitlines()[:20]==(HERE/'linear_relaxation/graph_12_portcaps.tsv').read_text().splitlines()[:20]
    pri=model.export_prior()['coordinates'];prior=[tuple(F(*p) for p in row['native_interval']) for row in pri]
    rng=random.Random(20261101);physical=0;worst=0
    for i in range(2500):
        vector=[rng.uniform(float(a),float(b)) for a,b in prior]
        try:error=float_compare(vector,rng.randrange(200))
        except ValueError:continue
        physical+=1;worst=max(worst,error)
    assert physical>2000 and worst<1e-7
    point_reports=[]
    for bits in (128,192):
        values,margin=exact_point(candidate,range(200),bits);radius=F(0);residual=F(0)
        for k,row in enumerate(values):
            for axis,value in enumerate(row):
                y=F(record['positions'][k][axis]);residual=max(residual,abs(value.lower-y),abs(value.upper-y));radius=max(radius,value.width/2)
        assert residual<F(record['eta']) and margin>0
        point_reports.append(dict(bits=bits,max_output_radius=str(radius),max_record_residual_upper=str(residual),positive_physical_margin=str(margin)))
    meta=json.loads(graph.with_suffix('.json').read_text());original=graph.read_bytes();rejected=[]
    with tempfile.TemporaryDirectory(prefix='normalized_controls_') as temporary:
        target=Path(temporary)/'graph.tsv'
        for kind in ('source','record','prior_claim','target','promotion','stage_bound','bytes','candidate_header'):
            bad=deepcopy(meta);data=original
            if kind=='source':bad['source_hashes']['fake']='0'*64
            elif kind=='record':bad['record_sha256']='0'*64
            elif kind=='prior_claim':bad['original_prior_unchanged']=False
            elif kind=='target':bad['exact_native_target']='1/100'
            elif kind=='promotion':bad['global_recovery_proved']=True
            elif kind=='stage_bound':bad['stage_bindings'][0]['E_floor']='1/2'
            elif kind=='bytes':data=original+b'\n'
            else:
                lines=original.decode().splitlines();a=lines[2].split();a[2]='0x0.0p+0';lines[2]=' '.join(a);data=('\n'.join(lines)+'\n').encode()
            target.write_bytes(data);target.with_suffix('.json').write_text(json.dumps(bad))
            assert not model.verify(target),kind;rejected.append(kind)
    # An observation change does not define the same target problem.
    bad=deepcopy(record);bad['prior_lower'][0]=0
    try:model.build(bad,candidate,(0,))
    except ValueError:rejected.append('changed_native_prior')
    assert len(rejected)==9
    report=dict(status='pass',source_sha256=model.sha(Path(model.__file__)),graph_sha256=model.sha(graph),
        exact_polynomial_identity_count=len(model.identities()['exact_polynomial_identities']),
        numerical_original_model_parity=dict(physical_trials=physical,max_absolute_discrepancy=worst,used_as_proof=False),
        full_record_exact_candidate_checks=point_reports,tampering_rejected=rejected,
        exact_native_unknowns=18,original_prior_headers_preserved=True,global_recovery_proved=False)
    (out/'controls.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':main()
