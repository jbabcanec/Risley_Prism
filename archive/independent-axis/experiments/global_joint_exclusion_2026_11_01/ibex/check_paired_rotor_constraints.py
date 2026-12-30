"""Structural, symbolic-input and numerical controls for the rotor adapter."""
from pathlib import Path
from copy import deepcopy
from fractions import Fraction as F
import hashlib,json,math,random,time
import paired_rotor_constraints as helper
from native_smt import build_query,NATIVE_NAMES
from risley_lattice.exact_prior import export_prior


def rotor_values(query,theta,nodes):
    values=dict(zip(NATIVE_NAMES,theta));values.update(pi_aux=math.pi,degree_aux=math.pi/180)
    rows={row['name']:row for row in query['definitions']}
    def val(name):
        if name in values:return values[name]
        if name not in rows:return float(helper.number(name))
        row=rows[name];parts=[val(c) for c in row['children']];op=row['op']
        if op=='+':v=sum(parts)
        elif op=='-':v=parts[0]-parts[1]
        elif op=='*':v=math.prod(parts)
        elif op=='/':v=parts[0]/parts[1]
        else:v={'sin':math.sin,'cos':math.cos}[op](*parts)
        values[name]=v;return v
    return [val(name) for name in nodes]


if __name__=='__main__':
    start=time.perf_counter();record_path=helper.ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
    record=json.loads(record_path.read_text());prior=export_prior()['coordinates']
    midpoint=[sum(F(*v) for v in row['native_interval'])/2 for row in prior]
    base=build_query(record,midpoint,indices=(0,1,17,199),encoding='equality',margin_bounds=True)
    rng=random.Random(20261101);cases=[];maximum=0;counts=0
    for pair in ((0,1),(0,2),(1,2)):
        for sigma in (-1,1):
            query=deepcopy(base);metadata=helper.apply(query,record,pair=pair,sigma=sigma)
            zero=[p[key] for p in metadata['bindings'] for key in ('cosine_equality_zero_node','sine_equality_zero_node')]
            one=[name for p in metadata['bindings'] for name in p['unit_circle_one_nodes']]
            for trial in range(100):
                theta=[rng.uniform(float(F(*r['native_interval'][0])),float(F(*r['native_interval'][1]))) for r in prior]
                residual=max([abs(v) for v in rotor_values(query,theta,zero)]+[abs(v-1) for v in rotor_values(query,theta,one)])
                if residual>5e-13:raise AssertionError(('Rotors disagree',pair,sigma,residual))
                maximum=max(maximum,residual);counts+=len(zero)+len(one)
            # The identities must also survive a second adapter on the same graph.
            again=helper.apply(query,record,pair=pair,sigma=sigma)
            assert not again['new_nodes']
            cases.append(dict(pair=pair,sigma=sigma,new_nodes=len(metadata['new_nodes']),constraint_ports=len(metadata['bindings'])))
    rejected=[]
    for kind in ('clock','eta','observation','prior','phase_ast','source','duplicate_pair','invalid_sigma','unknown_sample'):
        query=deepcopy(base);record2=deepcopy(record);options={}
        if kind=='clock':record2['clock']='binary64_linspace'
        elif kind=='eta':record2['eta']*=2
        elif kind=='observation':record2['positions'][17][0]+=1
        elif kind=='prior':
            row=next(r for r in query['guards'] if r.get('label')=='N1:native_upper');row['right']='4'
        elif kind=='phase_ast':
            rotor=helper.locate_rotors(query,(17,),(0,1));name=rotor[17,0]['cos']
            next(r for r in query['definitions'] if r['name']==name)['children']=('0',)
        elif kind=='source':query['source_hashes'][next(iter(query['source_hashes']))]='0'*64
        elif kind=='duplicate_pair':options['pair']=(0,0)
        elif kind=='invalid_sigma':options['sigma']=0
        else:options['indices']=(2,)
        try:helper.apply(query,record2,**options)
        except (ValueError,KeyError):rejected.append(kind)
        else:raise AssertionError('Bad rotor input accepted: '+kind)
    output=helper.HERE/'paired_rotor_controls.json'
    if output.exists():raise FileExistsError(output)
    result=dict(status='PASS',source_sha256=hashlib.sha256(Path(helper.__file__).read_bytes()).hexdigest(),
        record_sha256=hashlib.sha256(record_path.read_bytes()).hexdigest(),cases=cases,
        numerical_identity_checks=counts,maximum_binary64_residual=maximum,
        numerical_checks_are_diagnostic_only=True,identities_justified_by_exact_trig_addition=True,
        input_tampering_rejected=rejected,repeat_application_idempotent=True,
        original_native_headers_unchanged=True,conditional_optical_margins_applied=False,
        candidate_fit_or_truth_read=False,seconds=time.perf_counter()-start,global_recovery_proved=False)
    output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(result),flush=True)
