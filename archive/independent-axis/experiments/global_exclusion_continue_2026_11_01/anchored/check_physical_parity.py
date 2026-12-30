"""Floating diagnostic on the observation-only candidate, not proof evidence."""
from check_anchored import inputs,write,anchored,optical,arithmetic
import math
from fractions import Fraction as F
import json
import numpy as np
from risley_lattice.decision_clock import forward_point_ideal

y,x,eta,tau,digest=inputs()
theta=np.array([float(v) for v in x])
indices=[0,1,2,50,100,199]
meta=optical.export_graph(indices,prefix='anchored_',observations={k:y[k] for k in indices},eta=eta)['metadata']
definitions={row['name']:row for row in meta['definitions']}
values={}
for j,name in enumerate(optical.PHYSICAL_NAMES):
    divisor=20 if j<3 else 180 if j<6 or j in (14,15) else 360 if j<9 else None
    values['anchored_'+name]=math.tan(math.pi*theta[j]/divisor) if divisor else theta[j]
for k in indices:
    for prism in range(3):
        amplitude=math.tan(math.pi*theta[3+prism]/180)
        phase=math.pi*theta[6+prism]/180+2*math.pi*theta[prism]*k/20
        values[f'anchored_u_{prism+1}_{k}']=amplitude*math.cos(phase)
        values[f'anchored_w_{prism+1}_{k}']=amplitude*math.sin(phase)


def constant(token):
    if token.startswith('(- '):return -constant(token[3:-1])
    if token.startswith('(/ '):
        a,b=token[3:-1].split();return float(F(int(a),int(b)))
    return float(token)


def value(name):
    if name in values:return values[name]
    if name in definitions:
        row=definitions[name]
        result=float(arithmetic(row['op'],[value(c) for c in row['children']]))
        values[name]=result
        return result
    return constant(name)


for row in meta['constraints']:
    if not row['label'].endswith(':square'):continue
    square=definitions[row['left']]
    assert square['op']=='*' and square['children'][0]==square['children'][1]
    values[square['children'][0]]=math.sqrt(value(row['right']))
parts=anchored._transfer_parts(meta)
expressions=anchored._Expressions();coeffs=anchored._compose(meta,expressions)
for row in expressions.rows:
    values[row['name']]=float(arithmetic(row['op'],[value(child) for child in row['children']]))
outputs={};composition_errors=[]
for key,stages in parts.items():
    axis,k=key
    p=values['anchored_source_'+axis]+6*values['anchored_b_'+axis]
    for part in stages:
        L=value(part['Z'])*value(part['D'])
        M=value(part['r'])*value(part['E'])*value(part['B'])
        O=3*value(part['r'])*value(part['E'])*value(part['X'])+value(part['geometry'])*value(part['Xnext'])*value(part['D'])
        p=(M*p+O)/L
    row=coeffs[key]
    composed=(value(row['M'])*values['anchored_source_'+axis]+value(row['Q']))/value(row['L'])
    composition_errors.append(abs(composed-p))
    outputs[key]=p
fm,fr,_=forward_point_ideal(theta,len(y))
fmid=np.asarray(fm).reshape(-1,2)
errors=[abs(outputs[(axis,k)]-fmid[k,a]) for a,axis in enumerate(('x','y')) for k in indices]
source_errors=[];linear=[]
for axis,k in (('x',50),('y',100)):
    anchor=coeffs[(axis,0)];row=coeffs[(axis,k)]
    ma,la,ca,ga,wa=(value(anchor[t]) for t in ('M','L','C','G','W'))
    mk,lk,ck,gk,wk=(value(row[t]) for t in ('M','L','C','G','W'))
    za,zk=outputs[(axis,0)],outputs[(axis,k)]
    source_errors.append(abs((la*za-value(anchor['Q']))/ma-values['anchored_source_'+axis]))
    linear.append((ma*wk-mk*wa,ma*gk-mk*ga,ma*lk*zk-mk*la*za-ma*ck+mk*ca))
(a,b,c),(d,e,f)=linear
det=a*e-d*b
recovered_d=(c*e-f*b)/det
recovered_g=(a*f-d*c)/det
assert max(errors)<1e-9 and max(composition_errors)<1e-9
assert max(source_errors)<1e-9
assert abs(recovered_d-theta[12])<1e-5 and abs(recovered_g-theta[13])<1e-5
result=dict(record_sha256=digest,truth_files_read=False,sample_indices=indices,
    exact_graph_vs_ideal_forward_max_abs_error=max(errors),
    composed_vs_sequential_transfer_max_abs_error=max(composition_errors),
    reconstructed_source_max_abs_error=max(source_errors),
    geometry_determinant_float=det,distance_abs_error=abs(recovered_d-theta[12]),
    gap_abs_error=abs(recovered_g-theta[13]),floating_diagnostic_only=True,
    global_recovery_proved=False,source_hashes=anchored._source_hashes())
write('physical_parity.json',result)
print(json.dumps(result))
