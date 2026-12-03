"""Exact relative-rotor identities for the original native18 DAG.

If theta_j=sigma*theta_i+delta, then
  cos(theta_j)=cos(delta)*cos(theta_i)-sigma*sin(delta)*sin(theta_i),
  sin(theta_j)=sin(delta)*cos(theta_i)+sigma*cos(delta)*sin(theta_i).
Delta is formed from native speed/phase differences BEFORE multiplication
by time or angular units. These identities hold for every native point;
neither near-collision nor opposing wedges is a premise. They also hold
for the IBEX outer graph's independently enclosed pi/degree constants.

Existing rotor nodes are identified by their exact symbolic phase
polynomial, not generated e-names. Only derived nodes/bounds are appended
or tightened. Native input priors, output observations and exterior sides
remain unchanged. Conditional first-pair optical margins are NOT applied.
"""
from fractions import Fraction as F
from pathlib import Path
from copy import deepcopy
import hashlib,json,sys
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/'experiments/global_exclusion_continue_2026_11_01/dreal'))
from native_smt import rational,NATIVE_NAMES
from risley_lattice.exact_prior import export_prior


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def number(name):
    if name.startswith('(- ') and name.endswith(')'):return -F(name[3:-1])
    return F(name)


def locate_rotors(query,indices,prisms):
    rows={row['name']:row for row in query['definitions']}
    if len(rows)!=len(query['definitions']):raise ValueError('Duplicate DAG definition')
    atoms=set(NATIVE_NAMES)|{'pi_aux','degree_aux'};memo={};active=set()
    def poly(name):
        if name in memo:return memo[name]
        if name in atoms:return {(name,):F(1)}
        if name not in rows:
            try:return {():number(name)}
            except (ValueError,ZeroDivisionError):return None
        if name in active:raise ValueError('Cyclic phase DAG')
        active.add(name);row=rows[name];op=row['op'];parts=[poly(c) for c in row['children']]
        result=None
        if all(p is not None for p in parts):
            if op=='+' or (op=='-' and len(parts)==2):
                result={}
                for j,p in enumerate(parts):
                    sign=-1 if op=='-' and j==1 else 1
                    for monomial,c in p.items():result[monomial]=result.get(monomial,F(0))+sign*c
            elif op=='*':
                result={():F(1)}
                for p in parts:
                    product={}
                    for m,c in result.items():
                        for n,d in p.items():
                            key=tuple(sorted(m+n))
                            if len(key)>2:result=None;break
                            product[key]=product.get(key,F(0))+c*d
                        if result is None:break
                    if result is None:break
                    result=product
            elif op=='/' and len(parts)==2 and set(parts[1])=={()} and parts[1][()]!=0:
                result={m:c/parts[1][()] for m,c in parts[0].items()}
        if result is not None:result={m:c for m,c in result.items() if c}
        active.remove(name);memo[name]=result;return result
    wanted={}
    for k in indices:
        for j in prisms:
            phase={tuple(sorted((NATIVE_NAMES[6+j],'degree_aux'))):F(1)}
            if k:phase[tuple(sorted((NATIVE_NAMES[j],'pi_aux')))]=F(k,10)
            wanted[k,j]=phase
    found={key:{} for key in wanted}
    for row in query['definitions']:
        if row['op'] not in ('cos','sin') or len(row['children'])!=1:continue
        phase=poly(row['children'][0])
        for key,expected in wanted.items():
            if phase==expected and row['op'] not in found[key]:
                found[key][row['op']]=row['name'];found[key][row['op']+'_phase']=row['children'][0]
    if any('sin' not in row or 'cos' not in row for row in found.values()):
        raise ValueError('An exact native optical rotor phase is missing')
    return found


def apply(query,record,*,pair=(0,1),sigma=1,indices=None,unit_circles=True):
    if not isinstance(pair,(tuple,list)) or len(pair)!=2 or any(type(j) is not int or j not in (0,1,2) for j in pair) or pair[0]==pair[1]:
        raise ValueError('Two distinct ordered prism indices required')
    if type(sigma) is not int or sigma not in (-1,1) or type(unit_circles) is not bool:raise ValueError('Exact sign/bool options required')
    if query.get('physical_unknowns')!=18 or query.get('physical_parameters_fixed')!=0 or query.get('full_original_prior') is not True:
        raise ValueError('Original18 graph required')
    binding=query['input_binding']
    if binding.get('model')!='independent_axis' or binding.get('clock')!='ideal_k_over_20' or any(binding[k]!=record[k] for k in ('model','clock')):
        raise ValueError('Independent-axis exact k/20 graph required')
    if F(*binding['eta'])!=F(record['eta']):raise ValueError('Observation allowance changed')
    ys=[[[F(v).numerator,F(v).denominator] for v in row] for row in record['positions']]
    if binding['observations']!=[[k,ys[k]] for k in query['outputs']]:raise ValueError('Selected observation binding changed')
    if binding['full_record_sha256']!=hashlib.sha256(json.dumps(ys,separators=(',',':')).encode()).hexdigest():
        raise ValueError('Full observation binding changed')
    selected=tuple(query['outputs']) if indices is None else tuple(indices)
    if not selected or len(set(selected))!=len(selected) or any(type(k) is not int or not 0<=k<len(ys) or k not in query['outputs'] for k in selected):
        raise ValueError('Distinct existing optical samples required')
    prior=export_prior()['coordinates'];guards={}
    for guard in query['guards']:
        label=guard.get('label')
        if label:
            if label in guards:raise ValueError('Duplicate graph guard label')
            guards[label]=guard
    for row in prior:
        name=row['native_name']
        for side,relation,index in (('lower','>=',0),('upper','<=',1)):
            g=guards.get(name+':native_'+side)
            if g is None or g['left']!=name or g['relation']!=relation or number(g['right'])!=F(*row['native_interval'][index]):
                raise ValueError('Original native prior guard changed')
    for path,value in query['source_hashes'].items():
        if hashlib.sha256((ROOT/path).read_bytes()).hexdigest()!=value:raise ValueError('Original graph source changed')
    preserved=digest({key:query[key] for key in ('input_binding','outputs','native_exterior_sides','physical_unknowns','physical_parameters_fixed','full_original_prior','guards')})
    rotor=locate_rotors(query,selected,pair);rows=query['definitions'];bounds={row['name']:row for row in query['node_enclosures']}
    if len(bounds)!=len(query['node_enclosures']) or any(row['name'] not in bounds for row in rows):raise ValueError('Missing/duplicate node bound')
    cache={(row['op'],tuple(row['children'])):row['name'] for row in rows};names={row['name'] for row in rows};next_id=len(rows);created=[]
    def node(op,children,lo,hi):
        nonlocal next_id
        lo,hi=F(lo),F(hi)
        if lo>hi:raise ValueError('Reversed relative-rotor node enclosure')
        key=(op,tuple(children));name=cache.get(key)
        if name is None:
            while 'e'+str(next_id) in names:next_id+=1
            name='e'+str(next_id);next_id+=1;names.add(name)
            rows.append(dict(name=name,op=op,children=tuple(children)));cache[key]=name;created.append(name)
            bounds[name]=dict(name=name,lower=[lo.numerator,lo.denominator],upper=[hi.numerator,hi.denominator],additional_theorem='exact_relative_rotor_identity')
            query['node_enclosures'].append(bounds[name])
        else:
            b=bounds[name];lo=max(lo,F(*b['lower']));hi=min(hi,F(*b['upper']))
            if lo>hi:raise ValueError('Inconsistent relative-rotor node bounds')
            b['lower']=[lo.numerator,lo.denominator];b['upper']=[hi.numerator,hi.denominator]
        return name
    def times(a,b):return node('*',(a,b),-1,1)
    def signed(name):return name if sigma==1 else node('*',('-1',name),-1,1)
    i,j=pair;difference='-' if sigma==1 else '+'
    dn=node(difference,(NATIVE_NAMES[j],NATIVE_NAMES[i]),-7,7)
    da=node(difference,(NATIVE_NAMES[6+j],NATIVE_NAMES[6+i]),-36,36)
    pmax=max(abs(F(*v)) for v in binding['pi_enclosure']);dmax=max(abs(F(*v)) for v in binding['degree_aux_bounds'])
    offset=node('*',(da,'degree_aux'),-36*dmax,36*dmax);port_bindings=[]
    for k in selected:
        spin_bound=pmax*7*F(k,10)
        spin=node('*',('pi_aux',dn,rational(F(k,10))),-spin_bound,spin_bound)
        delta=node('+',(spin,offset),-spin_bound-36*dmax,spin_bound+36*dmax)
        cd=node('cos',(delta,),-1,1);sd=node('sin',(delta,),-1,1)
        ci,si=rotor[k,i]['cos'],rotor[k,i]['sin'];cj,sj=rotor[k,j]['cos'],rotor[k,j]['sin']
        c_right=node('-',(times(cd,ci),signed(times(sd,si))),-2,2)
        s_right=node('+',(times(sd,ci),signed(times(cd,si))),-2,2)
        ceq=node('-',(cj,c_right),0,0);seq=node('-',(sj,s_right),0,0);circles=[]
        if unit_circles:
            for c,s in ((ci,si),(cj,sj),(cd,sd)):
                cs=node('*',(c,c),0,1);ss=node('*',(s,s),0,1);total=node('+',(cs,ss),1,1);circles.append(total)
        port_bindings.append(dict(sample=k,first_rotor=rotor[k,i],second_rotor=rotor[k,j],relative_phase=delta,
            relative_cosine=cd,relative_sine=sd,cosine_equality_zero_node=ceq,sine_equality_zero_node=seq,
            unit_circle_one_nodes=circles))
    if preserved!=digest({key:query[key] for key in ('input_binding','outputs','native_exterior_sides','physical_unknowns','physical_parameters_fixed','full_original_prior','guards')}):
        raise ValueError('Native header or observations changed')
    sources=dict(query['source_hashes']);sources[str(Path(__file__).relative_to(ROOT))]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return dict(schema='exact_paired_native_rotor_constraints.v1',ordered_pair=tuple(pair),sigma=sigma,
        sample_indices=selected,unit_circle_relations=unit_circles,bindings=port_bindings,
        new_nodes=created,source_hashes=sources,original_header_binding=preserved,
        record_sha256=hashlib.sha256(json.dumps(ys,separators=(',',':')).encode()).hexdigest(),
        exact_identity='theta_j=sigma*theta_i+delta; cosine/sine addition',
        valid_with_independent_pi_and_degree_outer_constants=True,
        original_native_prior_unchanged=True,no_extra_decision_variables=True,
        near_collision_assumption_added=False,conditional_optical_margins_added=False,
        candidate_or_truth_read=False,global_recovery_proved=False)
