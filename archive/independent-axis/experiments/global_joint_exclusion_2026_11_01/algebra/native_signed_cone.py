"""Exact record-derived native beam/wedge cuts from the existing signed cone.

No ray variables, fitted parameters, or local box enter this contractor.
All complementary sign regions are retained. Native angles are in degrees.
"""
from copy import deepcopy
from fractions import Fraction as F
from math import prod,comb
from pathlib import Path
import hashlib,json,sys
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT))
from risley_lattice.exact_prior import export_prior
from risley_lattice.validated_arithmetic import DyadicContext

COORDS=(3,4,5,14)
WEIGHTS=(F(1,205),F(1,205),F(1,205),F(1,60))
CAPS={1:F(1,5),-1:F(3,1000)}
SPLIT_ORDER=(3,4,5,14,15,6,7,8)

def q(x):
    if isinstance(x,bool):raise ValueError('Boolean is not a coordinate')
    return F(x)
def plain(x):
    if isinstance(x,F):return str(x)
    if isinstance(x,dict):return {str(k):plain(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [plain(v) for v in x]
    return x
def digest(x):return hashlib.sha256(json.dumps(plain(x),sort_keys=True,separators=(',',':')).encode()).hexdigest()
def source_hashes():
    paths=[Path(__file__),ROOT/'risley_lattice/exact_prior.py',ROOT/'risley_lattice/validated_arithmetic.py',
        ROOT/'risley_lattice/fmodel.py',ROOT/'paper/REGULAR_SIGNED_CONE_2026_09_17.md',
        ROOT/'paper/RAY_TRANSFER_ELIMINATION.md',ROOT/'experiments/regular_signed_cone_control.py']
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}

def derive(record):
    if record.get('model')!='independent_axis' or record.get('clock')!='ideal_k_over_20':raise ValueError('Wrong model/clock')
    if not record['positions'] or len(record['positions'][0])!=2:raise ValueError('Missing t=0 observation')
    prior=tuple(tuple(F(*v) for v in row['native_interval']) for row in export_prior()['coordinates'])
    declared=tuple(zip(map(q,record['prior_lower']),map(q,record['prior_upper'])))
    if declared!=prior:raise ValueError('Original native prior changed')
    eta=q(record['eta']);x,y=map(q,record['positions'][0])
    if eta<0:raise ValueError('Negative error allowance')
    ctx=DyadicContext(96);s18,c18=ctx.sincos_turns(F(1,20));s25,_=ctx.sincos_turns(F(5,72))
    assert s25.lower/25>=WEIGHTS[3]
    assert F(3,10)*c18.lower*s18.lower/18>=WEIGHTS[0]
    assert c18.lower>0 and prior[9][0]>=F(13,10)
    rows=[]
    for sign,cap in CAPS.items():
        M=sign*x+eta;Q=M+5
        if Q<0:raise ValueError('This specialization expects both X cones to have nonnegative Q')
        gap=cap*cap*(2500+Q*Q)-Q*Q
        if gap<=0:raise ValueError('Saved simple native cap is insufficient for this record')
        rows.append(dict(sign=sign,observed_upper=M,allowed_V_upper=cap,
            exact_squared_cap_slack=gap,native_indices=COORDS,native_positive_weights=WEIGHTS))
    if y-eta<=5:raise ValueError('Negative Y cone not contradicted by t=0 data')
    return dict(format='native_zero_time_signed_cones_v1',model='independent_axis',clock='ideal_k_over_20',
        canonical_record_sha256=digest(record),sample_index=0,time='0',observed=(x,y),eta=eta,
        original_prior=prior,source_hashes=source_hashes(),x_cones=tuple(rows),
        y_negative_cone_gap=y-eta-5,beam_sine_linear_lower=WEIGHTS[3],
        projected_wedge_linear_lower=WEIGHTS[0],sin25_lower=s25.lower,
        sin18_lower=s18.lower,cos18_lower=c18.lower,
        sine_comparison='sin(theta) is concave on[0,25deg] and[0,18deg]; use endpoint chords',
        y_sign_identity='sign(sin(ax_i)*sin(ay_i))=sign(ax_i*ay_i) at ideal t=0',
        all_original_parameters_unknown=True,all_speeds_free=True,
        added_travel_assumption=False,candidate_read=False,truth_read=False,global_recovery_proved=False)

def verify(record,certificate):
    try:return digest(derive(record))==digest(certificate)
    except (ValueError,TypeError,KeyError,ArithmeticError):return False

class SignedConeContractor:
    """Validate once, then perform only exact native interval arithmetic."""
    def __init__(self,record,certificate=None):
        fresh=derive(record)
        if certificate is not None and digest(fresh)!=digest(certificate):raise ValueError('Invalid signed-cone certificate')
        self.certificate=deepcopy(fresh);self.binding=digest(fresh)
        self.prior=fresh['original_prior']
    def cell(self,cell):
        box=tuple(tuple(map(q,pair)) for pair in cell)
        if len(box)!=18 or any(len(pair)!=2 for pair in box):raise ValueError('18 ordered intervals required')
        if any(not a<=lo<=hi<=b for (lo,hi),(a,b) in zip(box,self.prior)):raise ValueError('Cell leaves original prior')
        return box
    def contract(self,cell):
        before=self.cell(cell);box=list(before);cuts=[]
        # The negative Y cone uses only signs, including all zero boundaries.
        if box[15][1]<=0 and all(max(a*b for a in box[i] for b in box[i+3])<=0 for i in (3,4,5)):
            return dict(status='excluded',before=before,after=None,certificate_binding=self.binding,
                reason='zero_time_negative_y_cone',cuts=())
        for sign,cap in CAPS.items():
            oriented=[box[j] if sign==1 else (-box[j][1],-box[j][0]) for j in COORDS]
            if any(lo<0 for lo,hi in oriented):continue
            lower=sum(w*p[0] for w,p in zip(WEIGHTS,oriented))
            cut=dict(kind='zero_time_x_cone',sign=sign,indices=COORDS,positive_weights=WEIGHTS,
                cap=cap,minimum_linear_value=lower)
            cuts.append(cut)
            if lower>cap:
                return dict(status='excluded',before=before,after=None,certificate_binding=self.binding,
                    reason='zero_time_x_linear_contradiction',cuts=tuple(cuts))
            for index,(lo,hi),weight in zip(COORDS,oriented,WEIGHTS):
                upper=min(hi,(cap-(lower-weight*lo))/weight)
                assert upper>=lo
                box[index]=(lo,upper) if sign==1 else (-upper,-lo)
        after=tuple(box)
        return dict(status='contracted' if after!=before else 'retained',before=before,after=after,
            certificate_binding=self.binding,reason='exact_signed_native_linear_contraction',cuts=tuple(cuts))
    def split_coordinate(self,cell):
        box=self.cell(cell)
        # Split only coordinates needed to settle the signed implications.
        for j in SPLIT_ORDER:
            if j in (6,7,8) and box[15][0]>=0:continue
            if box[j][0]<0<box[j][1]:return j
        return None
    def partition(self,cell=None,*,max_nodes=4095):
        if type(max_nodes) is not int or max_nodes<1:raise ValueError('Positive node budget')
        root=self.cell(self.prior if cell is None else cell);nodes=[];pending=[(None,None,root)]
        while pending:
            parent,slot,cell=pending.pop();node_id=len(nodes)
            result=self.contract(cell);node=dict(id=node_id,parent=parent,slot=slot,contraction=result,children=[])
            nodes.append(node)
            if parent is not None:nodes[parent]['children'].append(node_id)
            if result['status']=='excluded':node['terminal']='excluded';continue
            box=result['after'];j=self.split_coordinate(box)
            if j is None or len(nodes)+len(pending)+2>max_nodes:
                node['terminal']='retained' if j is None else 'budget_frontier';continue
            left=list(box);right=list(box);left[j]=(box[j][0],F(0));right[j]=(F(0),box[j][1])
            node.update(split_coordinate=j,split_value=F(0))
            pending.append((node_id,'right',tuple(right)));pending.append((node_id,'left',tuple(left)))
        leaves=[n['contraction']['after'] for n in nodes if n.get('terminal') in ('retained','budget_frontier')]
        volume=lambda box:prod((hi-lo for lo,hi in box),start=F(1))
        original=volume(root);surviving=sum(map(volume,leaves),F(0))
        return dict(format='signed_cone_native_closed_partition_v1',certificate_binding=self.binding,
            root=root,nodes=nodes,retained_cells=tuple(leaves),
            original_volume=original,retained_volume=surviving,
            excluded_volume_fraction=None if original==0 else 1-surviving/original,
            open_interiors_disjoint=True,closed_split_boundaries_retained=True,
            global_recovery_proved=False)
    def verify_partition(self,report):
        try:
            if report['certificate_binding']!=self.binding:return False
            nodes=report['nodes'];seen=set();leaves=[]
            def visit(i,expected):
                if type(i) is not int or i in seen or not 0<=i<len(nodes):raise ValueError('Bad tree')
                seen.add(i);node=nodes[i]
                expected_result=self.contract(expected)
                if digest(expected_result)!=digest(node['contraction']):raise ValueError('Changed contraction')
                after=expected_result['after']
                if after is None:
                    if node['children'] or node.get('terminal')!='excluded':raise ValueError('Excluded node has children')
                    return
                if not node['children']:
                    if node.get('terminal') not in ('retained','budget_frontier'):raise ValueError('Missing frontier')
                    leaves.append(after);return
                j=node['split_coordinate']
                if len(node['children'])!=2 or not 0<=j<18 or q(node['split_value'])!=0 or not after[j][0]<0<after[j][1]:raise ValueError('Bad closed split')
                left=list(after);right=list(after);left[j]=(after[j][0],F(0));right[j]=(F(0),after[j][1])
                visit(node['children'][0],tuple(left));visit(node['children'][1],tuple(right))
            root=self.cell(report['root']);visit(0,root)
            if seen!=set(range(len(nodes))) or digest(leaves)!=digest(report['retained_cells']):return False
            volume=lambda box:prod((hi-lo for lo,hi in box),start=F(1))
            v=volume(root);ret=sum(map(volume,leaves),F(0))
            return q(report['original_volume'])==v and q(report['retained_volume'])==ret and (
                report['excluded_volume_fraction'] is None if v==0 else q(report['excluded_volume_fraction'])==1-ret/v)
        except (ValueError,TypeError,KeyError,IndexError,ArithmeticError):return False

def exact_prior_region_volume():
    """Exact volume of excluded simplexes, not a posterior probability."""
    denominator=24*WEIGHTS[3]*WEIGHTS[0]**3*25*18**3
    survives={}
    for sign,cap in CAPS.items():
        survives[sign]=sum(((-1)**k*comb(3,k)*max(F(0),cap-k*18*WEIGHTS[0])**4 for k in range(4)),F(0))/denominator
    x_excluded=sum((1-v)/16 for v in survives.values())
    # Each X region restricts wedge signs but no phase or beam_y. The negative
    # Y cone occupies exactly1/16 of every such fiber, independent of magnitudes.
    union=F(1,16)+F(15,16)*x_excluded
    return dict(x_simplex_surviving_orthant_fractions=survives,x_excluded_fraction=x_excluded,
        y_excluded_fraction=F(1,16),overlap_fraction=x_excluded/16,
        union_excluded_fraction=union,interpretation='Geometric original-native-prior volume; not a probability or physical-volume fraction')
