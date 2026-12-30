"""Exact monotone t0 Y ray endpoints plus signed affine interval propagation.

This is a cell-dependent observation contractor on the original native prior.
It uses the frozen whole-prior physical rectangles, never local truth boxes.
No source or geometry variable is profiled to a fitted value. Sign-dependent
glass endpoints and interval products retain negative positional terms.
"""
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path
import hashlib
from zero_time_beam_bound import HERE,ROOT,derive as global_proof,verify as verify_global,plain,digest,q,GAIN_CAPS
from risley_lattice.validated_arithmetic import DyadicContext

VARIABLES=(15,12,17,13,3,6,4,7,5,8,9,10,11)

@lru_cache(maxsize=16384)
def trig_degree(degree,bits):
    return DyadicContext(bits).sincos_turns(q(degree)/360)

def sources():
    paths=(Path(__file__),HERE/'zero_time_beam_bound.py',HERE/'native_signed_cone.py',
        ROOT/'risley_lattice/validated_arithmetic.py',ROOT/'risley_lattice/exact_prior.py',
        ROOT/'risley_lattice/fmodel.py',ROOT/'paper/RAY_TRANSFER_ELIMINATION.md')
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}

class ZeroTimeCellContractor:
    def __init__(self,record,*,bits=80):
        if type(bits) is not int or bits<64:raise ValueError('At least64 dyadic bits')
        self.proof=global_proof(record);self.prior=self.proof['original_prior']
        self.ctx=DyadicContext(bits);self.bits=bits
        self.band=(q(record['positions'][0][1])-q(record['eta']),q(record['positions'][0][1])+q(record['eta']))
        self.binding=digest(dict(global_proof=self.proof,record=record,bits=bits,source_hashes=sources()))
        self.global_beam_lower=q(self.proof['closed_outer_lower'])
        self.facecap=self.proof['prior_Y_envelope']['t0_y_face_sine_abs']
        self.gain_bounds=[]
        for p,g in zip(self.proof['prior_Y_envelope']['stages'],GAIN_CAPS):
            lo=(1-p['face_slope_abs']*p['outgoing_slope_abs'])/(1+p['face_slope_abs']*p['glass_slope_abs'])
            assert 0<lo<=1<=g
            self.gain_bounds.append((lo,g))
    def cell(self,cell):
        box=tuple(tuple(map(q,p)) for p in cell)
        if len(box)!=18 or any(len(p)!=2 for p in box) or any(not a<=lo<=hi<=b for (lo,hi),(a,b) in zip(box,self.prior)):
            raise ValueError('Original native18 cell required')
        return box
    def _intersect(self,value,lo,hi):
        lo=max(value.lower,q(lo));hi=min(value.upper,q(hi))
        if lo>hi:raise ArithmeticError('Empty necessary interval enclosure')
        return self.ctx.interval(lo,hi)
    def _sine(self,pair):
        return self.ctx.interval(trig_degree(pair[0],self.bits)[0].lower,trig_degree(pair[1],self.bits)[0].upper)
    def _slope_point(self,x):
        I=self.ctx.interval;return I(x)/(1-I(x*x)).sqrt()
    def _slope(self,pair):
        return self.ctx.interval(self._slope_point(pair[0]).lower,self._slope_point(pair[1]).upper)
    def _ray_point(self,x,s,n):
        I=self.ctx.interval;x,s,n=map(q,(x,s,n))
        c=(1-I(s*s)).sqrt();B=I(n*n-x*x).sqrt();tangent=I(x)*c+I(s)*B
        root=(1-tangent*tangent).sqrt()
        return tangent*c-I(s)*root
    def _glass_point(self,x,n):
        I=self.ctx.interval;return I(x)/I(n*n-x*x).sqrt()
    def enclose(self,cell,*,details=False):
        box=self.cell(cell);I=self.ctx.interval
        incoming=self._sine(box[15]);s0=trig_degree(box[15][0],self.bits);s1=trig_degree(box[15][1],self.bits)
        beam_tangent=I((s0[0]/s0[1]).lower,(s1[0]/s1[1]).upper)
        position=I(*box[17])+6*beam_tangent;logs=[]
        for j in range(3):
            face=self._intersect(self._sine(box[3+j])*self._sine(box[6+j]),-self.facecap,self.facecap)
            nlo,nhi=box[9+j]
            # u increases in x and s on the already proved full prior rectangle.
            # Its n derivative has the sign of the fixed endpoint face s.
            lower=self._ray_point(incoming.lower,face.lower,nlo if face.lower>=0 else nhi).lower
            upper=self._ray_point(incoming.upper,face.upper,nhi if face.upper>=0 else nlo).upper
            global_x=self.proof['prior_Y_envelope']['stages'][j]['outgoing_horizontal_abs']
            outgoing=self._intersect(I(lower,upper),-global_x,global_x)
            T=self._slope((outgoing.lower,outgoing.upper))
            glass_lo=self._glass_point(incoming.lower,nhi if incoming.lower>=0 else nlo).lower
            glass_hi=self._glass_point(incoming.upper,nlo if incoming.upper>=0 else nhi).upper
            glass=I(glass_lo,glass_hi)
            m=self._slope((face.lower,face.upper))
            denominator=1-m*glass
            if denominator.lower<=0:raise ArithmeticError('Source-positive transfer denominator lost')
            gain=(1-m*T)/denominator
            gain=self._intersect(gain,*self.gain_bounds[j])
            # A-1=m*(glass-T)/(1-m*glass), denominator positive.
            sign=m*(glass-T)
            if sign.upper<=0:gain=self._intersect(gain,self.gain_bounds[j][0],1)
            if sign.lower>=0:gain=self._intersect(gain,1,self.gain_bounds[j][1])
            distance=I(*(box[12] if j==2 else box[13]))
            argument=position+3*glass
            position=gain*argument+distance*T
            if details:logs.append(dict(prism=j,face=(face.lower,face.upper),incoming=(incoming.lower,incoming.upper),
                outgoing=(outgoing.lower,outgoing.upper),glass_slope=(glass.lower,glass.upper),
                air_slope=(T.lower,T.upper),gain=(gain.lower,gain.upper),position=(position.lower,position.upper)))
            incoming=outgoing
        result=dict(output_interval=(position.lower,position.upper),incompatible=position.upper<self.band[0] or position.lower>self.band[1])
        if details:result['stages']=tuple(logs)
        return result
    def contract(self,cell,*,bisections=3,max_evaluations=96,variables=VARIABLES):
        if type(bisections) is not int or bisections<0 or type(max_evaluations) is not int or max_evaluations<1:raise ValueError('Bounded shaving budget required')
        before=self.cell(cell);box=list(before);cuts=[];evaluations=0
        if box[15][1]<=self.global_beam_lower:
            return dict(status='excluded',before=before,after=None,certificate_binding=self.binding,
                reason='frozen_global_beam_bound',evaluations=0,cuts=())
        if box[15][0]<self.global_beam_lower:
            cuts.append(dict(kind='frozen_global_beam_bound',coordinate=15,old=box[15],new=(self.global_beam_lower,box[15][1])))
            box[15]=(self.global_beam_lower,box[15][1])
        def evaluate(candidate):
            nonlocal evaluations
            evaluations+=1;return self.enclose(candidate)
        initial=evaluate(box)
        if initial['incompatible']:
            return dict(status='excluded',before=before,after=None,certificate_binding=self.binding,
                reason='monotone_t0_output_interval',evaluations=evaluations,cuts=tuple(cuts),exclusion=initial)
        for j in variables:
            if j not in VARIABLES:raise ValueError('Only actual t0 Y dependent coordinates may be shaved')
            for side in ('lower','upper'):
                if evaluations>=max_evaluations:break
                lo,hi=box[j];search_lo,search_hi=lo,hi
                for _ in range(bisections):
                    if search_lo==search_hi or evaluations>=max_evaluations:break
                    mid=(search_lo+search_hi)/2
                    test=list(box);test[j]=(box[j][0],mid) if side=='lower' else (mid,box[j][1])
                    proof=evaluate(test)
                    if proof['incompatible']:
                        old=box[j];box[j]=(mid,box[j][1]) if side=='lower' else (box[j][0],mid)
                        cuts.append(dict(kind='exact_monotone_output_shave',coordinate=j,side=side,
                            excluded_cell=tuple(test),output_interval=proof['output_interval'],old=old,new=box[j]))
                        if side=='lower':search_lo=mid
                        else:search_hi=mid
                    elif side=='lower':search_hi=mid
                    else:search_lo=mid
        after=tuple(box)
        return dict(status='contracted' if after!=before else 'retained',before=before,after=after,
            certificate_binding=self.binding,reason='bounded_monotone_t0_y_shaving',evaluations=evaluations,
            bisections=bisections,max_evaluations=max_evaluations,variables=tuple(variables),cuts=tuple(cuts),
            unresolved_budget= evaluations>=max_evaluations,global_recovery_proved=False)
    def verify_contraction(self,report,*,expected_cell):
        try:
            expected=self.cell(expected_cell)
            if self.cell(report['before'])!=expected or report['certificate_binding']!=self.binding:return False
            fresh=self.contract(expected,bisections=report.get('bisections',3),
                max_evaluations=report.get('max_evaluations',96),variables=tuple(report.get('variables',VARIABLES)))
            return digest(fresh)==digest(report)
        except (ValueError,TypeError,KeyError,ArithmeticError,IndexError):return False
