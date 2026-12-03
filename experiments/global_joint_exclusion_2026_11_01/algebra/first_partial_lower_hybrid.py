"""Take the stronger necessary first-face lower in Qbar2 and Q0 coordinates."""
from pathlib import Path
from fractions import Fraction as F
import hashlib
import first_partial_lower_Q2 as q2
import first_partial_lower_Q0 as q0


def foundations(record,face=0,*,bits=96,target=F(1)):
    proof=q2.foundations(record,face,bits=bits,target=target);other=q0.foundations(record,bits)
    if proof['original_prior']!=other['original_prior'] or proof['output_strip_abs_upper']!=other['output_radius']:raise ValueError('Different Q0/Qbar2 pointwise domains')
    proof['source_hashes'].update(other['source_hashes'])
    proof['source_hashes'][str(Path(__file__).relative_to(q2.ROOT))]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    proof['Q0_lower_foundation_binding']=q2.digest(other)
    proof['lower_route']='Maximum of two independently necessary exact output-dual lower enclosures on the identical native scalar domain'
    return proof


def enclosure(box,face,R,*,bits=96):
    first=q2.enclosure(box,face,R,bits=bits)
    if first['kind']!='bounded' or first['partial_lower']>=1:return first
    second=q0.enclosure(box,R,bits=bits,target=F(1))
    if second['kind']=='nonphysical':return dict(second,hybrid_route='Q0')
    if second['kind']=='output_infeasible':return dict(kind='output_strip_impossible',output_interval=second['output_enclosure'],hybrid_route='Q0')
    lower=second.pop('derivative_lower');second.pop('kind')
    if lower>first['partial_lower']:return dict(kind='bounded',partial_lower=lower,hybrid_route='Q0',**second)
    return first
