"""Versioned precision-domain guard for the frozen monotone t0 cell oracle.

The old80-bit interval endpoints can extend infinitesimally outside the
128-bit physical rectangles. This explicit, much broader exact cube proves
the full monotone corner-comparison path remains physical. It neither changes
the actual native prior nor permits comparison at an unproved physical point.
"""
from fractions import Fraction as F
from pathlib import Path
import hashlib
from zero_time_cell import ZeroTimeCellContractor as Previous,plain,digest,q,HERE

def comparison_domain_proof():
    x=F(7,10);s=F(1,10);nlo=F(13,10);nhi=F(1801,1000)
    c=F(99,100);B=F(109,100);qcap=F(9,10);E=F(43,100)
    assert c*c<1-s*s and B*B<nlo*nlo-x*x
    D=c*B-s*x;assert D>0
    tangent=x+nhi*s;assert tangent<qcap<1
    assert E*E<1-qcap*qcap
    v=c*E-s*qcap;assert v>0
    return dict(incoming_horizontal=(-x,x),face_sine=(-s,s),glass=(nlo,nhi),
        face_cosine_lower=c,entry_root_lower=B,normal_lower=D,
        tangential_sine_abs=tangent,exit_root_lower=E,outgoing_vertical_lower=v,
        comparison_rectangle_physical=True,
        monotonicity='u_x=v*D/(B*E)>0,u_s=v*(D-E)/(c*E)>0,u_n=v*n*s/(B*E); D^2-E^2=n^2-1>0')

class ZeroTimeCellContractor(Previous):
    def __init__(self,record,*,bits=80):
        super().__init__(record,bits=bits)
        self.comparison_domain=comparison_domain_proof();self.previous_binding=self.binding
        self.binding=digest(dict(previous_binding=self.previous_binding,comparison_domain=self.comparison_domain,
            guarded_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            frozen_source_sha256=hashlib.sha256((HERE/'zero_time_cell.py').read_bytes()).hexdigest()))
    def _ray_point(self,x,s,n):
        x,s,n=map(q,(x,s,n));domain=self.comparison_domain
        if not (domain['incoming_horizontal'][0]<=x<=domain['incoming_horizontal'][1] and
                domain['face_sine'][0]<=s<=domain['face_sine'][1] and domain['glass'][0]<=n<=domain['glass'][1]):
            raise ValueError('Corner comparison leaves the proved physical domain')
        return super()._ray_point(x,s,n)
