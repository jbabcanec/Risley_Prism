"""Independent high-precision unit-ray audit of six declared center slices.

This file does not import the Q-scaled optical circuit or its AD engine.
It implements scalar mpmath.iv second AD in two selected normalized native
coordinates and traces a unit incident ray. The resulting intervals must
be subsets of the already saved outward binary64 value/J/H enclosures.
All calculations are at the unchanged exact witness and ideal k/20 clock.
This is a bounded implementation audit, not a recovery experiment.
"""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import time

import mpmath as mp
import numpy as np

mp.iv.dps=70
iv=mp.iv

# Fixed in source before evaluation: one sample and two native coordinates.
CASES=[(0,(3,9)),(17,(0,1)),(53,(6,13)),
       (99,(12,16)),(137,(10,17)),(199,(2,11))]
NAMES=["N1_Hz","N2_Hz","N3_Hz","a1_deg","a2_deg","a3_deg",
       "phi1_deg","phi2_deg","phi3_deg","n1","n2","n3",
       "beta_x_deg","beta_y_deg","b_x","b_y","g","d"]


@dataclass(frozen=True)
class AD:
    value: object
    first: tuple
    second: tuple

    @staticmethod
    def constant(value):
        return AD(iv.mpf(value),(iv.mpf(0),)*2,
                  ((iv.mpf(0),)*2,)*2)

    @staticmethod
    def variable(value,axis):
        zero=iv.mpf(0)
        first=[zero,zero]
        if axis is not None:
            first[axis]=iv.mpf(1)/1000
        return AD(iv.mpf(value),tuple(first),((zero,zero),(zero,zero)))

    @staticmethod
    def coerce(other):
        return other if isinstance(other,AD) else AD.constant(other)

    def __neg__(self):
        return AD(-self.value,tuple(-a for a in self.first),
                  tuple(tuple(-a for a in row) for row in self.second))

    def __add__(self,other):
        other=AD.coerce(other)
        return AD(self.value+other.value,
                  tuple(self.first[i]+other.first[i] for i in range(2)),
                  tuple(tuple(self.second[i][j]+other.second[i][j]
                              for j in range(2)) for i in range(2)))

    __radd__=__add__

    def __sub__(self,other):
        return self+-AD.coerce(other)

    def __rsub__(self,other):
        return AD.coerce(other)+-self

    def __mul__(self,other):
        other=AD.coerce(other)
        return AD(self.value*other.value,
                  tuple(self.first[i]*other.value+self.value*other.first[i] for i in range(2)),
                  tuple(tuple(self.second[i][j]*other.value+self.value*other.second[i][j]
                              +self.first[i]*other.first[j]+self.first[j]*other.first[i]
                              for j in range(2)) for i in range(2)))

    __rmul__=__mul__

    def unary(self,value,first,second):
        return AD(value,tuple(first*a for a in self.first),
                  tuple(tuple(first*self.second[i][j]+second*self.first[i]*self.first[j]
                              for j in range(2)) for i in range(2)))

    def reciprocal(self):
        if self.value.a<=0<=self.value.b:
            raise ArithmeticError("zero reciprocal denominator")
        return self.unary(1/self.value,-1/self.value**2,2/self.value**3)

    def __truediv__(self,other):
        return self*AD.coerce(other).reciprocal()

    def __rtruediv__(self,other):
        return AD.coerce(other)*self.reciprocal()

    def square(self):
        return self.unary(self.value**2,2*self.value,iv.mpf(2))

    def sqrt(self):
        if not self.value.a>0:
            raise ArithmeticError("nonpositive root argument")
        root=iv.sqrt(self.value)
        return self.unary(root,1/(2*root),-1/(4*self.value*root))

    def sin(self):
        return self.unary(iv.sin(self.value),iv.cos(self.value),-iv.sin(self.value))

    def cos(self):
        return self.unary(iv.cos(self.value),-iv.sin(self.value),-iv.cos(self.value))

    def tan(self):
        v=iv.tan(self.value)
        return self.unary(v,1+v**2,2*v*(1+v**2))


def center():
    wedge=180/iv.pi*iv.atan2(iv.mpf(1),iv.sqrt(99))
    beam=180/iv.pi*iv.atan2(iv.mpf(1),iv.mpf(3))
    return ([iv.mpf(1)/20,iv.mpf(7)/20,iv.mpf(49)/20]+[wedge]*3
            +[iv.mpf(0)]*3+[iv.sqrt(iv.mpf(17)/8),iv.sqrt(iv.mpf(233)/125),
                             iv.sqrt(iv.mpf(13)/5)]
            +[beam,iv.mpf(0),iv.mpf(1),iv.mpf(2),iv.mpf(3),iv.mpf(100)])


def forward(sample,coordinates):
    values=center()
    theta=[AD.variable(value,coordinates.index(i) if i in coordinates else None)
           for i,value in enumerate(values)]
    N,a,phi,n=theta[:3],theta[3:6],theta[6:9],theta[9:12]
    beta,b,g,d=theta[12:14],theta[14:16],theta[16],theta[17]
    degree=iv.pi/180
    slopes=[(v*degree).tan() for v in beta]
    norm=(1+slopes[0].square()+slopes[1].square()).sqrt()
    # Independent unit-ray representation: physical incident direction has
    # squared norm exactly one. The Q-scaled implementation never does this.
    transverse=[v/norm for v in slopes]
    position=[b[i]+6*slopes[i] for i in range(2)]
    for j in range(3):
        phase=N[j]*(2*iv.pi)*(iv.mpf(sample)/20)+phi[j]*degree
        wedge=(a[j]*degree).tan()
        normal=[wedge*phase.cos(),wedge*phase.sin()]
        normal_norm2=1+wedge.square()
        glass_axial=(n[j].square()-transverse[0].square()-transverse[1].square()).sqrt()
        projection=glass_axial-normal[0]*transverse[0]-normal[1]*transverse[1]
        outgoing_normal=(projection.square()-normal_norm2*(n[j].square()-1)).sqrt()
        coefficient=(n[j].square()-1)/(projection+outgoing_normal)
        outgoing_axial=glass_axial-coefficient
        outgoing_transverse=[transverse[i]+normal[i]*coefficient for i in range(2)]
        entrance_to_exit=3+normal[0]*position[0]+normal[1]*position[1]
        exit_position=[position[i]+transverse[i]*entrance_to_exit/projection for i in range(2)]
        remaining=(g if j<2 else d)-normal[0]*exit_position[0]-normal[1]*exit_position[1]
        for name,v in (("incoming projection",projection),("outgoing axial",outgoing_axial),
                       ("internal traversal",entrance_to_exit),("external traversal",remaining)):
            if not v.value.a>0:
                raise ArithmeticError(f"nonpositive {name} at sample {sample}, prism {j}")
        position=[exit_position[i]+outgoing_transverse[i]*remaining/outgoing_axial for i in range(2)]
        transverse=outgoing_transverse
    return position


def interval_record(value):
    return {"decimal_interval":str(value),
            "dyadic_endpoints":[[int(x) for x in endpoint] for endpoint in value._mpi_]}


def audit():
    started=time.perf_counter()
    root=Path(__file__).resolve().parent
    target=root/"interval_optics_enclosures.npz"
    cached=np.load(target)
    records=[]

    def check(kind,sample,coordinate_ids,value,index):
        lo=float(cached["center_"+kind+"_lo"][index])
        hi=float(cached["center_"+kind+"_hi"][index])
        # The comparisons use exact binary endpoint constants in the interval
        # context. Decimal formatting and float midpoint agreement play no role.
        contained=bool(iv.mpf(lo)<=value.a and value.b<=iv.mpf(hi))
        records.append({"kind":kind,"sample":sample,
                        "coordinates":[NAMES[i] for i in coordinate_ids],
                        "output":"x" if index[0]%2==0 else "y",
                        "binary_enclosure":[lo,hi],"contained":contained,
                        "independent_unit_ray_interval":interval_record(value)})
        if not contained:
            raise AssertionError(f"independent {kind} not contained at {index}")

    for sample,coordinates in CASES:
        record=forward(sample,coordinates)
        for component,jet in enumerate(record):
            row=2*sample+component
            check("value",sample,(),jet.value,(row,))
            for i,native in enumerate(coordinates):
                check("jac",sample,(native,),jet.first[i],(row,native))
            for i in range(2):
                for j in range(i,2):
                    native_i,native_j=coordinates[i],coordinates[j]
                    check("hess",sample,(native_i,native_j),jet.second[i][j],(row,native_i,native_j))
    result={"schema":"independent-unit-ray-second-AD-audit-v1",
            "passed":True,"precision_dps":iv.dps,"checks":len(records),
            "sample_coordinate_pairs":[[k,list(pair)] for k,pair in CASES],
            "scale_exact":"1/1000","clock_exact":"k/20",
            "scope":"six declared exact-center derivative slices; no box or noise change",
            "independence":"scalar mpmath.iv AD and unit incident-ray circuit; no Q-scaled engine import",
            "records":records,"elapsed_seconds":time.perf_counter()-started,
            "source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "checked_cache_sha256":hashlib.sha256(target.read_bytes()).hexdigest()}
    out=root/"audit_unit_ray.json"
    out.write_text(json.dumps(result,indent=2)+"\n")
    print({k:result[k] for k in ("passed","checks","elapsed_seconds")},flush=True)
    print("Saved",out,flush=True)
    return result


if __name__=="__main__":
    audit()
