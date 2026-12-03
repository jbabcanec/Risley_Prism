"""Exact bounded-domain linear infeasibility certificates, no solver trust.

For A*x<=b and x in a closed rational box, any y>=0 gives
 min_box (A^T*y)*x - y^T*b <=0 whenever the system is feasible.
A strictly positive exact Fraction value proves infeasibility. Neither
floating stationarity nor the numerical optimizer's status is assumed.
"""
from fractions import Fraction as F
import hashlib,json

def canonical(value):
 if isinstance(value,F):return [value.numerator,value.denominator]
 if isinstance(value,dict):return {k:canonical(v) for k,v in value.items()}
 if isinstance(value,(tuple,list)):return [canonical(v) for v in value]
 return value
def digest(value):return hashlib.sha256(json.dumps(canonical(value),sort_keys=True,separators=(',',':')).encode()).hexdigest()
def exact_certificate(rows,bounds,weights):
 bounds=tuple(tuple(map(F,p)) for p in bounds);weights=tuple(map(F,weights))
 if len(weights)!=len(rows) or any(y<0 for y in weights):raise ValueError('One nonnegative weight per row is required')
 if any(len(p)!=2 or p[0]>p[1] for p in bounds):raise ValueError('Ordered bounded intervals required')
 combined={};rhs=F(0);active=[]
 for i,(row,y) in enumerate(zip(rows,weights)):
  if not y:continue
  active.append((i,y));rhs+=y*F(row['rhs'])
  for j,a in row['coefficients']:
   if type(j) is not int or not 0<=j<len(bounds):raise ValueError('Invalid variable index')
   combined[j]=combined.get(j,F(0))+y*F(a)
 minimum=sum((c*bounds[j][0 if c>=0 else 1] for j,c in combined.items()),F(0));margin=minimum-rhs
 return dict(schema='exact_bounded_linear_infeasibility.v1',infeasibility_proved=margin>0,
  exact_margin=margin,exact_box_minimum=minimum,exact_weighted_rhs=rhs,active_weights=active,
  weighted_coefficients=sorted((j,c) for j,c in combined.items() if c),row_count=len(rows),variables=len(bounds),
  rows_binding=digest(rows),bounds_binding=digest(bounds),
  requires_stationarity=False,numerical_optimality_assumed=False,global_recovery_proved=False)
def verify(rows,bounds,certificate):
 try:
  weights=[F(0)]*len(rows);used=set()
  for i,y in certificate['active_weights']:
   if type(i) is not int or not 0<=i<len(rows) or i in used:return False
   used.add(i);weights[i]=F(y)
  exact=exact_certificate(rows,bounds,weights)
  return exact['infeasibility_proved'] and digest(exact)==digest(certificate)
 except (ValueError,TypeError,KeyError,ArithmeticError):return False
