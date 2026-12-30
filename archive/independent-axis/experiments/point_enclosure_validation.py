"""Exact parity of faster witness arithmetic and signed violation logic."""
from lisa_failure_probe import *
from risley_lattice.model import battery_cases
from risley_lattice.fmodel import forward_point, forward_iv
from risley_lattice.ivx import MarginError, IvDual
from risley_lattice.fmodel import _check


def main():
    start=time.perf_counter();passed=refused=0
    for n,T in [(200,10.),(1600,80.)]:
        for x in battery_cases():
            outcomes=[]
            for fn in [forward_point,lambda x,n,T:forward_iv(x,np.zeros(18),n,T)]:
                try:outcomes.append(fn(x,n,T))
                except MarginError as error:outcomes.append(error)
            if isinstance(outcomes[0],MarginError):
                assert isinstance(outcomes[1],MarginError)
                assert outcomes[0].name==outcomes[1].name
                assert outcomes[0].value==outcomes[1].value
                assert getattr(outcomes[0],'certified_upper',None)==getattr(outcomes[1],'certified_upper',None)
                refused+=1
            else:
                assert not isinstance(outcomes[1],MarginError)
                assert np.array_equal(outcomes[0][0],outcomes[1][0])
                assert np.array_equal(outcomes[0][1],outcomes[1][1])
                assert outcomes[0][2]==outcomes[1][-1]
                passed+=1
    for midpoint,radius,expected in [(-.1,.01,True),(0.,.01,False),(.005,.01,False)]:
        try:_check(IvDual.const(midpoint,0,rad=radius),np.zeros(1,bool),{'tir':np.inf},'tir')
        except MarginError as error:assert error.proved_violation==expected
        else:raise AssertionError('Expected refusal')
    # A negative denominator with nonzero absolute value is admissible here.
    _check(IvDual.const(-.1,0,rad=.01),np.zeros(1,bool),{'graze':np.inf},'graze',absval=True)
    print(dict(passed=passed,matching_refusals=refused,seconds=time.perf_counter()-start),flush=True)
    x=battery_cases()[0]
    start=time.perf_counter()
    for _ in range(20):forward_point(x,1600,80.)
    print('point seconds/case',(time.perf_counter()-start)/20,flush=True)

if __name__=='__main__':main()
