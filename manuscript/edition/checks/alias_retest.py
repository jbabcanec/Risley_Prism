"""Check Figure 9 with the independent laboratory-frame ray tracer in this folder."""
from independent_snell import positions, np
from pathlib import Path
times=np.unique(np.r_[np.linspace(0,.15,6001),np.linspace(.0475,.0575,1201),[0,.05,.1,.15,.0525]])
def run(rate):
    v=np.array([rate,-1.9,.7,12,9,10,10,-13,6,1.475,1.525,1.5,125,8,1,-1.5,2,-3])
    v[3:9]=np.deg2rad(v[3:9])
    v[14:16]=np.deg2rad(v[14:16])
    return positions(v,times)
x=run(2)
y=run(102)
ix=np.searchsorted(times,[0,.05,.10,.15])
np.testing.assert_allclose(x[ix],y[ix],atol=2e-11,rtol=0)
j=np.searchsorted(times,.0525)
print('Maximum grid discrepancy (mm)',np.max(np.abs(x[ix]-y[ix])))
print('At 52.5 ms (mm)',x[j,0],y[j,0],x[j,0]-y[j,0])
np.testing.assert_allclose([x[j,0],y[j,0]],[33.555528670960385,11.558522435069541],atol=2e-11,rtol=0)
np.testing.assert_allclose(run(402)[np.r_[ix,j]],x[np.r_[ix,j]],atol=2e-11,rtol=0)
print('Passed for the 100 and 400 Hz shifts.')
