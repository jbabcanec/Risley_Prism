"""A local minimax proposal on the actual positive-width stock screen bands."""
from contextlib import nullcontext
import numpy as np
from scipy.optimize import linprog

import full_phase_proposals as model
import geometry_witness
import stock


def _screen(x,time):
    # Keep the forward kernel's intermediate ray arrays bounded on refinements.
    return np.concatenate([model.forward_batch(x[None,:],times=time[i:i+2048])[:,0]
                           for i in range(0,len(time),2048)])


def centered_scanner(chart,epoch):
    """Convert a rational native chart to physical angles at the chosen epoch."""
    x = np.zeros(18)
    slots = []
    for j in range(3):
        r,p,v,n = [float(chart[f"{k}{j+1}"]) for k in "rpvn"]
        x[j] = 20*np.arctan(v)/np.pi
        x[j+3] = abs(r)
        x[j+6] = np.remainder(2*np.arctan(p)+(np.pi if r<0 else 0)
                               +2*np.pi*x[j]*epoch+np.pi,2*np.pi)-np.pi
        x[j+9] = n
        if r:
            slots.append(j)
    x[12:] = [float(chart[k]) for k in ("d","g","tx","ty","bx","by")]
    return x,tuple(slots)


def _minimax(x,slots,time,goal,widths,cap):
    """Trust-region linear programs minimize the largest normalized row error."""
    parameters = np.array([*slots,*(j+3 for j in slots),*(j+6 for j in slots),*range(12,18)])
    wedge = [np.tan(np.deg2rad(float(model.bounds.WEDGE_DEGREES+s*model.bounds.WEDGE_TOLERANCE)))
             for s in (-1,1)]
    count = len(slots)
    low = np.r_[[-cap]*count,[wedge[0]]*count,[-8*np.pi]*count,50,2,-model.BEAM,-model.BEAM,-5,-5]
    high = np.r_[[cap]*count,[wedge[1]]*count,[8*np.pi]*count,200,15,model.BEAM,model.BEAM,5,5]
    radius = np.r_[[min(cap,.04/np.ptp(time))]*count,[(wedge[1]-wedge[0])/2]*count,
                   [.2]*count,8.,2.,.02,.02,1.,1.]
    identity = np.eye(len(parameters))
    step_probe = 1e-22j*np.eye(18)[parameters]
    def residual(point):
        return (_screen(point,time)-goal)/widths
    error = residual(x)
    score = np.max(abs(error))
    trust = 1.
    for _ in range(12):
        rows = np.arange(len(time))
        if len(rows)>192:
            # Exchange the most violated rows after every full-workpiece check.
            # Dispersed rows retain geometry and phase information away from
            # the current maximizers.
            by_time = np.max(abs(error.reshape(-1,2)),axis=1)
            worst = np.argpartition(by_time,-96)[-96:]
            rows = np.union1d(worst,np.linspace(0,len(time)-1,96,dtype=int))
        selection = np.column_stack((2*rows,2*rows+1)).ravel()
        jac = (model.forward_batch(x+step_probe,times=time[rows]).imag/1e-22)/widths[selection,None]
        direction = jac*(trust*radius)
        # Besides minimizing the maximum spot error, prefer a short step
        # along nearly invisible geometry directions of the ray trace.
        size,used = len(parameters),len(selection)
        design = np.block([[ direction, np.zeros((used,size)),-np.ones((used,1))],
                           [-direction, np.zeros((used,size)),-np.ones((used,1))],
                           [identity, -identity, np.zeros((size,1))],
                           [-identity,-identity, np.zeros((size,1))]])
        constants = np.r_[-error[selection],error[selection],np.zeros(2*size)]
        left = np.maximum(-1,(low-x[parameters])/(trust*radius))
        right = np.minimum(1,(high-x[parameters])/(trust*radius))
        if np.any(left>right):
            return None
        bounds = [*zip(left,right),*[(0.,1.)]*size,(0.,None)]
        weight = max(1e-8,min(.0025,.01*max(0.,score-1)))/size
        fit = linprog(np.r_[np.zeros(size),np.full(size,weight),1.],A_ub=design,b_ub=constants,
                      bounds=bounds,method="highs",options={"primal_feasibility_tolerance":1e-9,
                                                          "dual_feasibility_tolerance":1e-9})
        if not fit.success:
            return None
        step = fit.x[:size]*trust*radius
        for factor in (1.,.5,.25,.125):
            trial = x.copy()
            trial[parameters] += factor*step
            trial_error = residual(trial)
            trial_score = np.max(abs(trial_error))
            if trial_score<score:
                x,error,score = trial,trial_error,trial_score
                if score<1:
                    return x
                break
        else:
            trust /= 4
    return None


def propose(times,pairs,eps,profile,charts):
    """Polish at most one nearby candidate. A miss has no exclusion meaning."""
    _,_,bands = geometry_witness._input(times,pairs,eps,charts[0],None)
    clock = sorted(bands)
    if len(clock)<2:
        return None
    capacity,capq = stock.PROFILES[profile]
    cap = float(capq)
    epoch = float(clock[len(clock)//2])
    if capq*max(map(abs,clock))>2**33:
        return None
    time = np.array([float(t-clock[len(clock)//2]) for t in clock])
    if np.ptp(time)==0:
        return None
    targets,widths = [],[]
    for t in clock:
        lx,hx,ly,hy = bands[t]
        targets.extend((float((lx+hx)/2),float((ly+hy)/2)))
        widths.extend((float((hx-lx)/2),float((hy-ly)/2)))
    goal,widths = np.asarray(targets),np.asarray(widths)
    if (min(widths)<=0 or not np.isfinite(widths).all() or not np.isfinite(goal).all()
            or min(widths)<50*np.finfo(float).eps*max(1.,np.max(abs(goal)))):
        return None
    best = None
    with (model.threadpool_limits(limits=1,user_api="blas") if model.threadpool_limits else nullcontext()):
        for chart in charts:
            if chart is None or any(isinstance(chart[key],dict) for key in stock.bounds.GEOMETRY):
                continue
            x,slots = centered_scanner(chart,epoch)
            if len(slots)!=capacity:
                continue
            residual = _screen(x,time)-goal
            score = np.max(abs(residual)/widths)
            if 1<=score<=2.5 and (best is None or score<best[0]):
                best = score,x,slots
        if best is None:
            return None
        _,x,slots = best
        point = _minimax(x,slots,time,goal,widths,cap)
    return None if point is None else model._chart(point,slots,epoch,capq)
