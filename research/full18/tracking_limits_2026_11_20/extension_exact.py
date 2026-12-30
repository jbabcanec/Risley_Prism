"""Zero-error causal tracking certificate over the full 9.9 mm disk."""
from fractions import Fraction as Q
import argparse
import json

from extension import verify_optics
from optical_tracking import norm2_upper, outward


def mode_bounds():
    """Bounds (velocity multiplier, true-acceleration multiplier, speed-squared multiplier)."""
    L,C = Q(507,1000),Q(1097,1000)
    Lout,Cout = Q(668,1000),Q(520,1000)
    beta1,beta2 = Q(17,1000),Q(22,1000)
    k,c = Q(2,100),Q(7,100)
    e = k/2
    h,H = Q(165,100),Q(198,100)
    R = Q(2)
    # The entire gauge-filter window lies above lock radius 1.50 in the taper.
    # Both the actual input and its comparison segments stay on the optical arc.
    if not (h-c > Q(157,100) and h-e > Q(157,100) and H+e < R):
        raise ArithmeticError("gauge histories or actual points outside the chart overlap")
    K = max(norm2_upper([2,Q(355,113)+beta1]),norm2_upper([Q(5,2),beta1]))
    inner_r = h+e
    inner = (K+L*(1+inner_r*K), L,
             (1+L*inner_r)*2*K/c + C + 2*(C*inner_r+L)*K
             + (C*inner_r**2+L*inner_r)*K**2)
    G = norm2_upper([1/(h-e),beta1])
    Gs = norm2_upper([1/(h-c),beta1])
    J = 1/(h-e)**2+beta1/(h-e)+beta2
    Js = 1/(h-c)**2+beta1/(h-c)+beta2
    beta_slow_dd = min(2*Gs/c,2*Gs/k+Js)
    D = c*Gs/2+e*G
    P,PP = Q(3,2)/(H-h),6/(H-h)**2
    gs = max(G,Gs)+P*D
    gr = max(J,beta_slow_dd)+2*P*(Gs+G)+(2*P/k+P/h+PP)*D
    T,M,N = 1+R*L,C*R+L,C*R**2+L*R
    taper = (L+T*gs,
             max(L,Lout)+(M+N*G)*D,
             T*gr + C + 2*M*gs + N*gs**2)
    return {"inner":inner,"taper":taper,"outer":(Lout,Lout,Cout)}


def benchmark(replay_optics=False):
    if replay_optics:
        _,ring = verify_optics()
        if ring["inner"] >= Q(157,100):
            raise ArithmeticError("the extended bearing lacks its optical starting radius")
    v,omega,accel = Q(409,10000),Q(2,5),Q(1)
    phases = mode_bounds()
    speed = max(L*v for L,B,C in phases.values())
    acceleration = max(B+C*v*v for L,B,C in phases.values())
    if speed>omega or acceleration>accel:
        raise ArithmeticError("the full-disk exact tracking budget failed")
    return {"radius_mm":"9.9","model_error_mm":"0","screen_speed_mm_s":str(v),
            "shaft_speed_rad_s_upper":outward(speed,"up"),
            "shaft_acceleration_rad_s2_upper":outward(acceleration,"up"),
            "mode_bounds":{name:[outward(x,"up") for x in values] for name,values in phases.items()}}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-optics",action="store_true")
    print(json.dumps(benchmark(parser.parse_args().replay_optics),indent=2))
