> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/P2_THEORY_2026_09_28/E3_global_centered_inverse.md)

# E3. Global exclusion around a centered, normally incident response

2026-09-29. This is a global physical inverse at a specified truth
stratum. The competitors have arbitrary native incidence and lateral
offset, and are not restricted to a neighborhood of the truth. The
truth has T=Q=0. Its A,n,d range over the intervals below. This does
not establish the requested inverse for arbitrary true incidence.

No unrestricted implicit-polynomial coefficient fit is used.

## 1. Domain and theorem

Write X(u)=d t(u)+Q ell(u) as in E2. Fix 0<a0<=31/100. The truth has

    a0<=A<=31/100, 13/10<=n<=9/5, 50<=d<=200, T=Q=0.

A sign change is handled by replacing u with -u. A competitor has
|A'|<=31/100, the same n,d intervals, |sin(beta')|<=423/1000,
|T'|<=1/2 and |Q'|<=17. These are envelopes of every native flat
last-prism slice. Its positive physical branch is used.

**Theorem E3.** If sup over [-1,1] of |X-X'|<=epsilon, the bounds in
sections 3 and 4 confine A',n',d',T',Q' to the truth. They tend to zero
with epsilon. In particular, this excludes all distant physical
competitors, including A'=0, Q'=0 and nonzero incidence, once the
displayed small-error premise holds. There is no local-entry premise.

## 2. From a response error to coefficient errors

Both responses extend analytically to |u|<=1/2 with |X(u)|<400.
Here are conservative bounds proving this assertion. Put s=Au,
w=sqrt(1-s^2), B=sqrt(n^2-sigma^2), q=sigma w+B s,
R=sqrt(1-q^2), b=q w-R s and v=R w+q s. On that complex disk,

    |s|<=0.155, |w|<1.013, |w-1|<0.013,
    B>=1.22, |q|<0.708, |R|<1.23, |R|>0.70,
    |v|>0.57, |b|<0.91, |t|<1.60, |ell|<2.

The square roots have the analytic branches positive at zero. For
example |1-q^2|>=1-|q|^2; the disk |q|<1 also fixes the branch of R.
The lower bound for v follows from
|v|>=|R|-|R||w-1|-|q||s|. Also |m|<0.157 and
|tau|<0.347, so the denominator 1-m tau does not vanish. Consequently
200(1.60)+17(2)<400. The same bounds hold along the real segment from
T' to zero, with fixed hardware.

For 0<epsilon<=1 set

    qeps=16+log_2(1/epsilon),
    w_j(epsilon)=2 epsilon (4 qeps^2)^j/j!, j=1,...,5.

If c_j,c_j' are the Taylor coefficients, then

    |c_0-c_0'|<=epsilon, |c_j-c_j'|<=w_j(epsilon).       (E3.1)

Proof. The difference is bounded by 800 on the complex disk. Truncate
its Taylor series after degree l, where
l=max(5,ceil(log_2(1600/epsilon))). On [-1/4,1/4] the remainder is
at most 800*2^(-l)<=epsilon. The polynomial has norm at most
2 epsilon there. Applying the interval Markov inequality j times
gives its j-th coefficient at most
2 epsilon (4 l^2)^j/j!. Truncation leaves the first five coefficients
unchanged, and l<=qeps. This proves (E3.1). These are bounds on exact
coefficients, not an instruction to differentiate noisy data. Finite
interpolation with the same analytic remainder gives enclosures.

## 3. Incidence and offset are forced by the data

Let

    astar=3 a0/104.

Assume w_1(epsilon)<=15 a0/2. At zero tilt the general response has

    c_1'=A'[d'(1+T'^2)F'+Q'(tau'-T')],
    F'=sqrt(n'^2+(n'^2-1)T'^2)-1.

The bracket is between 13/2 and 260: F'>=3/10, F'<1,
|tau'-T'|<=|T'|<=1/2, and |Q'|<=17. The true coefficient is
c_1=d A(n-1)>=15 a0. Hence A'>=astar, with the same sign as A.
In particular, a flat competing prism is excluded by the data.

The identity E2(R1) now gives a bound without knowing A',n',d':

    bT=4 w_2(epsilon)/(147 astar^2)+2 epsilon/175,
    bQ=epsilon+200 bT,
    |T'|<=bT, |Q'|<=bQ.                              (E3.2)

Indeed c_0=c_2=0 at the truth. In E2's notation, throughout the
competitor domain,

    F>=3/10, C>=49/20, H0<=7/5,
    d F C>=147/4, H0/(d C)<=2/175.

Solving c_2'=A'^2 F'[d'T'C'-c_0'H0'] for T' and taking absolute
values proves (E3.2). Thus c_0=c_2=0 forces T'=Q'=0 exactly, even
though neither was imposed on the competitors.

Compare X' to the centered normal response of its own A',n',d'. On
the same complex disk, |partial_T t|<5. This follows from

    partial_sigma theta=(w-sigma s/B)/R,
    partial_sigma t=(w-sigma s/B)/(R v^2),
    |partial_T sigma|<=1.

The bounds in section 2 give the stated factor 5. Therefore the
complex response change has norm at most 1000 bT+2 bQ. By Cauchy,
the normal responses of the two hardware triples have coefficient
errors bounded by

    e_j=w_j(epsilon)+2^j(1000 bT+2 bQ), j=1,3,5.      (E3.3)

## 4. A monotone inverse for the hardware, using three odd coefficients

For a centered normal response, put S(n)=n^2-n+1 and
P(n)=3n^4-5n^3+7n^2-5n+3. Direct expansion of the unsquared Snell
formula gives

    c_1=d A(n-1),
    c_3=d A^3(n-1)S(n)/2,
    c_5=d A^5(n-1)P(n)/8.

Consequently

    R=c_1 c_5/c_3^2=P(n)/(2 S(n)^2),
    R'(n)=-(n-1)(n+1)(n^2-3n+1)/(2 S(n)^3)
          >=mu=50025/1815848>0.                     (E3.4)

This is a globally monotone scalar inverse on the entire native glass
interval. The derivative bound uses S<=61/25,
-n^2+3n-1>=29/25, n-1>=3/10 and n+1>=23/10.
After n,

    A=sqrt(2 c_3/[c_1 S(n)]), d=c_1/[A(n-1)].         (E3.5)

These formulas have no division by beam incidence or offset.

For explicit pairwise bounds set

    b1=15 astar, s0=139/100, b3=(417/40) astar^3,
    en=[(2 e1+50 e5)/b3^2+200 e3/b3^3]/mu,
    ea=2 e3/(b1 s0)+12 e1/(b1^2 s0)
                         +(156/5) en/(b1 s0^2),
    eA=ea/(2 astar),
    ed=10 e1/(3 astar)+500 eA/(3 astar^2)
                              +5000 en/(9 astar).    (E3.6)

Then |n'-n|<=en, |A'-A|<=eA and |d'-d|<=ed. To verify these
bounds, both normal hardware triples have c_1>=b1, c_3>=b3,
|c_1|<50, |c_3|<6, |c_5|<2. Apply the product and reciprocal
difference bounds to (E3.4), then (E3.5), and use |S'|<=13/5.
The estimate for n also uses the mean value theorem on its full
native interval. No assumption of a pre-existing close candidate
is used. Native degree errors are at most 64 eA for the wedge and
60 bT for beta, using |A|<=31/100 and pi>3.

All quantities on the right tend to zero as epsilon tends to zero.
For any positive requested coordinate accuracy, the simultaneous
strict inequalities in (E3.2),(E3.6) therefore have a positive error
interval, specified by these elementary expressions. They do not
establish adequacy at a particular instrumental noise allowance.

## 5. Scope

For two axes sharing hardware, only one true axis needs T=Q=0.
The other true axis may have arbitrary native incidence and offset.
Once the first axis confines A,n,d, E2's monotone entering-ray inverse
applies to the other axis: |T|<=1/2 and |X0|/d<=1/2+17/50<9/10
hold for both truth and competitor. For example set

    er=w_2/(50 astar^2)
          +1600[2 eA/(50 astar^3)+ed/(2500 astar^2)],
    ev=epsilon/50+117 ed/2500,
    eT_other=[er+7 en+(945/676)ev]/(111/33800),
    eQ_other=epsilon+200 eT_other+ed/2.               (E3.7)

These follow from E2(R5), the uniform bounds |X0|<=117 and
|c2|<=400/(1/2)^2=1600, and Q=X0-dT. They tend to zero and
include arbitrary incidence on the second axis. The degree error
for its beam angle is at most 60 eT_other.

Thus the seven-unknown inverse has full native physical competitor
coverage when one true axis is centered and normally incident.
There is no small parameter cube around A,n,d, nor any known-incidence
restriction on the competitors. Removing the condition on that one
true axis remains a separate task.

The input is a frozen-slice response error. Neither this theorem nor
its positive small-error interval establishes that the moving finite
record supplies that input, or meets the native 0.001 target.
