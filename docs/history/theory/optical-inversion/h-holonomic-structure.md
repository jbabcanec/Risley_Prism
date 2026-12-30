> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/P2_THEORY_2026_09_28/H_holonomic_structure.md)

# H. A constructive differential operator and Fourier recurrence

2026-09-29. Exact algebraic structure for one prism. No finite inverse
or stability claim follows from the recurrence alone.

## 1. Four-dimensional algebraic function field

For one axis use sigma=sin(beta), B=sqrt(n^2-sigma^2), and z=exp(i gamma).
Write

    s=A(z+z^(-1))/2, W=1-s^2, w=sqrt(W),
    U=1-sigma^2+(sigma^2-B^2)s^2, V=-2sigma B s,
    R=sqrt(U+Vw), q=sigma w+B s,
    b=q w-R s, v=R w+q s, T=B w-sigma s,
    X=d b/v+Q B R/(vT).                                  (H1)

These are the exact one-prism response and branch choices. Over the
field K(z), K=R(A,sigma,B,d,Q), adjoining w and R gives an extension
of degree at most four, spanned by 1,w,R,wR. If a specialization lowers
the degree, use its smaller basis rather than dividing by a vanishing
generic determinant. On a physical interval the selected branch
defines an algebraic function and v,T are not identically zero.

## 2. Constructing an annihilating operator

Let D=z d/dz. Field differentiation is explicit:

    Dw=(DW)/(2W) w,
    DR=[DU+(DV+V DW/(2W))w] R/[2(U+Vw)].                 (H2)

For reduction use w^2=W, R^2=U+Vw and

    1/(U+Vw)=(U-Vw)/(U^2-V^2 W).

The displayed norms are not identically zero for the active native
prism: at s=0, U=1-sigma^2>0. Ordinary field division handles v and T.
Every derivative of X therefore has rational coordinates in the same
basis, with coefficients rational in z and in the displayed physical
parameters.

### Theorem H1

There is a nonzero operator

    L=sum_{j=0}^r p_j(z) D^j, r<=4,

with polynomial p_j in z and coefficients algebraic in the physical
parameters, such that LX=0. It is constructively obtained by forming
the coordinate columns of X,DX,...,D^4X, solving their homogeneous
linear dependence, and clearing denominators and negative powers of z.
In the (A,sigma,B,d,Q) chart the coefficients can be taken polynomial
in the parameters after clearing their denominators as well.

Proof. Five vectors in a vector space of dimension at most four are
dependent. Formulas (H1),(H2) compute them using rational operations.
If the degree is lower, stop at its dimension. Clearing denominators
preserves the identity on its nonempty analytic domain and then
everywhere on the branch by analytic continuation. Choose a nonzero
dependence at the actual specialization; generic cofactors need not
remain nonzero on every exceptional parameter set. QED.

For the y response replace the cosine parameterization by
s=A(z-z^(-1))/(2i); the same proof and degree bound hold.

## 3. The coefficient recurrence

Suppose the physical response has an analytic annulus about |z|=1,
as supplied by C, with Laurent expansion X(z)=sum_l zeta_l z^l.
Write p_j(z)=sum_k p_jk z^k. Then, for every integer l,

    sum_{j,k} p_jk (l-k)^j zeta_(l-k)=0.                (H3)

Proof. Laurent series converge normally on smaller closed annuli,
allowing termwise differentiation a finite number of times. Since
D^j z^(l-k)=(l-k)^j z^(l-k), coefficient extraction in LX=0 gives (H3).
The recurrence has finite width, and its coefficients are polynomial
in l. Its physical-parameter dependence is retained. QED.

## 4. Limits of this result

The bilateral Laurent function X(z) is algebraic. One must not infer
that the **one-sided** generating series sum_{l>=0} zeta_l z^l is
algebraic merely by discarding negative powers. That implication
requires a separate argument and is not used here.

The operator depends on unknown hardware. Its recurrence does not
identify that hardware just because a finite number of coefficients
are available. One still needs a proved finite identifying set and a
stable inverse on the physical parameter family; singular leading
coefficients also prevent an automatic forward recurrence at all l.
No such identification or explicit modulus is established in this note.

The averages are exactly periods, for example

    mean(X)=(1/(2 pi i)) integral_{|z|=1} X(z) dz/z,
    mean(X^2)=(1/(2 pi i)) integral_{|z|=1} X(z)^2 dz/z.

Algebraicity of the integrands does not imply elementary or algebraic
closed forms for these periods. At normal incidence and Q=0, parity
gives mean(X)=0 exactly, while mean(X^2)=d^2 mean(t^2). A general useful
closed-form invariant inverse remains open.
