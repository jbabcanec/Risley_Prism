# A bounded integer direction for an arbitrary finite window

[Compiler and construction](equations.py) · [Independent checks](test_equations.py) · [Phase lattice arithmetic](arc.py)

**Research draft.** A single signed integer vector and a continuously variable arc can approximate an arbitrary real direction observed for any finite duration. In dimensions up to three, the necessary worst-case integer height has the same exponent as the length of the best unrestricted phase-arc replacement. The compiler can therefore ask one exact question about all bounded directions simultaneously. It performs no search through individual rate ratios.

## 1. Integer direction theorem

Use the Euclidean quotient metric on the flat torus. Write \(A(u)=\{s u\bmod\mathbb Z^d:0\le s\le1\}\), and \(H\) for symmetric Hausdorff distance. For \(1\le d\le3\), \(u\in\mathbb R^d\) and \(0<\delta\le1\), there exist \(m\in\mathbb Z^d\) and \(b>0\) such that

\[
 H(A(u),A(m/b))\le\delta,\qquad
 \|m\|_2\le45(24/\delta)^{d-1}.
\]

The replacement need not keep the endpoint, temporal order, individual signs or speed ratios. A common initial phase can be added. With rational inputs the [construction](equations.py) uses rational arithmetic, integer square roots and standard LLL reduction on at most three vectors. Its output scale \(1/b\) is rational. The theorem itself allows real inputs. It is independent of any optical model.

There is a simple fallback with a worse exponent. Apply the real-advance bound in [arc.py](arc.py) with error \(\delta/2\). Round each component of that replacement times \(L=\lceil\sqrt d/\delta\rceil\) to an integer and divide by \(L\). Paired at the same progress the additional error is at most \(\delta/2\), but the resulting integer height can grow as \(\delta^{-d}\). The argument below removes a full power of inverse precision.

### 1.1 A covering estimate

Use \(\varepsilon=\delta/2\) and \(K=4/\varepsilon\). Let \(V\) be a rational subspace of dimension \(f\), \(\Lambda=V\cap\mathbb Z^d\), \(D\) its covolume in \(V\), and \(\Lambda^*\) its intrinsic dual. Let \(w\perp V\), \(a\in V\), and set

\[
 h=\max(1,2\|w\|/\varepsilon),\quad
 Q(\ell)=\|\ell\|^2/K^2+(\ell\cdot a)^2/(16h^2).
\]

Suppose the first vector in a reduced basis of the dual for \(Q\) has squared norm at least one. Use Lovász parameter \(3/4\) and size reduction to \(1/2\). The squared Gram–Schmidt lengths are then at least \(1,1/2,1/4\), retaining only the entries for the actual dimension. Let

\[
 U(w,V)=\{s w + y\bmod\mathbb Z^d:0\le s\le1,\ y\in V\}.
\]

The arc \(A(w+a)\) lies in \(U(w,V)\) and is \(\varepsilon\)-dense there. Indeed, for every \(v\in V\) there exists \(z\in\Lambda\) with

\[
 K^2\|v-z-t a\|^2+16h^2t^2\le7/4
\]

for some real \(t\). To verify this, represent \(Q\) by the positive matrix \(M=K^{-2}I+aa^\top/(16h^2)\) on \(V\). The minimum of the displayed left side over \(t\) is \((v-z)^\top M^{-1}(v-z)\), by completing the square. Denote the reduced dual vectors by \(\ell_i\), their \(Q\)-orthogonalizations by \(g_i\) and their Euclidean reciprocal basis in the primal lattice by \(c_i\). Choose the integer coefficients of \(z=\sum n_i c_i\) in increasing order so that \(|g_i\cdot(v-z)|\le1/2\). This works because \(g_i\cdot c_i=1\) and later basis vectors leave that scalar unchanged. The squared inverse-metric norm equals \(\sum_i(g_i\cdot(v-z))^2/Q(g_i)\le(1+2+4)/4\).

For a desired \(s_0w+y\), select an interval of length \(1/h\) in \([0,1]\) containing \(s_0\), with midpoint \(s_c\). Use \(v=y-s_c a\). Then \(|t|\le1/(2h)\) and the error in \(V\) at \(s_c+t\) is at most \(2/K=\varepsilon/2\). The drift of \(w\) is at most \(\|w\|/h\le\varepsilon/2\). Both ends of the window are included. In dimension zero the assertion follows immediately.

### 1.2 A scale that is paid for by the first cut

Start with \(V=\mathbb R^d\), its unit lattice, \(w=0\), \(a=u\), \(h=D=1\). At each step use \(w=\operatorname{proj}_{V^\perp} u\) and \(a=u-w\). Let

\[
 q^2=\min(1,Q_0(\ell_1))
\]

where the subscript zero indicates the **initial** reduced basis and metric. This \(q\) is retained at all later stages. At any stage with a first reduced vector \(\ell\) of squared length at most one, replace \(V\) by \(V\cap\ell^\perp\). The new integer lattice has as a basis the reciprocal basis with its first member deleted. This follows directly from \(\ell\cdot c_j=\mathbf1_{j=1}\). Its covolume is \(D'=D\|\ell\|\), since the old planes normal to \(\ell\) are spaced by \(1/\|\ell\|\). Also \(D\ge1\) by the integer Gram determinant, with \(D=1\) in dimension zero.

The projection \(w\) gains the component of \(a\) along \(\ell\), giving

\[
 h'D'\le hD\|\ell\|+2D|\ell\cdot a|/\varepsilon.
\]

For the first cut the two bounds are \(Kq\) and \(4q\) on the length and absolute scalar product, respectively. At subsequent cuts they are \(K\) and \(4h\). If no cut occurs then \(q=1\). Thus after \(r=d-f\) cuts

\[
 hD\le q(12/\varepsilon)^r.
\]

Stop when \(f=0\) or the first reduced squared length exceeds one. Section 1.1 gives the coverage of \(U(w,V)\) by \(A(u)\).

### 1.3 Rounding the slow component

Return to the initial dual basis and metric. Its squared orthogonalized lengths are at least \(q^2,q^2/2,q^2/4\). Put \(B=\lceil1/q\rceil\). Apply the same nearest-plane construction to \(Bu\) in the initial lattice. This yields \(z\in\mathbb Z^d\) and

\[
 b=B+\frac{(z-Bu)\cdot u}{\|u\|^2+16/K^2},\qquad
 K^2\|z-bu\|^2+16(b-B)^2\le7/(4q^2).
\]

In particular \(1/(2q)\le b\le5/(2q)\) and \(\|z-bu\|\le 2/(Kq)\le b\varepsilon\). The slow projection \(w'=\operatorname{proj}_{V^\perp}(z/b)\) therefore has error at most \(\varepsilon\) relative to \(w\). Set \(h'=\max(1,2\|w'\|/\varepsilon)\le 3h\). If \(f=0\), take \(m=z\).

### 1.4 Lifting the fast component in a fixed coset

For \(f>0\), choose a Euclidean reduced basis \(v_i\) of \(\Lambda\). The projection of \(z\) onto \(V\) has coefficients \(\alpha_i\) in this basis. Change each by an integer to obtain \(s_i\), in order, where

\[
 M_0=\lceil12bh\rceil,\qquad R_i=\lfloor K\|v_i\|\rfloor,\qquad
 L_i=M_0+\sum_{j<i} R_j s_j,\qquad s_i=\alpha_i+\lceil L_i-\alpha_i\rceil .
\]

Then \(m=z+\sum_i(s_i-\alpha_i)v_i\) is integral and \(m/b=w'+a'\) with \(a'\in V\). For every nonzero dual vector of length at most \(K\), its integer digits \(\ell\cdot v_i\) have absolute values at most \(R_i\). The last nonzero digit dominates all earlier terms, giving \(|\ell\cdot a'|\ge M_0/b\ge4h'\). Longer dual vectors already have squared metric length above one. Section 1.1 applies to the new arc as well.

The two saturations \(U(w,V)\) and \(U(w',V)\) are within \(\varepsilon\) by matching the same progress and the same point in \(V\). Each arc is contained in its own saturation and the other arc covers its own saturation to within \(\varepsilon\). The two-way bound is \(2\varepsilon\), with just **one** covering error in each direction.

### 1.5 Height and sharpness

The slow contribution to \(\|m\|\) is bounded by \(b(\|w\|+\varepsilon)\le (15/4)\varepsilon h/q\). With no fast space this is at most \(45(12/\varepsilon)^{d-1}\). Otherwise it is at most \((15/4)(12/\varepsilon)^{d-1}\). Because \(s_i<L_i+1\), induction and telescoping give

\[
 \left\|\sum s_i v_i\right\|
 \le \frac{M_0+1}{K}\left[\prod(1+K\|v_i\|)-1\right].
\]

Here \(M_0+1\le32h/q\), \(K\ge4\), and each integer vector has length at least one. For these dimensions the Euclidean LLL product bound \(\prod\|v_i\|\le2^{f(f-1)/4} D\) follows directly from size reduction and the ratio of consecutive orthogonalized squared norms. Indeed the squared norm of basis vector \(i\) is at most \(2^{i-1}\) times its own orthogonalized squared norm. Substitution gives the fast contribution at most

\[
 32(5/4)^f 2^{f(f-1)/4}3^{1-f}(12/\varepsilon)^{d-1}
 \le40(12/\varepsilon)^{d-1}.
\]

This proves the claimed bound. For rational data, \(q^2,h^2\) suffice for all comparisons and square-root roundings. The reduction uses at most \(d\) nontrivial cuts. The first cut's factor \(q\) cancels the inverse factor spent on the scale \(b\).

The power \(d-1\) is sharp for integer direction height in phase space. Arcs can be made \(\delta\)-dense in the entire torus by Section 1.4 with the coordinate basis and zero drift. Any replacement within \(\delta\) of such an arc is \(2\delta\)-dense. A partial orbit in direction \(m\) is a subset of its complete orbit, which is the projection of a segment of length \(\|m\|\). A radius-\(2\delta\) tube around that segment has volume at most \(C_d(\|m\|\delta^{d-1}+\delta^d)\). Projection cannot increase volume, and the torus has unit volume. This proves a worst-case lower bound of order \(\delta^{1-d}\). The optical map can collapse directions, so this does not imply a screen-space lower bound.

## 2. One real-algebraic question for every direction up to a height

An observation is the **whole continuous trace**, tested against all foreground points in both Euclidean Hausdorff directions. The origin is free through one translation shared by all constraints. Duration is free, and there is no positive lower bound on the magnitude of a nonzero rate. Any finite advance is realizable kinematically by increasing duration to respect the upper rate limit of 3.5 turns per second. Hardware, motor phases, signs and optical slot order stay common throughout a trial.

Fix an integer bound \(M\ge0\). The unknown rates are proportional to one signed integer triple \(m\) with \(\max_i|m_i|\le M\). The stationary case is included. Arbitrary windows on that direction are exactly the family

\[
 |z|^2=1,\qquad \operatorname{Re}z\ge c_0,\qquad
 -1\le c_0\le1,\qquad u_i(z)=a_i z^{m_i}.
\]

Here \(a_i\) is a **midpoint** face slope vector in complex notation. The midpoint phase absorbs the rotation preceding the window. A shorter-than-one-period arc can be centered about 1, and a window of at least one period sweeps the whole unit circle. The extreme cuts give a single stationary phase or the whole circle. Any negative power uses conjugation. For one active wedge the direction \((1,1,1)\) loses nothing because flat plates have no phase dependence. A prescribed direction includes a zero common speed under this convention.

Every slot has its own sign and magnitude bits, existentially chosen **outside** the query on \(z\). Repeated squaring constructs \(z^{2^j}\) once at the queried angle. The same global digits determine which factors multiply each slope. Equal instantaneous phases, equal speeds, zero components, repeated frequencies and either sense of rotation are supported. The per-slot bound is on direction height, independent of how often the orbit was repeated. The bound is enforced by an inequality on the magnitude, including when \(M+1\) is not a power of two.

Let \(G(z)\) be the translated physical spot, and write \(V(z)\) for strict physical traversal. For a finite nonempty target \(P\) and allowance \(E\), the outer hardware variables must satisfy

\[
 \forall z\text{ in the arc}\quad V(z)\ \land\
   \bigvee_{p\in P}\|G(z)-p\|^2\le E^2,
\qquad
 \bigwedge_{p\in P}\exists z\text{ in the arc}\quad
   V(z)\land\|G(z)-p\|^2\le E^2.
\]

For compactness the second clause quantifies a real point with a finite membership predicate. All instantaneous physical variables are local existential variables. The guards select a unique branch. Quantifier elimination over the reals decides this feasibility question exactly for any finite height. The command line option **--direction-bound M** uses the requested tolerance \(E=e\). The option **--direction** takes a particular signed triple, in optical order.

### Exact optics and the four geometry variables

At a stage let \(p,q\) be the incoming transverse position and momentum, \(u\) the face slope vector, \(n\) the refractive index and \(G\) the next nominal gap. The graph enforces

\[
 h^2=n^2-\|q\|^2,\quad i=h-u\cdot q,\quad
 d^2=i^2-(1+\|u\|^2)(n^2-1),\quad
 (i+d)\kappa=n^2-1,\quad z_a=h-\kappa ,
\]
\[
 iL=3+u\cdot p,\quad b=p+Lq,\quad z_a A=G-u\cdot b,\quad
 q'=q+\kappa u,\quad p'=b+Aq'.
\]

All of \(h,i,d,z_a,L,A\) must be positive. The source enters at \(p=b_0+6t\), \(q=t/\sqrt{1+\|t\|^2}\). For fixed angular data, the geometry variables \(b_{0x}, b_{0y},G_{12}=G_{23}\) and the final screen distance enter affinely in positions and travel guards. The additional translation affects only the output. The compiler retains the physical slot order.

For squared face tangent \(r\), the polynomial inequalities \(0\le r\le1\) and \(5(1-r)^2\ge4\) impose the 18° cap exactly. On \(|t_j|\le1/25\), the inequality \(\operatorname{Re}(1+i t_j)^{45}\ge0\) selects exactly the 2° cap on each launch slope. The index interval is \([1,31/20]\). A unit-index wedge can be flattened without changing its spot because the kick vanishes and the two flights have fixed total axial displacement. Zero-slope glass plates remain available. Require at least one active wedge and at most the requested number, counting stationary wedges with positive slope and index above one.

### Free real ratios with a specified gap

Set \(\rho=\min(1/100,\eta/20000)\), \(\delta=\rho/7\), with distances in millimetres. For a ceiling of \(k\) active wedges choose

\[
 M=\left\lceil45(24/\delta)^{k-1}\right\rceil .
\]

The integer direction theorem applies to the active coordinates only. Its torus error changes each unit face direction by at most \(2\pi\delta<\rho\). Apply the December transfer lemma in [Wedge_Solvability.tex](../realizability_2026_12_22/Wedge_Solvability.tex) with [rational bound checks](../realizability_2026_12_22/check_transfer.py). Multiplying the slot tangents by \(1-5\rho,1-32\rho,1-50\rho\) restores strict traversal for each new phase and changes a matched spot by at most \(20000\rho\le\eta\). The same multipliers work for every match in both directions. The count is unchanged.

Thus an original scanner at \(e\) implies a bounded-direction scanner at \(e+\eta\). Conversely **every satisfying bounded-direction model already describes a continuous physical arc**, with no further contraction. The option **--direction-bound auto** checks the latter at \(E=e+\eta\) when \(k=2,3\). UNSAT then excludes the original \(e\) problem, and SAT realizes the relaxed tolerance. For \(k=1\) the compiler uses the exact unrestricted one-wedge arc directly. A positive result at \(E=e\) for any manually chosen finite bound is an exact existence result even for free ratios. A negative result there excludes only the chosen bounded class.

An alternative consequence concerns the optimal error. Write \(F_k\) for the infimum over the full prior with at most \(k\) active slots and \(F_{k,M}\) for the bounded-direction infimum. The argument proves

\[
 F_{k,M}-\eta\le F_k\le F_{k,M}.
\]

The bounded-direction threshold and whether its endpoint is attained are real-algebraic questions. Strict travel can matter at the endpoint. If the two thresholds are separated from the requested allowance by a positive margin, sufficiently fine bounds decide it. The limit equality case for unrestricted higher counts needs a separate argument.

### Alternative encoding and complexity

Without either direction option the compiler retains the earlier binary **time-index** formulation for multiple wedges. Each slot chooses one shared unit rotation step with chord length at most \(\rho_0=\min(1/100,\eta/40000)\). Compress the real phase arc at \(\rho_0/14\) using [arc.py](arc.py). Choose \(2^j-1\) intervals at least \(14W/\rho_0\) where \(W=6(168/\rho_0)^{k-1}\). The nodes approximate the original phase set within \(\rho_0/7\). The first transfer gives node validity and error at most \(e+\eta/2\). Conversely interpolation by the constant signed short step changes each direction from the preceding node by at most \(\rho_0\). Another transfer gives a continuous scanner at \(e+\eta\). This second transfer is unnecessary in the integer-direction method.

For \(k=3\) and \(\eta=0.01\) mm the automatic integer bound is 5,080,320,000,000,000,000. Its magnitude uses 63 bits per slot, plus one sign each. The time-index alternative uses an 87-bit index. These measure different variables. Neither size predicts decision time. The signed-direction compiler uses \(O(\log(M+2))\) shared powers, Boolean selections and auxiliary reals. The actual text includes the bit weights, so it has polynomial size in \(\log(M+2)\) and the target description.

There is also a fixed-dimensional decision argument. Instead of binary variables, constrain each of three real exponent variables \(y\) by \(\prod_{j=-M}^{M}(y-j)=0\). With \(L_j\) the Lagrange cardinal polynomials on these integers, evaluate the signed power by the real and imaginary parts of

\[
 \sum_{j=-M}^M L_j(y)(x+i\,\operatorname{sgn}(j)s)^{|j|},\qquad x^2+s^2=1.
\]

The zero term uses the constant one. Each exponent and all arc powers are now described by expanded polynomials of degree \(O(M+1)\). Their coefficient bit lengths are \(O((M+1)\log(M+2))\) because products of at most \(2M\) linear factors suffice and the interpolation denominators divide \((2M)!\). Keep the number of quantified variables fixed by using a real target pair with a finite membership test. The optical graph then adds a constant number of local variables. Fixed-dimensional real quantifier elimination takes time polynomial in the numerical height and the input length, with potentially very large exponents. This gives a polynomial bound in numerical inverse slack for free-ratio gap decision. The compact SMT text need not attain that runtime. No efficient uniformly exact zero-gap decision for arbitrary real ratios follows.

## 3. Run the compiler or bounded backend

Use a nonempty JSON array of coordinate pairs in millimetres. Coordinates may be integers, decimals or rational strings. The commands below run from the Wedge root.

~~~powershell
python -B -S -m research.full18.window_inverse_2026_12_22.equations points.json --eps .1 --at-most 3 --direction-bound 20
python -B -S -m research.full18.window_inverse_2026_12_22.smt points.json --eps .1 --at-most 3 --direction-bound 20 --budget-ms 1500
python -B -S -m research.full18.window_inverse_2026_12_22.smt points.json --eps .1 --eta .01 --at-most 3 --direction-bound auto --budget-ms 1500
python -B -S -m research.full18.window_inverse_2026_12_22.smt points.json --eps .1 --scanner scanner.json --budget-ms 3000
python -B -S -m unittest research.full18.window_inverse_2026_12_22.test_equations -v
~~~

The compiler uses the Python standard library plus project modules. The optional [runner](smt.py) launches the project's isolated Z3 executable in a child process and supplies both a solver timeout and an external process deadline. Process setup and termination can add some overhead. A missing executable, malformed output, interruption or exhausted budget gives UNKNOWN. The result includes the generated formula digest, observed version when available and the logical comparison allowances. SAT and UNSAT are solver reports. There is no independent solver-proof replay. On the development machine the unrestricted hardware queries with fixed direction, unknown bounded direction, automatic height and binary time index all returned UNKNOWN on a short 800 ms budget in an integration check. A compact equation system still requires a difficult quantified decision.

### Exact fixed-chart verification

For rational settings, integer directions, rational cut and rational translation, **--scanner** removes the outer hardware search. The checker evaluates a family of quantifier-free nonlinear real queries using two process batches. One budget covers the checks. The input fields are given below for a reproducible boundary test.

~~~json
{
  "direction": [0, 0, 1],
  "cut": "7/25",
  "home": [[0, 0], [0, 0], ["40/501", 0]],
  "indices": [1, 1, "3/2"],
  "screen": 40,
  "gap": 3,
  "tilt": [0, 0],
  "source": [0, 0],
  "shift": [0, 0]
}
~~~

Face vectors in **home** are signed two-component midpoint slopes, one per physical slot. The shift is added to every modeled point. Tilt entries are launch tangents. The cut is the cosine of the common phase half-width. All three slots are included in **direction**, even if some faces are flat.

First ask whether any phase has a first failed guard. Each of the 18 guard queries asserts **only the valid prefix** of the ray construction and the failure inequality. The six quantities per stage are the glass radicand, incidence, transmitted radicand, outgoing axial momentum, glass numerator and air numerator. The source has a unique positive axial solution. By induction each subsequent successful guard enables that stage of the unique real ray. Enforcing later equations after a failed guard could falsely hide a failure.

Once all guard queries are UNSAT, a further query looks for a valid spot outside every closed target disk. It must be UNSAT. Each target then needs a SAT query with some valid phase inside its own disk. These are exact predicates, including equality. PASS and FAIL report the backend outcomes. An incomplete run can give UNKNOWN.

**Independent boundary check.** The example has first two inactive slots and last-slot slope \(40/501\) with index \(3/2\). Its transmitted radical is \(499/501\), producing a circle of radius \(R=4000/2499\) mm. The target contains the two endpoints \((7R/25,\pm24R/25)\). Every point on the arc is closest to the endpoint in the same half-plane. Its distance from that endpoint grows to the midpoint, where it reaches

\[
 \sqrt{2R^2(1-7/25)}=6R/5=1600/833\text{ mm}.
\]

The reverse distance is zero. With Z3 5.1.0, the fixed-chart checker returned PASS at this exact allowance, FAIL on the trajectory at \(10^{-14}\) mm less, and FAIL on the reverse check after adding a distant target. A separate invalid-flight test caught the first-stage air guard. These are checks of equality, signs, and both logical directions.

The [tests](test_equations.py) also evaluate the emitted local equations with a high-precision direct vector Snell solution for signed powers and all permutations of three distinct optical slots. This comparison uses the positive outgoing axial solution from conservation of tangential momentum independently of the compiler's kick expression. All nine combinations of ambient and retained fast dimensions occur in the lattice tests. Actual Z3 parsing and execution tests are conditional on the isolated package being available.
