> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/SEVEN_DEGREE_COVARIANCE_SOURCE_2026_09_27.md)

# Original symbolic source for the seven-degree covariance test

This compiler supplies the actual canonical expressions required by the
generic covariance certificate. It does not evaluate an optical point,
observation, derivative enclosure or inverse criterion. The v9 source
coefficient compiler and all earlier evidence remain unchanged.

## Coordinates and derivative identity

The transformed physical input is a_j=tan(ax_j). The wedge coordinate used
by the moment equations is v_j=c_j A_j, where

    A_j=a_j/sqrt(1+a_j^2),   c_j>0 fixed,
    d a_j/d v_j=(1+a_j^2)^(3/2)/c_j.

The fourteen original nonlinear inputs and the four native affine inputs
(distance, gap, source X, source Y) remain symbolic. Hardware, rotors and
source positions are held fixed in the wedge partial derivatives. Since
distance is also fixed, holding physical source p fixed is equivalent to
holding normalized source z=p/d fixed. An outer interval domain may contain
many hardware/rotor fibers; the partial derivative has this meaning in each.

For a selected sample/axis, exact source coefficients reconstruct

    F=beta+A_distance*d+A_gap*gap+A_sourceX*pX+A_sourceY*pY,
    G=F_p_axis=A_source_axis,
    Bflat=(6+2gap)*tan(beam)+3 sum_i a0/sqrt(n_i^2-a0^2),
    a0=tan(beam)/sqrt(1+tan(beam)^2).

There is no final-distance beam term in Bflat. Let

    W=atan((F-Bflat)/d),
    S=G/(1+((F-Bflat)/d)^2),
    r_j=F_a_j*(1+a_j^2)^(3/2)/(d*c_j*G).

Then W_z=S and W_vj=S*r_j exactly. No atan value is needed to express
these derivatives. The axiswise positive source gain is supplied by the
seven-degree branch theorem, while any future numerical evaluator must
still verify its actual denominators and intervals without overriding them
with theorem metadata.

The moment test uses the three cosine rotors for X or sine rotors for Y.
Unit rotors are rebuilt from the actual rational step and phase variables.
They are never computed as (a_j*u_j)/a_j, so zero wedges remain admitted.
The source identities imply r_j=kappa_j*u_j even at a zero sampled rotor;
the compiler never divides by u_j either.

## Exact symbolic derivatives and source binding

Forward chain rules construct the three wedge partials of the actual affine
coefficient outputs. The original immutable coefficient DAG stays as the
complete prefix, including both axes and unused source domains. Derivative
work is restricted to ancestors of selected coefficient outputs. Only
literal rational zero/one simplification occurs; there is no optical value
substitution, derivative sampling or numerical branch choice. A square-root
derivative introduces an inverse of its original root only when the partial
is nonzero. Original seven-degree roots are strictly positive.

The declaration binds the canonical source, physical axis, ordered sample
indices, exact fixed wedge scales, source coefficient associations, coordinate
chain rule and all eighteen inputs. The nonlinear domain is the source box
intersected with the seven-degree rational outer domain. The full native
four-variable affine box is retained as an outer fiber. Narrower source
affine bounds and added constraints remain source obligations. Neither an
outer-domain calculation nor a symbolic declaration establishes native angle
membership or physical existence.

Replay freshly reconstructs the source and derivative program and compares
canonical digests as well as values, rejecting Boolean/integer aliases.
Changing a source, scale, axis or selected row cannot reuse the old program.
Source fingerprints are checked again at the end of construction. A node
cap returns unresolved with no derivative program.

## What remains to prove

The sample outputs have the generic kernel's exact format (u,S,r). The
source binding proves their interpretation; it does not prove that either
source-clipping endpoint matrix has a positive margin. Nor does it establish
a Lipschitz upper bound, deterministic feature-fit existence or a global
inverse. Such numerical optical gates have not been executed. These
expressions are not integrated into the frozen v7 covering controller.

Generic derivative controls use a separate elementary radical/rational
function. Actual optical controls are symbolic, with all optical numerical
entrypoints patched to fail. The full200 source compilation is a construction
check rather than evidence of useful optical interval widths. The conditional
five-degree inverse and the unresolved seven-degree/full18 goals are unchanged.
