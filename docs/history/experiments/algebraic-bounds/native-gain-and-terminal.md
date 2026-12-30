> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/global_joint_exclusion_2026_11_01/algebra/native_gain_and_terminal_README.md)

# Sharper gains and actual-record terminal root margins

These certificates concern the original independent-axis18-parameter prior.
They add necessary inequalities without fixing physical parameters or using
generating values. The imported coupled-vector model is outside their scope.

## Data-independent gain bounds

`native_gain_cap.py` proves the global transfer gain `A<6/5`. On the
amplifying branch, monotonicity reduces the problem to the algebraic incoming
limit `x=1`. Rationalization gives

```
h = 2B + m(1-B^2)
A = [h + sqrt(mh)(1-mB)] / [(B+m)(2-mB)].
```

Here `B=sqrt(n^2-1)` and `m=abs(tan(phi))`. The rectangle
`B in[83/100,3/2], m in[0,13/40]` contains every original native case.
The gain inequality reduces to two strict polynomial inequalities. Exact
outward evaluation proves them on a complete partition with722 leaves.
The zero-face case has gain1; the physical critical normal-root case has gain0.
The proof includes both. No internal travel direction is assumed.

`native_stage_gain_caps.py` combines this argument with the previously
certified outgoing direction bounds. It proves stage caps

```
(G1,G2,G3) = (41/40,16/15,6/5),
G1*G2*G3 = 164/125 = 1.312.
```

The first-stage complete partition has181 leaves, including8 with no
amplifying state; the second has1997 leaves. Their bounds apply at every time
and on either axis. All other native parameters retain their original ranges.

Both sources have128-bit and192-bit exact replay, serialized replay, algebraic
identity controls, and seven certificate tamper controls. The public adapters
are `native_gain_cap.gain_cap(certificate)` and
`native_stage_gain_caps.gain_caps(certificate)`, each invoking complete source
and arithmetic replay. No optical record or fitted candidate enters either
derivation.

## Third normal exit root on the frozen observed record

`terminal_exit_margin.py` binds the actual record with SHA256
`da33d510b57f1dfde1d446942517ed7cc9e345d63e77da4830b936f817ddd2c5`
and its exact stored allowance. It proves, at all200 samples,

```
chi3_X > 2/5,
chi3_Y > 7/50.
```

These are the normalized positive **normal exit roots** of the third physical
prism. They are distinct from outgoing vertical components.

Assuming a smaller root forces a large tangential ray. Reflection gives lower
bounds on both upstream directions. Signed source/position propagation uses
the new gain caps and the appropriate positive or negative distance endpoint.
The last face may have either sign. A direct derivative proves that replacing
its slope by the positive outer cap gives a lower output bound.

The hypothetical small-root cases imply reflected output magnitudes at least
48.843731465381005 forX and99.03811674863132 forY. The compatible observed
radius bounds are42.06204280559939 and95.24035990656135, respectively.
The exact contradiction gaps exceed6.78168 and3.79775.

The source derives and saves the proof before the check script reads the
observation-only fitted candidate. That final retention control confirms the
candidate's third normal roots exceed the new margins at all400 ports. It is
not an initialization or theorem input. Exact replay at128 and192 bits,
serialized replay, signed distance controls, and six tamper controls pass.

Use `terminal_exit_margin.select_ports(record,certificate,indices)` for
validated native-graph bindings. Homogeneous polynomial root variables require
their scale factors. These margins are proved at the actual observed samples;
transferring them to an ordered Taylor homotopy is a separate proof obligation.

The direction, gain, and margin arguments and implementations have independent
mathematical/source reviews. In particular, the actualX terminal margin0.4
transfers along last-prism removal only as the minimum of0.4 and the incoming
vertical margin; the existingX second-stage theorem supplies1/6 there. It
does not justify a0.4 homotopy margin. These improvements alone do not prove a
new cover volume or global recovery.
