> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/global_joint_exclusion_2026_11_01/algebra/native_direction_README.md)

# Native all-time direction bounds

`native_direction_caps.py` proves bounds over the original independent-axis
18-parameter prior, for either axis at every time. It reads no optical record,
candidate, or generating parameters. The coupled-vector model is outside this
proof's scope.

The first prism's entire outward comparison rectangle is physical. Its exact
incoming and projected-face caps enclose `sin(25 degrees)` and
`sin(18 degrees)`. Before optimizing the outgoing direction, the certificate
establishes a positive entry normal, transmission, and a conservative outgoing
vertical margin greater than `0.02625` over that whole rectangle. Monotonicity
then reduces the maximum to one exact corner. Its outgoing horizontal upper
bound is `0.7933067027298607`, strictly below `4/5`.

For the second prism, the positive critical face is

```
phi_c(x,n) = asin(1/n) - asin(x/n),
sin(phi_c) = (sqrt(n*n-x*x) - x*sqrt(n*n-1))/(n*n).
```

It decreases with incoming horizontal component and index. The complete domain
has `n*n > 1+x*x`, which also proves `0 < phi_c < pi/2`. The outgoing angle
increases along the retained transmitted branch up to `pi/2-phi_c` at its
critical endpoint. Reflection handles the negative endpoint. Evaluating the
outward corner `x=4/5, n=1801/1000` gives a critical-face sine lower bound
greater than `0.1280291259539829`. Consequently:

- The second outgoing vertical component is strictly greater than `1/8`.
- Its absolute horizontal component is at most `0.9917704083644859`, strictly
  below the simple rational cap `124/125`.
- The second **normal exit root** retains lower bound zero. Critical exit
  states have not been removed by assuming a positive normal-root margin.

The certificate includes original native intervals and source hashes. Use
`verify(certificate)` or `clip_caps(certificate)` to replay it. The latter
returns `(None, 4/5, 124/125, None)` for the four ordered ray prefixes.

To tighten existing signed increment bounds `f1,f2,f3`, use the actual bound
expressions

```
C0 = signed beam horizontal component
C1 = min(C0 + f1, 4/5)
C2 = min(C1 + f2, 124/125)
C3 = C2 + f3.
```

Each remains an upper bound for the corresponding actual signed ray. These
expressions may replace the old loose prefixes in the separate-prefix
observation necessities. Do not impose `old_Bj <= physical_cap`: an upper-bound
expression can exceed a physical cap without contradicting the underlying
ray. The exact minimum can be compiled as `(a+b-abs(a-b))/2` with no additional
decision variables.

The controls replay at128 and192 dyadic bits, check the critical identities at
15 rational control points, reject six altered certificates, and verify the
serialized artifact. The rational controls check implementation identities;
the monotonicity argument establishes the whole-prior result. An independent
mathematical review found no omitted sign or critical branch.

This is a necessary physical restriction ready for native graph integration.
It does not itself prove a new excluded cover volume or global recovery.
