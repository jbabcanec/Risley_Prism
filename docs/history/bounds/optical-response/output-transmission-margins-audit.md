> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/OUTPUT_TRANSMISSION_MARGINS_INDEPENDENT_AUDIT_2026_09_27.md)

# Independent audit of the output-to-transmission margins

Date: 2026-09-27. Audited source:
`risley_lattice/output_transmission_margins_2026_09_27.py` and
`OUTPUT_TRANSMISSION_MARGINS_2026_09_27.md`.

Verdict: both global output/root inequalities follow from the retained
whole-prior optical equations. The constants and signs are correct. The
implementation source-checks and preserves the original equations, guards,
coordinate order, native prior descriptors, and output mapping; it also
accepts valid constraint-preserving composed graphs with tighter bounds.
No root margin is assumed, and no observed record is instantiated.

For the second root put `e=E2`, `U=|u2|`, and `c=237/250`. In the branch
`e<=1/20`, the root and unit relations imply `U>=c(1−e)`. Consequently
`B3<25/16` and `U>1/2`. Since `|u3−u2|<=|m3|C3<1/2`, the signs of
`u2` and `u3` agree. This argument handles either horizontal sign.

With `T=sign(u2)*u3/t3>0`, the exact tangential relation gives

```
f(T)=(T−1/3)/sqrt(1+T²) >= c−25/48−c*e.
```

The comparison `f(9/10)<c−25/48` is verified by squaring positive sides.
For `0<=T<=9/10`, the numerator in
`f'(T)=(1+T/3)/(1+T²)^(3/2)` is at least one and
`(181/100)^3<25/4`; hence `f'(T)>2/5`. Integration, or the direct case
`T>=9/10`, yields `T>=9/10−(5c/2)e`. This lower bound remains positive
through the entire small-root branch, justifying multiplication by `d>=50`.

The grouped output has a nonnegative same-sign middle transfer term.
Bounding only its upstream nuisance gives

```
|Y| >= 45−[125*c+(11/8)*(1000/63)*(13039/320)]*E2
     = 45−(4063517/4032)*E2.
```

For `e>=1/20`, the inequality is automatic because its right-hand side is
negative. Thus this proof covers the whole domain; it does not restrict
attention to small roots. At `E2=0`, it implies `|Y|>=45` rather than
deleting that branch.

For the terminal root, the exact output factorization bounds its nuisance
position by `115521/512`; `B3/D3<=5/3` gives `M=192535/512`.
Combining `d|u3|<=|Y|t3+M E3`, `t3<=|u3|/3+E3`, and
`1<=|u3|+t3` gives

```
(150+4M)E3+3|Y|E3+|Y| >=150.
```

The only informative derivation case is `|Y|<150,E3<1`; the complementary
cases satisfy the final inequality immediately. Thus no division by a
possibly zero root or output is hidden. For a justified model-output cap
`|Y|<=R`, the stated root bounds follow by adding `R−|Y|` times positive
factors. They are necessary consequences, not inserted assumptions.
Absolute output is measured in the canonical coordinates; recentering data
would change the premise. Abstract scalar radius examples are hypotheses,
not observed or claimed-attainable scan records.

The implementation introduces the exact logical graph `W²=Y²,W>=0`.
The closed root guard retains `W=0`, and its interval is the correct
absolute-value image of the full source output interval. Every selected
port adds one variable, one equality, and three closed inequalities.
Verification reconstructs these relations from the actual source and
compares complete content fingerprints. Altered rows with a self-consistent
forged fingerprint are rejected. The complete source cell must contain any
child; source enlargement on hardware or output coordinates is refused.
Caps or invalid data return unresolved without a replacement graph.

The source proof recognizes the exact stock original graph even inside a
larger supplied extension. Required original rows must remain exact and
every original bound may only tighten. Stored-binary native glass endpoints
and prior descriptors are checked against the stock builder rather than
replaced by decimal endpoints. Extra supplied equations and guards remain
in the result. This is retention relative to the caller's supplied source
cell; a pre-narrowed cell is not silently widened back to the entire prior.

The review covers the logical graph and contractor interface. The inherited
numerical witness evaluator rejects square-root operands equal to zero;
it is therefore not a verified evaluator for the new absolute-value
auxiliary at `Y=0`. No such evaluator is invoked or claimed by this module.
That diagnostic limitation does not remove `W=0` from its closed polynomial
graph.

The independent control is
`experiments/output_transmission_margins_independent_audit_2026_09_27.py`.
Its report, with exact source hashes, is
`experiments/results/constructive_turbo_2026_09_27/output_transmission_margins_independent_audit.json`.
It checks scalar proof constants, both amplitude consequences, both axes,
actual composed-source acceptance, all18 retention, native-bound changes,
source mutations, namespace collisions, complete local-cell scope,
singleton children, forged content, malformed certificates, and caps.
There are no optical observations, physical state evaluations, forward calls,
graph contractions, or inverse trials. No inverse uniqueness, parameter
accuracy, physical-existence, or runtime guarantee is supplied.
