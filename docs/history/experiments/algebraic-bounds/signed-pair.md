> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/global_joint_exclusion_2026_11_01/algebra/signed_pair_README.md)

# Opposing first-pair collision continuation

The independent-axis X model now has a complete conditional regularity theorem for the **first two physical prisms**. Their native wedges have opposite signs, and their cosine-rotor phase separation after signed-speed conjugation is at most 72 degrees. All original wedge magnitudes up to 18 degrees, glass indices, beam/source and geometry ranges remain free.

The theorem proves, throughout the common-phase torus,

- second normalized normal exit root `E2 > 1/3`;
- second outgoing horizontal component `|u2| < 81/100`;
- second outgoing vertical component `v2 > 29/50`.

Both joint and independent reductions of the two wedge magnitudes preserve these bounds. The theorem does not assert that an arbitrary third prism is transmitted. For a compatible actual X sample, its separately proved `E3 > 2/5` combines with `v2 > 29/50` to retain `E3 >= 2/5` along last-prism removal. After that prism is flat, its exit root equals the second outgoing vertical component.

For the frozen 200-sample exact `k/20` record, all native phases remain in `[-18,18]` degrees. The sufficient speed condition is `|N2-sigma*N1| <= 1/100` for either `sigma=-1` or `sigma=+1`, because the phase separation is at most `36 + 360*(1/100)*(199/20) = 71.82` degrees. A grid cell merely touching this speed region is not covered in full. The record wrapper rejects detuning `3/100`; complementary speed, phase and wedge-sign regions must remain retained. The theorem is not transferred to prisms 2–3, the nonadjacent pair, or Y sine rotors.

The proof reduces the maximum to one-dimensional comparisons. Negative projected faces can be set to zero when forming an upper bound. Single positive faces are covered by `(S,0)` and `(0,S)`, where `S=sin(18 degrees)`. If both opposing cosine faces are positive, they straddle a rotor zero and are bounded by

```
s1 = S*sin(alpha),
s2 = S*sin(72 degrees-alpha),  0 <= alpha <= 72 degrees.
```

An exact 110-leaf cover proves the required bounds. It first bounds the second transmitted sine without assuming second-stage transmission. The resulting root and forward margins establish physicality before outgoing-ray monotonicity is used. Reflection supplies the negative bound. The proof replays at 128 and 192 bits; eight scope/tamper controls pass. Its source and certificate were independently audited.

Files: `signed_first_pair_margin.py`, `signed_first_pair_margin_certificate.json`, `signed_first_pair_margin_region.json`, and `signed_first_pair_margin_controls.json`.

The first attempted finite-frequency use was a two-variable ordered Taylor expansion: one variable scales both first-pair faces, the other scales the third. Its total-degree remainder uses exact integral-kernel segment weights. The bounds remain unusable over the full hardware prior: degree 1 with four segments gives 52,769.9; degree 2 with eight segments gives 364,202.6. These are conservative necessary approximation bounds, not measured fitting errors. The mixed pair-path derivatives dominate. No exclusion follows, and increasing the tested degree is not supported by these results. The two reproducible reports are `paired_ordered_tail_degree1.json` and `paired_ordered_tail_degree2.json`.

The next implemented route exposes exact relative-rotor identities in the native DAG through `../ibex/paired_rotor_constraints.py`. If `theta_j = sigma*theta_i + delta`, the adapter adds

```
cos(theta_j) = cos(delta)*cos(theta_i) - sigma*sin(delta)*sin(theta_i),
sin(theta_j) = sin(delta)*cos(theta_i) + sigma*cos(delta)*sin(theta_i).
```

It forms delta from native speed and phase differences before multiplying by time or angular units. These identities are valid on the entire original prior for any selected pair/sign, including the outer graph's independent pi/degree enclosures. Existing rotor expressions are matched by exact symbolic phase polynomials. Optional unit-circle equalities are included; no native header or conditional optical margin is changed. All three pairs and both signs passed 12,000 numerical identity checks and nine input-tamper controls. The checks support implementation correctness; the identities themselves follow from exact trigonometric addition. Contractor improvement remains to be measured.

No candidate fit or generator truth was read for these derivations. No new native region has yet been excluded by this continuation, and global recovery remains unproved.
