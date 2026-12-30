# What two observed positions imply about every transmitted ray

At fixed hardware let \(q\) be transverse air momentum before one prism, \(H=\sqrt{n^2-|q|^2}\), \(u\) its tilted face slope, \(P=H-u\cdot q\), and \(D=1+|u|^2\). The outgoing normal is \(R=\sqrt{P^2-D(n^2-1)}>0\). With \(c=(P-R)/D\), outgoing transverse and axial momenta are \(q'=q+c u\) and \(Z=H-c\). The radius bound below depends only on the two observed endpoints and the full hardware prior. Both rays must propagate at their observation times. Nothing is assumed about intermediate times. [Prior and optical identities](../global_2026_11_18/positive_radius.md)

## A small workpiece spot forces an interior refraction

Let \(s=|q_j|\) be the transverse magnitude after tilted exit one or two, and suppose \(s\ge47/50\). Project everything onto the unit vector \(e=q_j/s\). In another refraction with entering and leaving axial momenta \(Z_a,Z_b\), the transverse chord has length at most

\[
 L=\min\left(93/200,(13/40)\left[\sqrt{(9/5)^2-1+Z_a^2}-Z_b\right]\right).
\]

This follows from the kick identity and the glass-index and wedge priors. If the next transverse radius is \(v\), its projection on \(e\) is at least both \(s-L\) and \((s^2+v^2-L^2)/(2s)\). The latter is the Euclidean law of cosines. Across two steps use the sum of the two chord bounds and the intermediate projection minus the second chord. Reverse triangle inequalities discard impossible axial intervals. Only the starting magnitude and at most two axial cosines need covering. Every physical 18-coordinate scanner maps into this three-variable cover.

Before the trigger each unknown adverse kick reduces the projected momentum by at most \(93/200\). Convert it into projected screen travel by dividing by the glass or air axial momentum. Each early glass-plus-air block advances at least five axial units. The final block advances at least 53. If \(b\) is a common nonnegative lower bound on its glass and air slopes along \(e\), the block contributes at least \(53b+L_{\rm last}(q_3\cdot e - Z_3 b)\). The last air length satisfies \(L_{\rm last}=(d-u_3\cdot F)/R_3\ge(50-(13/40)|F|)/(263/250)\) at the small radii used here. The projected launch and the two early blocks are included explicitly in the checker. On summing, the projected spot exceeds the stipulated radius throughout the cover.

For exit one the contradiction holds at radius **24** in **44** rational boxes. For exit two it holds at radius **34** in **5** boxes. Thus at that exit \(|q_j|<47/50\), \(Z_j>17/50\), and \(R_j=Z_j-u_j\cdot q_j>7/200\). The previous stronger constants at radii 9 and 32 still apply in their respective regions. The new cover checks itself before its constants enter a certificate. [Finite cover and exact checker](observable_guards.py)

## Two-ray motion, including near critical refraction

Write \(h=|t-t'|\). Each face changes by at most \(\min(2U,2\pi(7/2)Uh)\) with \(U=13/40\). The same scanner uses the same \(n\) and \(|u|\) at both times. This cancels the troublesome constant in the difference of the squared outgoing normals. If \(a\) bounds the incoming momentum change, then

\[
 |\Delta H|\le a/(83/100),\qquad
 |\Delta P|\le |\Delta H|+Ua+|\Delta u|.
\]

The transmitted formula is monotone in the scalar \(P\) for fixed \(n,D\). Since \(|\Delta R|\ge|\Delta P|\), it gives \(|\Delta c|\le|\Delta R|/D\le\sqrt{2(9/5+U)|\Delta P|}\). If a positive floor \(R_0\) is known at both endpoints, the exact divided difference also gives \(|\Delta c|\le(3/2)|\Delta P|/R_0\). Each available normal floor replaces a square root by a linear bound. The remaining differences follow from \(q', Z\) and the two plane-intersection equations. The implementation rounds every bound outward and works with exact timestamp differences. [Motion checker](endpoint_motion.py)

Fermat's principle bounds the total ray length by \(111/2+\sqrt{d_{hi}^2+r^2}\) on a distance slab, where \(r\) bounds both true endpoint radii. The excess of optical action over total axial length is at most \(E=21/2+\sqrt{d_{lo}^2+r^2}-d_{lo}\). For any intermediate point at height \(z\), the source-to-point chord length is at most \(z+E\). With transverse source radius \(B=283/40\), an exit at \(z=z_{\rm flat}+3+u\cdot e\) therefore has transverse radius at most

\[
 B+UE+\sqrt{E^2(1+U^2)+2E(z_{\rm flat}+3+UB)}.
\]

This bounds the axial distance and both denominators of the last air segment. The numerical proof covers fifteen distance slabs. A necessary test compares the maximum measured coordinate separation minus \(2\epsilon\) with the greatest allowed physical displacement. Even at large radii the bound tends to zero with \(h\) because there are only three square roots and the axial denominators have strictly positive whole-prior floors. At most radii the constants are too large to detect small changes at a 0.05 s spacing. [Action derivation](../global_2026_11_18/fermat.md)

## One changed coordinate in a moving scan

The control uses three rotating nonzero wedges and changes one horizontal reading by \(3\times10^{-5}\). Among the 200 distinct timestamps, one exposure is deliberately placed next to an ordinary-grid exposure. At a one-picosecond separation the optimum lies between \(1.19625\times10^{-5}\) and \(1.500001\times10^{-5}\). At ten femtoseconds it lies between \(1.49696\times10^{-5}\) and \(1.500001\times10^{-5}\). The recorded lower endpoint uses the actual radius budget of the verified upper witness. The constructed upper scanner changes only its source position. A separate blind run also found a scanner from each workpiece at \(1.50001\times10^{-5}\). Both inputs have full-prior NO certificates at the original \(5\times10^{-7}\) allowance. These timestamps differ from the unresolved 20 Hz one-spot edit. [Generator and replay](motion_checks.py) · [Picosecond results](pulse_ps_results.json) · [Ten-femtosecond results](pulse_fs_results.json)
