# Third-order expansion of the spot

**December 30, 2026.**

The spot of three general wedges, written out to third order in the slopes. The expansion says which numbers of the setup appear where, and it gives the unknowns that [direct24.py](direct24.py) solves for. It is an approximation and is used only for that. Every fit and every check uses the exact ray trace.

## Notation

Vectors in the plane are complex numbers. A bar is the complex conjugate and $u\cdot v=\mathrm{Re}(u\bar v)$. Prism $j$ has index $n_j$, entrance slope $\alpha_j$ and exit slope $\beta_j$, both multiplied by $e^{i\theta_j}$ as the prism turns, $\theta_j=2\pi N_jt$. Write $\rho_j=n_j-1$ and

| Symbol | Meaning |
|---|---|
| $\omega_j=\beta_j-\alpha_j$ | wedge |
| $q_j=\rho_j\omega_j$ | bend: the first-order change of direction |
| $\kappa_j=\omega_j+(1+1/n_j)\alpha_j$ | shape: how the wedge is shared between the two faces |
| $Q_j$ | direction of the beam when it reaches prism $j$: $Q_1=s_0$, $Q_{j+1}=Q_j+q_j$ |
| $X_j$ | position of the beam when it reaches prism $j$ |
| $D_j$ | length from prism $j$ to the screen |

## One prism

**Direction.** To third order prism $j$ changes the direction by

$$q_j+\frac{q_j}{2n_j}|Q_j|^2+\tfrac12q_j\kappa_j\bar Q_j+\tfrac12\sigma_jQ_j+(\text{a constant})\thinspace e^{i\theta_j},\qquad \sigma_j=\rho_j|\beta_j|^2-\frac{\rho_j}{n_j}|\alpha_j|^2-\frac{\rho_j^2}{n_j}\bar\alpha_j\beta_j .$$

**Sideways shift.** The faces are tilted, so the beam meets them a little before or after the vertex plane. This moves the beam by

$$-\frac1{n_j}(q_j\cdot X_j)Q_j-\tfrac12q_j\kappa_j\bar X_j-\tfrac12\bar\sigma_jX_j .$$

Both follow from Snell's law at the two faces: at a face with slope $s$ between indices $m_a$ and $m_b$ the direction changes by $-(m_b-m_a)s\thinspace[1+|q|^2/(2m_am_b)+s\cdot q/m_b+|s|^2(m_a-m_b)/(2m_b)]$, and the crossing height is $s\cdot X$ to leading order. [check_theory.py](check_theory.py) confirms both formulas symbolically (difference 0).

The point is what does not appear. The two face slopes and the index are five numbers. They enter through $q_j$, $\kappa_j$, $1/n_j$ and $\sigma_j$. The $\sigma_j$ terms do not depend on $\theta_j$, so they only shift the center and the main circles of the earlier prisms. So the smaller lines see $q_j$, $\kappa_j$, and $1/n_j$ multiplied by $Q_j$.

## The scan

Adding the three prisms and the slope $Q(1+|Q|^2/2)$ of the ray in air, the part of the spot beyond center and main circles is

$$\sum_jD_j\Big[\frac{q_j}{2n_j}|Q_j|^2+\tfrac12q_j\kappa_j\bar Q_j\Big]-\sum_j\Big[\frac1{n_j}(q_j\cdot X_j)Q_j+\tfrac12q_j\kappa_j\bar X_j\Big]+\tfrac12\sum_{\text{air gaps}}\ell\thinspace|Q|^2Q ,$$

with the glass thickness left out of the small terms. Each product is a line of the spectrum. [cubic.py](cubic.py) compares the lines with a three-angle Fourier transform of the exact trace. With the thickness kept, the difference shrinks 34 to 37 times when all slopes are halved, as a fifth-order remainder should (32 in the limit). The short formula above agrees with the full third-order one to about 2 percent for lines above 20 um.

## Consequences

The formulas hold in any unit of length. The examples use the thickness 3 mm of the runs.

**1. Three layers.** For the reference setup:

| Layer | Size in the scan | What it carries |
|---|---|---|
| Center and three circles | 9 to 14 mm | three speeds, three arrows $A_j\approx L_jq_j$, center: 11 numbers |
| Lines at $2N_i-N_j$, $2N_j$, $N_i\pm N_j$ and the like | up to 0.16 mm | three shapes $\kappa_j$, screen distance, gap, offset of the beam: 10 numbers |
| Changes of those lines with $1/n_j$ at fixed bend and shape | about 1 um over the whole range 1.45 to 1.55 | three indices |

With the first-order center the incident slope follows from the offset. Together that is 24.

**2. The order can be read off.** Let prism $i$ come before prism $j$, with distance $\ell_{ij}$ between them. Then

$$\text{line at }2N_i-N_j=\tfrac12q_i^2\bar q_j\Big(D_j-\frac{\ell_{ij}}{n_j}\Big),\qquad \text{line at }2N_j-N_i=\tfrac12q_j\bar q_i\big(q_jD_j+\kappa_j(D_j-\ell_{ij})\big).$$

Divide the first by $A_i^2\bar A_j$. The result is a positive real number close to $1/(2L^2)$, the same for every pair and every shape. The second depends on the shape of the later prism. On the exact lines of the reference and the tilted setup the first kind gives 2.2 to 2.8 (in $10^{-5}/\mathrm{mm}^2$) at angles within 3.3 degrees of zero for all six pairs. The second kind ranges from 2.8 to 9.3 at angles from $-116$ to $+35$ degrees.

**3. Where the glass is.** At fixed bend and shape the index of prism $j$ enters only through terms multiplied by $Q_j$, the direction of the beam when it arrives there. For the first prism that is the tilt of the laser. To third order its glass shows in one line, at $-N_1$, of size $|q_1||X_1||s_0|/(2n_1)$. That line is 4 um in the reference scan. A beam that arrives along the axis carries nothing about the glass at this order.

**4. Look-alikes in closed form.** Change the index from $n$ to $n'$ and keep bend and shape:

$$\omega'=\omega\thinspace\frac{n-1}{n'-1},\qquad \alpha'=\frac{\kappa-\omega'}{1+1/n'} .$$

This reproduces the refitted wedge angles of Table 7 of the manuscript to 0.06 degrees and the face tilts to 0.4 degrees, for index shifts up to 0.2.

**5. Choice of unknowns.** The December 29 search used the slopes and indices themselves. A change of an index alone changes the bend, and with it the strongest lines of the scan. In those unknowns the straight-line prediction along the weakest direction holds for 0.004 units of 0.01 in the index. In the unknowns of this note (arrow, shape, distances, offset, index) it holds for 1.7 units, about 400 times farther. The middle layer is moreover linear in $\kappa_j/L_j$ and in $1/L^2$, which is why the solver uses those.

## Not proved here

The remainder is measured on examples and not bounded. The statement that the ten middle numbers are determined by the middle lines is a count supported by the singular values and by the runs. The uniqueness statement for exact spots is Theorem 1 of the manuscript.
