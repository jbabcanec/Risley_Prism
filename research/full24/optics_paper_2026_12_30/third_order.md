# Third-order expansion of the spot

December 30, 2026. Derivation of Eqs. (6) to (8) and (12) of the paper. The symbolic steps and the comparison with the exact ray trace are in [third_order.py](third_order.py) and [third_order.log](third_order.log).

**Summary.** The position of the spot is expanded to third order in the slopes of the faces and of the beam, for two or three prisms with two tilted faces each. The expansion shows which combinations of the unknowns appear in which spectral line of the scan. It is an approximation. Every fit and every check in the paper uses the exact ray trace.

## 1. Notation

Vectors perpendicular to the axis are complex numbers $u=u_x+iu_y$. A bar is the complex conjugate and $u\cdot v=\mathrm{Re}(u\bar v)=\frac12(u\bar v+\bar uv)$. Lengths are in units of the prism thickness. Prism $j$ has the index $n_j$, the entrance slope $a_j$ and the exit slope $b_j$ at time zero, and has turned by $\theta_j=2\pi N_jt$ at time $t$.

| Symbol | Meaning |
|---|---|
| $\delta_j=(n_j-1)(b_j-a_j)$ | deviation: first-order change of direction |
| $\kappa_j=b_j+a_j/n_j$ | shape |
| $S_j$ | direction of the beam at prism $j$ to first order: $S_1=s_0$ and $S_{j+1}=S_j+\delta_je^{i\theta_j}$ |
| $X_j$ | position of the beam at prism $j$ to first order: $X_1=p_0+L_0s_0$ and $X_{j+1}=X_j+S_j/n_j+gS_{j+1}$ |
| $D_j$ | distance from prism $j$ to the screen, with the glass of later prisms counted as $1/n$: $D_m=d$ and $D_j=D_{j+1}+g+1/n_{j+1}$ |

In Sections 2 and 3 the slopes $a$, $b$ and the vectors $\delta$, $\kappa$ of a prism are meant at its current rotor angle, that is, multiplied by $e^{i\theta}$.

## 2. One face

A plane $z=z_v+s\cdot x$ separates the index $m_a$ from the index $m_b$. The ray has the transverse momentum $k$ and the axial momentum $k_z$ with $\vert k\vert^2+k_z^2=m_a^2$. The tangential component is conserved, so the momentum changes along the normal of the face: $k'=k-\mu s$ and $k_z'=k_z+\mu$. The condition $\vert k'\vert^2+k_z'^2=m_b^2$ is a quadratic equation for $\mu$, and the root of the transmitted ray is

$$\mu=\frac{m_b^2-m_a^2}{P+\sqrt{P^2+(1+\vert s\vert^2)(m_b^2-m_a^2)}},\qquad P=k_z-s\cdot k .$$

To second order $k_z=m_a-\vert k\vert^2/(2m_a)$. This gives

$$P+\sqrt{P^2+(1+\vert s\vert^2)(m_b^2-m_a^2)}=(m_a+m_b)\left[1-\frac{\vert k\vert^2}{2m_am_b}-\frac{s\cdot k}{m_b}+\frac{\vert s\vert^2(m_b-m_a)}{2m_b}\right],$$

and therefore, to third order in the slopes,

$$k'-k=-(m_b-m_a)\thinspace s\left[1+\frac{\vert k\vert^2}{2m_am_b}+\frac{s\cdot k}{m_b}-\frac{\vert s\vert^2(m_b-m_a)}{2m_b}\right]. \tag{2.1}$$

## 3. One prism

**Direction.** Apply (2.1) at the entrance with $m_a=1$, $m_b=n$, $s=a$, and at the exit with $m_a=n$, $m_b=1$, $s=b$. The momentum in the glass is $S-(n-1)a$ to first order. The terms linear in $S$ are

$$(n-1)\left[b\thinspace(b\cdot S)-\frac1n\thinspace a\thinspace(a\cdot S)-\frac{n-1}n\thinspace b\thinspace(a\cdot S)\right].$$

Write every scalar product as $\frac12(u\bar v+\bar uv)$. The coefficient of $\bar S$ is $\frac12(n-1)(b^2-a^2/n-(n-1)ab/n)=\frac12(n-1)(b-a)(b+a/n)=\frac12\delta\kappa$. So the prism changes the direction by

$$\delta+\frac{\delta\vert S\vert^2}{2n}+\frac12\delta\kappa\bar S+\frac12\sigma S+c\thinspace e^{i\theta},\qquad \sigma=(n-1)\left[\vert b\vert^2-\frac{\vert a\vert^2}n-\frac{n-1}n\bar ab\right], \tag{3.1}$$

where $c$ collects the third-order terms that do not contain $S$. Neither $c$ nor $\sigma$ depends on the rotor angle.

**Position.** The beam crosses the entrance face at the height $a\cdot X$ above the plane of its vertex and the exit face at the height $b\cdot X$. It therefore runs in the glass over an axial distance that differs from the thickness. Compared with a crossing at the vertex planes the position behind the prism changes by $(a\cdot X)(S-G)-(b\cdot X)(S+\delta-G)$, where $G=(S-(n-1)a)/n$ is the slope of the ray in the glass. The same expansion of the scalar products gives

$$-\frac1n(\delta\cdot X)S-\frac12\delta\kappa\bar X-\frac12\bar\sigma X . \tag{3.2}$$

Here the thickness of the prism itself is left out.

## 4. The spot

**First order.** Each prism adds its deviation, which acts over the distance $D_j$. In the glass of prism $j$ the refraction at the entrance face alone has turned the ray, by $-(n_j-1)a_j/n_j$, over the length 1. So

$$F(t)\approx C+\sum_jA_je^{i\theta_j},\qquad A_j=\delta_jD_j-\frac{n_j-1}{n_j}a_j, \tag{4.1}$$

and $C=p_0+(L_0+d+(m-1)g+\sum_j1/n_j)\thinspace s_0$ is the spot of the undeviated beam.

**Third order.** A third-order change of direction at one prism passes the later prisms unchanged to this order, and so does a third-order shift. In air the slope of a ray with transverse momentum $k$ is $k(1+\frac12\vert k\vert^2)$. The terms with $\sigma_jS_j$ and $\bar\sigma_jX_j$ contain only constants and the factors $e^{i\theta_i}$ of the earlier prisms, and the terms with $c_j$ only $e^{i\theta_j}$. So they move the center and the circles and create no other line. The rest is

$$\sum_jD_j\left[\frac{\delta_j\vert S_j\vert^2}{2n_j}+\frac12\delta_j\kappa_j\bar S_j\right]-\sum_j\left[\frac{(\delta_j\cdot X_j)S_j}{n_j}+\frac12\delta_j\kappa_j\bar X_j\right]+\frac12\sum_{\mathrm{air}}\ell\thinspace\vert S\vert^2S , \tag{4.2}$$

where $\delta_j$ and $\kappa_j$ carry the factor $e^{i\theta_j}$ and the last sum runs over the air paths behind the first prism, of length $\ell=g$ or $d$, with the direction $S$ on each. The thickness of the glass is kept in $D_j$ and $X_j$ and left out elsewhere in (4.2).

## 5. The three parts of a scan

Multiplying out (4.2) gives a finite list of spectral lines at the rates $N_i\pm N_j$, $2N_j$, $2N_i-N_j$, $N_i+N_j-N_l$ and $-N_j$, besides corrections to the center and to the circles. The unknowns appear as follows.

| Part of the scan | Numbers | Three prisms | Two prisms |
|---|---|---:|---:|
| center and circles | rates, circles $A_j$, center $C$ | 11 | 8 |
| smaller lines | shapes $\kappa_j$, distances $d$ and $g$, offset $p_0$ | 10 | 8 |
| change of the smaller lines with $n_j$ at fixed $\delta_j$ and $\kappa_j$ | indices $n_j$ | 3 | 2 |
| sum | | 24 | 18 |

With the center known, $s_0$ follows from $p_0$. The table is a count of unknowns and not a proof that each part determines its numbers. The count agrees with the singular values of the derivative of the reference scan of 200 exposures, taken in the 24 unknowns and divided by the square root of the number of coordinates ([sensitivity24.log](../units_2026_12_30/sensitivity24.log)). Three of them, for the rates, lie between 1880 and 2450, eight between 10.8 and 37.8, ten between 0.0046 and 0.20, and three between 0.00034 and 0.0030.

## 6. Order of two prisms

Let prism $i$ come before prism $j$ and let $\ell_{ij}$ be the distance between them, with intermediate glass counted as $1/n$. Collecting the products $\delta_i^2\bar\delta_j$ and $\delta_j^2\bar\delta_i$, $\delta_j\kappa_j\bar\delta_i$ in (4.2) gives the amplitudes

$$Z_{2i-j}=\frac12\delta_i^2\bar\delta_j\left(D_j-\frac{\ell_{ij}}{n_j}\right),\qquad Z_{2j-i}=\frac12\delta_j\bar\delta_i\left[\delta_jD_j+\kappa_j(D_j-\ell_{ij})\right]. \tag{6.1}$$

Divide the amplitude at $2N_i-N_j$ by $A_i^2\bar A_j$ and use $A_j\approx\delta_jD_j$. If prism $i$ comes first, the result is close to $(D_j-\ell_{ij}/n_j)/(2D_i^2D_j)$, which is real, positive for $D_j>\ell_{ij}/n_j$ and independent of the wedges. If prism $i$ comes later, the shape of that prism enters. If the entrance face is perpendicular to the axis, the shape is $\kappa=\delta/(n-1)$ and the quotient is about $n/(n-1)$ times larger. If the exit face is perpendicular to the axis, the shape is $\kappa=-\delta/(n(n-1))$ and the quotient is small and, for $n=1.5$, negative.

On the exact lines of the reference setup, in units of $1/(2D_1^2)$, the quotient is 0.97, 1.02 and 1.17 for the three pairs with the earlier prism doubled, at angles below $1^\circ$. With the later prism doubled its real part is 2.4, 3.2 and 3.6, at angles between $-4^\circ$ and $-11^\circ$. With the same wedges and all entrance faces perpendicular to the axis the two groups are 0.97 to 1.18 and 2.9 to 3.5. With all exit faces perpendicular to the axis they are 0.87 to 1.05 and $-0.23$ to $-0.09$.

## 7. Where the index appears

At fixed deviation and shape the index $n_j$ enters (4.2) through the factor $1/n_j$ in two terms, and both contain the direction $S_j$ of the beam at that prism. It also enters the lengths $1/n_j$ of the glass in $D_i$ and $X_i$. For the first prism $S_1=s_0$ does not rotate. The first of the two terms then belongs to the circle at $N_1$. In the second, $\delta_1\cdot X_1$ contains the factors $e^{i\theta_1}$ and $e^{-i\theta_1}$. The part with $e^{-i\theta_1}$ contributes to a separate line at the rate $-N_1$ the amplitude

$$-\frac{\bar\delta_1X_1s_0}{2n_1}. \tag{7.1}$$

A change $dn_1$ changes this line by $\vert\delta_1\vert\vert X_1\vert\vert s_0\vert\thinspace dn_1/(2n_1^2)$. The other lines change only through terms with the glass thickness. When $n_1$ goes from 1.475 to 1.55 at the reference setup, at fixed deviation and shape, the exact ray trace gives a change of $5.9\times10^{-5}$ at $-N_1$ and at most $3.6\times10^{-5}$ at every other line apart from the center and the circles ([index_lines.log](index_lines.log)). If every coordinate may change by at most $\varepsilon$, then $dn_1\le\rho\varepsilon$ with

$$\rho\approx\frac{2n_1^2}{\vert\delta_1\vert\vert X_1\vert\vert s_0\vert}. \tag{7.2}$$

The estimate ignores the changes that the other 23 unknowns can make to compensate and the terms beyond third order. A beam along the axis has $s_0=0$ and carries no information on $n_1$ to third order.

**Setups with nearly the same scan.** Let $n$ be replaced by $n'$ while $\delta$ and $\kappa$ are kept. The wedge $w=b-a$ and the entrance slope become

$$w'=w\thinspace\frac{n-1}{n'-1},\qquad a'=\frac{\kappa-w'}{1+1/n'} . \tag{7.3}$$

## 8. Comparison with the exact ray trace

The lines of the exact ray trace are Fourier coefficients in the three rotor angles. The reference setup has 21 lines besides the center and the circles that exceed 0.0026 thicknesses. All of them occur in (4.2), which gives their amplitudes with relative differences between 0.10 and 0.34, with median 0.18. The median difference falls to 0.038 when all slopes are halved and to 0.005 when they are divided by four, where the thickness left out of (4.2) becomes visible. The first-order formula (4.1) agrees with the exact center within 1.6 percent and with the exact circles within 4.4 percent.

## 9. Scope

The remainder of the expansion was measured at examples and is not bounded. Equations (6.1) and (7.2) explain the structure of a scan. They are not used in the theorems of the paper or in the interval checks.
