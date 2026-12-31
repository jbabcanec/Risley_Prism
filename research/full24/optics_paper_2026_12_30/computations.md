# Computational details

December 30, 2026. Settings and records of the computations in Sections 3 and 5 to 7 of the paper ([manuscript/edition_2026_12_30](../../../manuscript/edition_2026_12_30/README.md)).

**Summary.** This note states how the numbers in Sections 3 and 5 to 7 of the paper were computed, what the computations do not show, and which program and record belong to each result. Lengths are in units of the prism thickness and times in exposures. The programs of the blind test and of the layered solution use a thickness of 3 mm and 20 exposures per second. Their numbers are converted here.

## 1. Ray trace

Equations (1) to (3) of the paper are evaluated in double precision. Derivatives with respect to the unknowns are taken with a complex step. The ray traces of the fits, of the figures and of the proofs were written separately. For the reference scan they give the same positions within $1.5\times10^{-13}$ ([trace.py](trace.py), [trace.log](trace.log)).

## 2. Search from the spectrum

The search ([finder24.py](../recover24_2026_12_29/finder24.py)) receives the positions and times of a scan, the tolerance, the distance $L_0$ and the limits listed in Section 3.

1. *Rates.* Four methods propose three signed rates. The first two take the spectrum from a Fourier transform and from a matrix pencil and look for three rates whose combinations with whole numbers explain its lines. The other two take the three largest peaks and the three strongest lines. If no proposal leads to an accepted setup, two prisms are fitted to the strongest lines and subtracted, and the third rate is read from the remainder.
2. *Starting points.* For a proposal the center and the circles $A_j$ are fitted by linear least squares. With assumed values of index, screen distance and gap the wedge of prism $j$ is $A_j/((n-1)(d+(3-j)(g+1)))$. The five assumptions for $(n,d,g)$ are (1.50, 41.7, 2.8), (1.50, 26.7, 1.7), (1.50, 56.7, 4.0), (1.47, 41.7, 4.0) and (1.53, 33.3, 1.3). Each is combined with the six orders of the prisms and with two divisions of the wedge, which lies on the exit face or in equal parts on both faces. This gives 60 starting points.
3. *Fit.* A bounded trust-region method for least squares starts from each point and evaluates the ray trace at most 40 times. Up to six of the best different results are continued with at most 850 evaluations. Linear programs then reduce the largest coordinate error.
4. *Decision.* A setup with all errors below the tolerance is passed to the interval check of Section 4. The first accepted setup is returned. The time limit of 300 s is tested between two proposals.

The search is a trial of many starting points. It has no guarantee of success.

## 3. Blind test

| Quantity | Range of the random setups and limit of the search |
|---|---|
| Rates | $-0.175$ to $0.175$ turns per exposure |
| Tilt of each of the six faces | $0^\circ$ to $18^\circ$, toward any direction |
| Index | 1.45 to 1.55 |
| Screen distance | 16.7 to 66.7 |
| Gap | 0.67 to 5 |
| Tilt of the beam | $-2^\circ$ to $2^\circ$ in each coordinate |
| Position of the beam | $-1.67$ to $1.67$ in each coordinate |

The 24 numbers of a setup were drawn independently and uniformly over these ranges. For a face the angle of the tilt and its direction are uniform. A draw was discarded when the ray did not pass at all 200 exposures, which happened 35 times. The positions were rounded to a grid of $1/3000$, and a random whole number of grid steps between $-5$ and 5 was added to each coordinate. A coordinate is then wrong by at most $5.5/3000=0.00183$. The tolerance of the search was $1/300$ in each coordinate.

The rules were fixed before the test ([realistic24.py](../recover24_2026_12_29/realistic24.py)): one seed, all scans reported, no change of the search after the test and no repetition. A practice run of eight scans with another seed had shown that the programs run. Checksums of the programs were stored before the test and agreed with those after it. The test ran in four processes with one thread each.

The search returned an accepted setup for 193 of the 200 scans. The median time over all scans is 15.3 s, and 90 percent of the scans took less than 36.8 s. For 178 of the 193 scans the rates came from the Fourier transform. The other seven scans reached the time limit. Each of them has a setup within the tolerance, the one that generated it, so they are failures of the search. They were not examined.

Of the 193 accepted setups 118 differ from the true one by more than $0.30^\circ$ in the tilt of a face, and 47 by more than 0.05 in an index. The 193 true setups were passed to the interval check with their own scans, and all were accepted with errors of at most 0.00183 ([summary24_20261230.log](../recover24_2026_12_29/summary24_20261230.log), [blind_errors.log](blind_errors.log)).

## 4. Interval check

The check ([checker24.py](../recover24_2026_12_29/checker24.py)) shares no code with the fit. It takes the 24 returned numbers as the exact binary fractions that they are. Interval arithmetic with outward rounding, at 96 bits and if necessary at 160 or 256 bits, has to prove three statements: the setup lies within the limits of the search, the ray passes at every exposure, and every coordinate lies within the tolerance of its measured value. The limits and the tolerance enter as rational numbers. If one statement cannot be proved the setup is not accepted. An accepted setup is thus proved to reproduce the scan. The check does not exclude other setups.

## 5. Layered solution

The program ([direct24.py](../direct24_2026_12_30/direct24.py)) uses the combinations of Table 2 of the paper as its 24 unknowns: the rates, the circles $A_j$ and the center $C$, then $\kappa_j/D_j$, $1/d^2$, $g$ and $p_0$, and finally the indices. The setup follows from these numbers by explicit formulas.

1. The rates are read one after another from the strongest line of the remaining spectrum, and after each step all rates found so far are refined together. A linear least-squares fit gives the center and the circles.
2. Each of the six orders of the prisms has one starting point. The wedge is divided equally between the faces, $g=2.8$, $n_j=1.5$, $p_0=0$, and the screen stands at the far end of its range. Gauss-Newton steps, shortened when the error does not decrease, adjust the 11 numbers of the first row of Table 2 and then the 21 numbers of the first two rows.
3. The order with the smallest RMS error is kept.
4. The indices are released, and the steps continue with all 24 numbers.

| Setup, exact positions | Steps | Time | RMS error of the best wrong order | Largest error in the 24 numbers |
|---|---:|---:|---:|---:|
| Reference setup | 11 | 0.2 s | 0.020 | $7.5\times10^{-13}$ |
| Same wedges, each prism tilted in its mount by $9^\circ$ to $11^\circ$ | 11 | 0.3 s | 0.028 | $1.7\times10^{-13}$ |
| Every face tilted by $17^\circ$, other glasses, distances and rates | 10 | 0.3 s | 0.26 | $1.4\times10^{-13}$ |

Steps are counted for the right order until the RMS error is below $2\times10^{-14}$. Further steps only change rounding errors. The third setup was solved in the first run. The starting distance of the screen was then moved from the middle to the far end of its range, which reduced the number of steps. The table gives the later runs ([run_exact.log](../direct24_2026_12_30/run_exact.log)). Three setups do not show how often the program succeeds. The rates are taken from the three strongest lines, so a prism whose circle is smaller than the third-order lines is not found.

The same three setups were also solved with the rates 0.455, $-0.320$ and 0.130 turns per exposure, which are 455, $-320$ and 130 Hz at 1000 exposures per second. All 24 numbers were returned with errors below $10^{-10}$. A rate of 620 Hz was returned as $-380$ Hz, because rates that differ by one turn per exposure give the same positions ([run_speed.log](../direct24_2026_12_30/run_speed.log)).

## 6. Lines of the reference scan

The amplitude of a line is a Fourier coefficient of the exact position over a grid of 16 values of each rotor angle. With 24 values no line changes by more than $4.4\times10^{-12}$. The spectrum in Fig. 2(b) of the paper is the Fourier transform of one simulated scan with errors as in Section 3, multiplied by a Hann window ([lines.py](lines.py), [lines.log](lines.log)).

For the effect of an index the deviation $\delta_j$ and the shape $\kappa_j$ of one prism are kept while its index is moved to 1.45 and to 1.55. The wedge and the entrance slope follow from Eq. (7.3) of the [note on the third-order expansion](third_order.md). The table gives the largest change of a line, apart from the center and the circles ([index_lines.log](index_lines.log)).

| Prism | Change of the index | Largest change of a line | Rate of this line |
|---|---|---|---|
| 1 | 1.475 to 1.55 | $5.9\times10^{-5}$ | $-N_1$ |
| 2 | 1.525 to 1.45 | $2.7\times10^{-4}$ | $N_2-N_1$ |
| 3 | 1.500 to 1.45 | $4.9\times10^{-4}$ | $N_1-N_2+N_3$ |

## 7. Amplification of position errors

Let $J$ be the matrix of the derivatives of the 400 coordinates with respect to the 24 unknowns. The amplification $\rho(u)$ of Eq. (11) is the value of a linear program with 24 variables and 400 conditions with two sides. It is solved after a factorization of $J$ with scaled columns ([amplification.py](amplification.py), [amplification_table.log](amplification_table.log), [amplification_tilt.log](amplification_tilt.log)). For the relative deviation and the relative wedge of prism $j$ the quantity $u$ is the logarithm of $\vert\delta_j\vert$ and of $\vert w_j\vert$. For the slopes and positions with two coordinates the larger of the two values is given. If some unknowns are known from other measurements, their columns are left out of $J$ ([amplification_known.log](amplification_known.log)).

The positions computed from two setups that reproduce the same scan within $\varepsilon$ differ by at most $2\varepsilon$ in each coordinate. This gives the factor 2 in the paper.

All values are first-order quantities. They were compared with exactly traced setups. One index of a setup is held at 1.45 or 1.55, and the other 23 unknowns are adjusted until the largest change of a coordinate is as small as possible. A sequence of linear programs does this ([amplification_exact.log](amplification_exact.log)). For the three indices and the three beams of Table 6 the result is 0.95 to 1.05 times the value $\vert\Delta n_j\vert/\rho(n_j)$. The first index of the reference setup can be raised from 1.475 to 1.55 without a change of more than $8.5\times10^{-5}$ in any coordinate. The ray passes at all exposures in each of the 18 setups. In this computation the deviation and the shape of each prism take the place of the slopes of its faces. Setups with nearly the same scan lie almost on straight lines in these coordinates and on curved lines in the slopes.

The singular values in Section 7B of the paper are those of $J/\sqrt{2M}$ in the unknowns of Table 1 ([sensitivity.py](../units_2026_12_30/sensitivity.py), [sensitivity24.log](../units_2026_12_30/sensitivity24.log)).

## 8. Ranges of the indices

For a scan with errors of at most $\varepsilon$ the complete answer is the set of all setups that lie within $\varepsilon$ of every coordinate. The program [ranges.py](../direct24_2026_12_30/ranges.py) starts at a setup in this set and moves one unknown as far as possible. Each step is a linear program for the ray trace linearized at the current setup. The end points are explicit setups, and all of them passed the interval check. Its tolerance was $1.00002\thinspace\varepsilon$, because the end points lie on the limit itself. The true ranges are therefore at least as wide as the ones in the table. Whether they are wider has not been examined.

| Beam | Index 1, true value 1.475 | Index 2, true value 1.525 | Index 3, true value 1.500 |
|---|---|---|---|
| Tilt $1.8^\circ$, position 1.2 | 1.450 to 1.550 | 1.487 to 1.550 | 1.476 to 1.528 |
| Tilt $5^\circ$, position 1.2 | 1.450 to 1.550 | 1.509 to 1.550 | 1.486 to 1.528 |
| Tilt $10^\circ$, position 2.7 | 1.456 to 1.503 | 1.518 to 1.537 | 1.492 to 1.509 |

The indices were limited to 1.450 to 1.550, as in the search. The limits on the tilt and the position of the beam were widened for the last two rows. The apertures of the prisms are not part of the model. With the third beam the ray meets the faces at distances of up to 5.35 thicknesses from the axis ([amplification_table.log](amplification_table.log)).

## 9. Pointing at all rotor angles

The fitted and the true setup are compared at $24^3=13824$ combinations of the three rotor angles. The angles are equally spaced over a full turn and shifted by half a step. For five of the 193 pairs the ray does not pass at some of these angles. They are compared where it passes in both setups.

During the 200 exposures prism $j$ makes $200\vert N_j\vert$ turns, and prism $i$ makes $200\vert N_i-N_j\vert$ turns relative to prism $j$. The table sorts the fits by the smallest of these six numbers ([prediction.py](prediction.py), [prediction.log](prediction.log)).

| Turns of the slowest prism or pair | Fits | Median of the largest error | Largest error | Fits beyond $1/300$ |
|---|---:|---:|---:|---:|
| below 0.5 | 13 | 0.0127 | 0.269 | 10 |
| 0.5 to 1 | 12 | 0.0013 | 0.0031 | 0 |
| 1 to 2 | 24 | 0.0008 | 0.0012 | 0 |
| 2 to 5 | 76 | 0.0008 | 0.0020 | 0 |
| above 5 | 68 | 0.0008 | 0.0030 | 0 |

## 10. Measured scans

*Data.* The application note contains the four scans as vector drawings. The centers of the markers were read from the drawing commands of the PDF file. Centers that occur twice were counted once. This leaves 144, 716, 144 and 717 markers. The note gives no exposure times.

*Model.* The prisms have the catalogue values: wedge angle $3^\circ53'$, index 1.5151 at the wavelength 635 nm and thickness 3.86 mm on the axis. This thickness is the unit of length, and the scan radius of 3.12 mm is 0.81 units. As on the bench, the first prism has its tilted face toward the laser and the second its tilted face toward the screen. The six fitted numbers are common to the four scans: two start angles, the screen distance (2 to 60), the gap (0.05 to 4) and the two coordinates of the origin.

*Fit.* For every marker the nearest point of the computed curve is found by a search over 20,000 points of the curve and Newton steps. A damped Gauss-Newton method minimizes the sum of the squared distances. It starts from the best three of 144 combinations of the start angles, and for the exchanged rates from the best twelve. A number that reaches its limit is held there while the others continue ([thorlabs.py](thorlabs.py)).

| Model | Fitted numbers | RMS distance, percent of the scan radius |
|---|---:|---:|
| Catalogue wedges, mounted as on the bench | 6 | 0.87 |
| The same, origin as printed | 4 | 1.06 |
| The same, gap fixed at 0.5 | 5 | 1.51 |
| The same, slope and position of the beam also fitted | 10 | 0.86 |
| Both wedge angles also fitted | 8 | 0.78 |
| Catalogue wedges, faster rate on the first prism | 6 | 3.83 |
| Faster rate on the first prism, both wedge angles also fitted | 8 | 0.78 |

The model of the first row is the one in the paper. Its screen distance is 10.87, and its gap ends at the lower limit of 0.05. When the slope and the position of the beam are fitted as well, both run to their limits while the RMS distance changes little. The scans do not determine them. The note sets the home position of each prism where the spot is highest, at $90^\circ$. The fit gives $92.5^\circ$ and $85.4^\circ$. Logs: [thorlabs_asbuilt.log](thorlabs_asbuilt.log), [thorlabs_holdout.log](thorlabs_holdout.log), [thorlabs_wedge.log](thorlabs_wedge.log), [thorlabs_gap.log](thorlabs_gap.log), [thorlabs_swapped.log](thorlabs_swapped.log), [thorlabs_lines.log](thorlabs_lines.log), [thorlabs_home.log](thorlabs_home.log).

## 11. Rank of the derivative at special setups

| Setup | Three prisms, 23 positions, 24 unknowns | Two prisms, 17 positions, 18 unknowns |
|---|---:|---:|
| Reference setup | 24 | 18 |
| Beam on the axis | 23 | 16 |
| First prism at rest | 19 | 12 |
| Second prism at rest | 24 | 18 |
| Third prism at rest | 24 | |
| Equal rates | 24 | 18 |
| Rates in the ratios $1:-2:3$, for two prisms $1:-2$ | 24 | 18 |
| Identical catalogue wedges, tilted faces toward the screen | 24 | 18 |
| The same, first prism turned round | 24 | 18 |
| The same, beam on the axis | 23 | 16 |
| Third prism replaced by a flat window perpendicular to the axis | 23 | |
| First prism replaced by a flat window perpendicular to the axis | 22 | |

The ranks were computed with 60 digits, and with 50 digits for the two flat windows, but without error bounds. Except for the flat windows they were computed for consecutive and for unequal exposure times, with the same results ([special_setups.py](../timed_positions_2026_12_30/special_setups.py), [exceptions.py](../direct24_2026_12_30/exceptions.py)). For three equal rates the smallest singular value is $1.3\times10^{-13}$ times the largest one. For the reference setup the ratio is $8.5\times10^{-6}$. Full rank means that no other setup close by gives the same positions.

## 12. Timing, blur and motor control

To first order the speed of the spot is at most $2\pi\sum_j\vert N_jA_j\vert=5.53$ per exposure interval. On the exact path of the 200 exposures the largest speed is 5.35. An error of the time by $\varepsilon/5.53=3.3\times10^{-4}$ and an error of one rotor angle by $\varepsilon/\vert A_j\vert$, that is $0.022^\circ$ to $0.029^\circ$, move the spot by at most $\varepsilon$.

*Blur.* For small $\nu T$ the factor (13) of the paper is $1-(\pi\nu T)^2/6$. The circle $A_j$ changes by $\varepsilon$ when prism $j$ turns by $\sqrt{6\varepsilon/\vert A_j\vert}/\pi$ during the exposure. This is 0.0152 to 0.0174 turns.

*Motor.* After a start from rest the angle (14) differs from its final straight line by $2\pi N\tau e^{-t/\tau}$. With $\tau=1$ the sum $2\pi\tau\sum_j\vert N_jA_j\vert e^{-t/\tau}$ falls below $\varepsilon$ at $t=8.0\tau$.

*Start of the measured scans.* For the two scans with the rate ratios 2 and $-2$ the fitted model gives the angle of the slower prism at every printed marker. If the markers are equally spaced in time, the step from marker to marker grows from about $1^\circ$ to a steady value of $4.4^\circ$. The last of the leading markers with a step below 90 percent of the steady value is number 18 in one scan and number 13 in the other. The equal spacing is an assumption ([operation.py](operation.py), [operation.log](operation.log)).

## 13. Two scanners with twelve common positions

The table lists the two setups of Fig. 3 of the paper. The numbers of the first setup are exact, with the rates $0.4284/(2\pi)$, $-0.5494/(2\pi)$ and $0.2391/(2\pi)$. Those of the second are rounded. The file [exposures3.json](../timed_positions_2026_12_30/exposures3.json) contains more digits. An interval computation proves that an exact second setup exists within $10^{-40}$ of the stored one ([certify_example3.log](../timed_positions_2026_12_30/certify_example3.log)).

| Unknown | First scanner | Second scanner |
|---|---|---|
| $N_1,\ N_2,\ N_3$ | 0.06818198, $-0.08743973$, 0.03805395 | 0.06819581, $-0.08742246$, 0.03803324 |
| $a_1$ | $0.0159+0.0441i$ | $-0.00838954+0.04708195i$ |
| $a_2$ | $-0.0261+0.0100i$ | $-0.02331934+0.00736705i$ |
| $a_3$ | $0.0298-0.0157i$ | $0.03415275-0.01589980i$ |
| $b_1$ | $0.2173+0.0787i$ | $0.19756473+0.08235622i$ |
| $b_2$ | $0.1175-0.1296i$ | $0.11495406-0.12720895i$ |
| $b_3$ | $0.1484+0.0913i$ | $0.14788779+0.08713729i$ |
| $n_1,\ n_2,\ n_3$ | 1.4867, 1.5166, 1.4877 | 1.47611146, 1.53615962, 1.50728937 |
| $d,\ g$ | 37.9767, 2.6005 | 38.13556094, 2.48125610 |
| $s_0$ | $0.0176-0.0275i$ | $0.01751098-0.02746363i$ |
| $p_0$ | $0.8116-0.8792i$ | $0.82227649-0.88869374i$ |

## 14. Programs and records

| Result in the paper | Program | Record |
|---|---|---|
| Table 1, last column | [realistic24.py](../recover24_2026_12_29/realistic24.py) | Section 3 |
| Fig. 1 | [trace.py](trace.py) | [trace.log](trace.log) |
| Fig. 2, Section 5A | [lines.py](lines.py), [index_lines.py](index_lines.py) | [lines.log](lines.log), [index_lines.log](index_lines.log) |
| Eqs. (6) to (8), errors of Eq. (7) | [third_order.py](third_order.py) | [third_order.log](third_order.log) |
| Fig. 3, Section 4D | [shared_positions.py](shared_positions.py) | [shared_positions.log](shared_positions.log) |
| Section 5B | [run_exact.py](../direct24_2026_12_30/run_exact.py), [one_scan.py](../recover24_2026_12_29/one_scan.py) | [run_exact.log](../direct24_2026_12_30/run_exact.log), [one_scan_exact.log](../recover24_2026_12_29/one_scan_exact.log), [one_scan_crooked_exact.log](../recover24_2026_12_29/one_scan_crooked_exact.log) |
| Table 4, Fig. 4 | [summary24.py](../recover24_2026_12_29/summary24.py), [blind_errors.py](blind_errors.py) | [summary24_20261230.log](../recover24_2026_12_29/summary24_20261230.log), [blind_errors.log](blind_errors.log) |
| Table 5, Fig. 5, Section 6 | [thorlabs.py](thorlabs.py) | logs listed in Section 10 |
| Sections 7A, 7D, 7G | [operation.py](operation.py), [special_setups.py](../timed_positions_2026_12_30/special_setups.py) | [operation.log](operation.log), [special_alias.log](../timed_positions_2026_12_30/special_alias.log) |
| Tables 6 and 7, Fig. 6, Section 7B | [amplification.py](amplification.py) | [amplification_table.log](amplification_table.log), [amplification_known.log](amplification_known.log), [amplification_tilt.log](amplification_tilt.log), [amplification_exact.log](amplification_exact.log) |
| Values of $1/c$ | [sensitivity.py](../units_2026_12_30/sensitivity.py) | [sensitivity24.log](../units_2026_12_30/sensitivity24.log) |
| Ranges in Section 7C | [run_noisy.py](../direct24_2026_12_30/run_noisy.py), [run_beam.py](../direct24_2026_12_30/run_beam.py) | [run_noisy_reference.log](../direct24_2026_12_30/run_noisy_reference.log), [run_beam_5_3.6.log](../direct24_2026_12_30/run_beam_5_3.6.log), [run_beam_10_8.log](../direct24_2026_12_30/run_beam_10_8.log) |
| Section 7E | [special_setups.py](../timed_positions_2026_12_30/special_setups.py), [exceptions.py](../direct24_2026_12_30/exceptions.py) | [special_rank3.log](../timed_positions_2026_12_30/special_rank3.log), [special_rank2.log](../timed_positions_2026_12_30/special_rank2.log), [exceptions_part0.log](../direct24_2026_12_30/exceptions_part0.log), [exceptions_part1.log](../direct24_2026_12_30/exceptions_part1.log), [exceptions_part2.log](../direct24_2026_12_30/exceptions_part2.log) |
| Fig. 7, Section 7F | [prediction.py](prediction.py) | [prediction.log](prediction.log) |

The commands are listed in the README files of these folders.
