# Optical model

Three wedge prisms turn about one axis, each at its own constant speed. A laser enters from the left, passes all six glass faces and hits a flat screen. Every refraction follows Snell's law in three dimensions, and the order of the prisms matters.

## Units

Multiply every length of a setup by the same factor and no ray changes direction. The pattern grows by that factor and nothing else happens. Speeds matter only through the angle a prism turns between two exposures. So the unit of length is the prism thickness and the unit of time is one exposure. A speed is a number of turns per exposure. A prism that turns 120 times per second in front of a camera taking 800 pictures per second has speed 0.15.

## The 24 unknowns

| Numbers | Meaning | Values in the proofs |
|---:|---|---|
| 3 | speed of each prism, with its sense of rotation | any. Below half a turn per exposure if the exposures are equally spaced |
| 6 | slope of each entrance face at time zero, as a vector | any |
| 6 | slope of each exit face at time zero, as a vector | any |
| 3 | glass index of each prism | any above 1 |
| 1 | air gap between neighboring prisms | any above 0 |
| 1 | distance from the last prism to the screen | any above 0 |
| 2 | slope of the incoming beam | any |
| 2 | position of the incoming beam, two thicknesses before the first prism | any |

The only condition is that the light passes all six faces. The [proofs](proofs.md) cover almost every combination of these values.

A face with slope $s$ is the plane $z=c+s\cdot(x,y)$, and $s$ turns with its prism. The starting angle of a prism is contained in its slope vectors. The three thicknesses are equal and given, and so is the calibration of the screen.

The [paper](../manuscript/README.md) treats scanners with two prisms as well. They have 18 unknowns: two speeds, eight face slopes, two indices and the same six numbers for the gap, the screen and the beam.

## Refraction at one face

A ray carries the momentum $(q,Z)$: its direction times the index of the medium. At a face with slope $s$, from index $m$ to index $m'$, put

```math
P=Z-s\cdot q,\qquad D=1+s\cdot s,\qquad E=\sqrt{P^2+D\,(m'^2-m^2)},\qquad \mu=\frac{m'^2-m^2}{P+E}.
```

The refracted ray has momentum $(q-\mu s,\ Z+\mu)$. The light passes if $P$, the number under the root and the new $Z$ are positive and the ray moves forward between faces. [`risley/model.py`](../research/full24/solver24_2026_12_30/risley/model.py) is this law applied six times.

## Effects not modeled

Diffraction, dispersion, the finite size of the prisms, wobble of the axis and changes of speed during a scan.
