# Mathematical Foundations

Primary references: Vallado, *Fundamentals of Astrodynamics and
Applications* (4th ed.); Curtis, *Orbital Mechanics for Engineering
Students*; Montenbruck & Gill, *Satellite Orbits*.

## Classical orbital elements

A Keplerian orbit is fully described by six classical orbital elements
(COE): semi-major axis $a$, eccentricity $e$, inclination $i$, right
ascension of the ascending node $\Omega$, argument of periapsis $\omega$,
and true anomaly $\nu$.

### Anomaly chain

True anomaly $\nu$, eccentric anomaly $E$, and mean anomaly $M$ are related
by:

$$\tan\left(\frac{\nu}{2}\right) = \sqrt{\frac{1+e}{1-e}} \tan\left(\frac{E}{2}\right)$$

and Kepler's equation:

$$M = E - e \sin E$$

Kepler's equation has no closed-form inverse; `aphrodite.kepler.solve_kepler_equation`
solves for $E$ given $M$ via Newton-Raphson, seeded at $E_0 = M$ (or
$E_0 = \pi$ for $e \ge 0.8$, per Vallado Algorithm 2) for robust convergence
even near periapsis of highly eccentric orbits.

## Perifocal (PQW) frame and the COE <-> state-vector transform

$$p = a(1-e^2) = \frac{h^2}{\mu}$$

$$\mathbf{r}_{PQW} = \frac{p}{1 + e\cos\nu}\begin{bmatrix}\cos\nu \\ \sin\nu \\ 0\end{bmatrix}, \qquad
\mathbf{v}_{PQW} = \frac{\mu}{h}\begin{bmatrix}-\sin\nu \\ e+\cos\nu \\ 0\end{bmatrix}$$

The PQW -> ECI rotation is the explicit 3-1-3 Euler sequence
$R = R_3(-\Omega) R_1(-i) R_3(-\omega)$ (Vallado Algorithm 10), implemented
as a single closed-form 3x3 matrix rather than three chained rotations, to
avoid compounding floating-point error.

## J2-J4 zonal harmonic perturbations

The non-spherical Earth's geopotential is expanded in zonal harmonics:

$$U(r,\phi) = \frac{\mu}{r}\sum_{n=2}^{4} J_n \left(\frac{R_\oplus}{r}\right)^n P_n(\sin\phi)$$

where $\phi$ is geocentric latitude ($\sin\phi = z/r$) and $P_n$ are the
unnormalized Legendre polynomials. Perturbing acceleration is
$\mathbf{a} = -\nabla U$. The J2 (oblateness) term reduces to the familiar
closed form:

$$\mathbf{a}_{J2} = -\frac{3}{2}J_2\frac{\mu}{r^2}\left(\frac{R_\oplus}{r}\right)^2
\begin{bmatrix}(1-5\hat{z}^2)\hat{x} \\ (1-5\hat{z}^2)\hat{y} \\ (3-5\hat{z}^2)\hat{z}\end{bmatrix}, \qquad \hat{x}=x/r,\ \hat{z}=z/r$$

J2 causes secular nodal regression and apsidal precession:

$$\dot\Omega = -\frac{3}{2}n J_2 \left(\frac{R_\oplus}{p}\right)^2 \cos i, \qquad
\dot\omega = \frac{3}{4}n J_2 \left(\frac{R_\oplus}{p}\right)^2 (5\cos^2 i - 1)$$

The J3/J4 closed forms in `aphrodite.propagation.forces` were derived by
symbolically differentiating the same potential (sympy), then verified
independently against a finite-difference gradient of the potential in
`tests/test_edge_cases.py` -- deliberately not transcribed from memory,
since a sign or coefficient slip in a higher-order zonal harmonic is a
classic, hard-to-spot bug.

## Numerical integration

The propagator is force-model-agnostic (Strategy pattern): any
`ForceModel` implementing `acceleration(r, v, t)` composes into a
`CompositeForceModel`. Two integrators are implemented by hand:

- **RK4** (classical fixed-step 4th order).
- **Dormand-Prince RK5(4)** (embedded adaptive step-size control, the
  industry-standard general-purpose integrator), cross-validated against
  `scipy.integrate.solve_ivp(method="DOP853")`.

For an unperturbed two-body orbit, specific mechanical energy
$\varepsilon = v^2/2 - \mu/r$ is conserved; under J2/J3/J4 the *simple*
two-body energy oscillates (but shows no secular drift over many orbits),
while the *full* mechanical energy (using the complete perturbing
potential) remains conserved to integrator tolerance, since the field is
conservative. The angular-momentum *vector* is not conserved under J2 --
only its $z$-component, since J2's potential is axisymmetric.

## Maneuvers

**Hohmann transfer** (coplanar, circular-to-circular):

$$\Delta v_1 = \sqrt{\frac{\mu}{r_1}}\left(\sqrt{\frac{2r_2}{r_1+r_2}}-1\right), \qquad
\Delta v_2 = \sqrt{\frac{\mu}{r_2}}\left(1-\sqrt{\frac{2r_1}{r_1+r_2}}\right)$$

**Lambert's problem** (universal variables, Vallado Algorithm 58): given
$\mathbf{r}_1$, $\mathbf{r}_2$, and time-of-flight $\Delta t$, find
$\mathbf{v}_1, \mathbf{v}_2$ via Newton iteration on the universal anomaly
$z$, using the Stumpff functions

$$C(z) = \frac{1-\cos\sqrt{z}}{z}, \qquad S(z) = \frac{\sqrt{z}-\sin\sqrt{z}}{z^{3/2}} \quad (z>0)$$

with hyperbolic analogues for $z<0$ and Taylor-series limits ($C=1/2$,
$S=1/6$) at $z=0$.

## WGS84 geodetic conversion

`aphrodite.viz.groundtrack` implements the iterative Bowring-style WGS84
ellipsoid conversion (Vallado Algorithm 12) rather than the spherical
`asin(z/r)` approximation, converging to sub-millimeter altitude precision
in a handful of iterations.
