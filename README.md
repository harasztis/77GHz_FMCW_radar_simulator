# radarsim

`radarsim` is a C++20, layered 77 GHz FMCW point-scatterer simulator. L0
contains retarded point-target propagation and range-Doppler DSP. The core is
GUI-free; L1 multipath, antenna patterns, and clutter and L2 FDTD are not part
of this implementation.

## Build and run

```sh
make build
make build-run
make unit-test
make benchmark
```

PocketFFT is vendored as a header-only dependency. Tests use doctest through
CMake FetchContent. OpenMP is detected and used by
FastEngine when available; set `-DRADARSIM_ENABLE_OPENMP=OFF` to disable it.
The core and tests build natively on Linux and with the supplied MinGW
toolchain.

## L0 physics

For every receive sample at time $t$, the reflection time solves
$t_r=t-\lVert r(t_r)-p_{rx}\rVert/c$. Fixed-point iteration is the reference
path; for constant velocity, the same equation reduces to a quadratic in the
look-back time. The transmit path is evaluated at that reflection event, and
$\tau=t-t_e$ includes both bistatic legs. The dechirped phase is evaluated
analytically as

$$
\phi=2\pi\left(f_0\tau+S t_c\tau-\frac{S\tau^2}{2}\right),
\qquad S=B/T_c.
$$

FastEngine solves delay at the start and next sample of each chirp, then
linearly advances delay and recurs the phasor across fast samples. At a chirp
boundary, the simulator continues the current ramp's analytic phase rather
than modeling a transmit phase reset. Return amplitude uses the bistatic radar
equation, with power proportional to $1/(R_{tx}^2R_{rx}^2)$. Complex thermal
noise power is $kT F_n f_s$, split equally between I and Q. The optional
first-order IF low-pass and ADC quantizer follow target summation.

## Axes and conventions

RadarCube storage is `[rx][tx][slow][fast]`. Range processing uses complex IQ;
out-of-band negative beat frequencies fold back onto the positive range axis.
Velocity uses an FFT shifted to signed bins. Positive velocity is receding;
negative velocity is approaching. With the `conj(tx) * rx` phase convention,
the ideal RX-array phase step for a target at azimuth $\theta$ is
$-2\pi d\sin(\theta)/\lambda$ for an array increasing toward positive
azimuth. TDM slow-time spacing is `num_tx * chirp_repetition_s`, so Doppler
resolution and unambiguous velocity account for TX slot offsets.

The DSP pipeline supports rectangular, Hann, and Blackman-Harris windows, a
range FFT, fftshifted Doppler FFT, non-coherent integration over all virtual
channels, power-normalized dBW output, and range/velocity axes. No CFAR or GUI
is included.