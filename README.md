# radarsim

`radarsim` is a C++20, layered 77 GHz FMCW point-scatterer simulator. L0
contains retarded point-target propagation and range-Doppler DSP. The core is
GUI-free; L1 multipath, antenna patterns, and clutter and L2 FDTD are not part
of this implementation.

## Build and run

```sh
make build-cpu
make build-cuda
make build-run-cpu
make build-run-cuda
make unit-test-cpu
make unit-test-cuda
make benchmark-cpu
make benchmark-cuda
make cppcheck
```

The CLI accepts `--frames N` to run a multi-frame simulation; for example:
`./build-cpu/radarsim --cpu --frames 3`. The default is one frame. The
`build-run-cpu` and `build-run-cuda` targets run three frames to exercise the
two-buffer pipeline.

PocketFFT is vendored as a header-only dependency. Tests use doctest through
CMake FetchContent. OpenMP is detected and used by FastEngine and the CPU DSP
FFT batches when available; set `-DRADARSIM_ENABLE_OPENMP=OFF` to disable it.
The core and tests build natively on Linux and with the supplied MinGW
toolchain.

The FFT backend defaults to CPU/PocketFFT. `make build-cuda` configures the
separate `build-cuda/` tree with CUDA/cuFFT enabled; it requires the CUDA
toolkit/compiler. `make build-run-cuda` and `make benchmark-cuda` also require a
compatible NVIDIA GPU. CUDA accelerates the range and Doppler FFTs only; target
propagation remains CPU-based. CPU and CUDA targets use separate fixed build
directories.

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

The benchmark reports full-frame modulation and DSP timings separately, both
in milliseconds per frame, using medians from repeated measurements. The DSP
timer excludes modulation and includes range FFTs, Doppler FFTs, and
non-coherent integration. CPU FFT batches run in parallel with OpenMP when
available; CUDA batches all virtual channels together to reduce transfer and
plan overhead.

Frames have a default 70 ms start-to-start period. This leaves the existing
23.04 ms default acquisition burst and 60 us chirp repetition unchanged, with
the remaining time idle between frames; it does not certify regulatory
compliance for any particular radar hardware or jurisdiction.

### Frame pipeline

With `--frames N` greater than one, the CLI uses two radar-cube buffers. It
generates the next frame while DSP processes the previous frame. Simulated
frame timestamps advance by the 70 ms period. The diagram shows the intended
simulated schedule, not wall-clock pacing: the CLI starts DSP as soon as a
modulated frame is ready and does not sleep until the next 70 ms boundary.

```text
Simulated time (ms)  0       29              70      99      120     140     169     190     210
                     |------- Cycle 0 -------|------- Cycle 1 -------|------- Cycle 2 -------|
Modulation           [M0 ~29 ms]              [M1 ~29 ms]              [M2 ~29 ms]
DSP                  [no previous frame]      [DSP(M0) ~50 ms]         [DSP(M1) ~50 ms]
```

With representative benchmark medians, M0 takes about 29 ms to generate and
DSP takes about 50 ms. In the shown schedule, M0 is ready before cycle 1 starts
at 70 ms. DSP processes M0 from approximately 70 to 120 ms while M1 is
generated from 70 to 99 ms, leaving about 20 ms before the next cycle. The
CLI runs these stages concurrently as soon as M0 is ready; frame timestamps
remain 70 ms apart. The pipeline is bounded to two frames: if DSP falls
behind, modulation waits rather than allowing an unbounded queue to build.
Benchmark timings are measured separately, not concurrently; contention can
change them, especially when both stages use the CPU.

The 70 ms period is an experience-based, FCC-oriented simulation assumption,
not a cycle time prescribed by the FCC. It is intended to reflect practical
operating timing without changing the chirp waveform. The timing model alone
does not establish regulatory compliance; that depends on the actual
transmitter, emissions, and applicable authorization requirements.