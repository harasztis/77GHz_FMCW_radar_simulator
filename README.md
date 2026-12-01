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
make run-demo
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

### Scenario demo

`make run-demo` builds and runs the configurable C++ demo using CPU FFTs only.
It simulates three scenarios and writes an animated SVG for each:
[`demo/traffic_demo.svg`](demo/traffic_demo.svg),
[`demo/approaching_point.svg`](demo/approaching_point.svg), and
[`demo/azimuth_sweep.svg`](demo/azimuth_sweep.svg). Their inputs are
[`scenarios/traffic_demo.json`](scenarios/traffic_demo.json),
[`scenarios/approaching_point.json`](scenarios/approaching_point.json), and
[`scenarios/azimuth_sweep.json`](scenarios/azimuth_sweep.json), respectively.
Each SVG overlays measured radar X-Y point-cloud detections on the
ground-truth top-down plot and shows the matching NCI range-Doppler spectrum as
a heatmap on the right. The heatmap uses a 50 dB range relative to the strongest
cell across that scenario, and follows the selected cycle. The approaching-point
scenario has one target moving toward the ego; the azimuth-sweep scenario keeps
the target at a constant 10 m forward distance while sweeping from -60 to +60
degrees. Playback starts automatically. Use Pause/Play, Previous/Next, or drag
the cycle slider to inspect individual frames; arrow keys also step the focused
slider. A successful demo run produces no console output; errors are still
reported.

The JSON scenario is defined in **global Cartesian coordinates**: positive x
is along the road and positive y is to the right. Its `ego` block specifies the
radar vehicle's initial global position and velocity in metres and metres per
second. Target initial positions and velocities are also global. For each
cycle, the simulator subtracts the ego position and velocity, so the radar
receives ego-relative target positions and velocities. Negative coordinates
and velocities are valid. In the top-down demo, `(0, 0)` is the ego car's
front bumper, and the vehicle extends in the negative X direction.

`field_of_view_deg` sets the total forward-facing field of view (120 degrees by
default); points outside this cone are hidden and excluded from the demo radar
input. Targets may specify inclusive, zero-based `active_cycles` to appear
later and disappear after passing. A target may also provide a
`sinusoidal_motion` block with a global amplitude vector, period, and phase; its
sinusoidal displacement is added to the linear global trajectory. An optional
final global position is checked against the trajectory at the last cycle.
Guardrail arrays expand into globally static scatterers. The in-FOV guardrail
scatterers contribute to every measurement; ego motion makes them approach
and pass the radar in ego-relative coordinates. Seeded, temporally correlated
RCS variation and frame-varying complex receiver thermal noise make the
measurements less ideal while remaining repeatable for the same scenario.

The demo scenario runs 200 cycles at 70 ms per cycle. Scenario positions and
RCS values are generated in C++ before modulation starts. The radar pipeline
runs CFAR, local-maximum detection, range/velocity conversion, virtual-array
angle estimation, RCS estimation, and Cartesian point-cloud creation. The
animated SVG pairs the ground-truth/radar top-down view with a heatmap of the
per-frame NCI range-Doppler spectrum. For the demo, a Blackman-Harris fast-time
window suppresses range sidelobes from
high-RCS targets, a lower CFAR threshold recovers weaker returns, and a
same-range Doppler sidelobe floor limits false points around strong returns.
The zero-range DC bin is excluded from detections. Guardrail scatterers are
spaced 5 m apart. No Python runtime or visualization package is required.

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
channels, GOS-CFAR detection, local-maximum suppression, angle estimation,
RCS estimation, and Cartesian point-cloud output. The optional scenario demo
writes an animated SVG with ground-truth, radar point-cloud, and NCI
range-Doppler views.

The benchmark reports modulation, range/Doppler DSP, backend DSP, and full
point-cloud DSP timings separately, in milliseconds per frame, using medians
from repeated measurements in Release builds. Range/Doppler DSP excludes CFAR and angle/RCS
post-processing and includes range FFTs, Doppler FFTs, and non-coherent
integration. Backend DSP covers GOS-CFAR, detections, angle estimation, RCS,
and point-cloud creation. CPU FFT batches run in parallel with OpenMP when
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
Simulated time (ms)  0       6               70      82      140     152     210
                     |------- Cycle 0 -------|------- Cycle 1 -------|------- Cycle 2 -------|
Modulation           [M0 ~6 ms]               [M1 ~6 ms]               [M2 ~6 ms]
Range/Doppler DSP    [no previous frame]      [RD(M0) ~14 ms]         [RD(M1) ~14 ms]
Point-cloud backend  [none]                   [BE(M0) ~20 ms]         [BE(M1) ~20 ms]
```

With representative Release CPU benchmark medians, M0 takes about 6 ms to
generate, range/Doppler processing takes about 14 ms, and the CFAR/point-cloud
backend takes about 20 ms. Full point-cloud DSP is about 34 ms CPU or 32 ms
CUDA on the host benchmarks, so the complete stage fits within the 70 ms frame
budget. The CUDA result is slower or faster than the CPU depending on hardware,
driver, precision, transfers, and whether the implementation is optimized.
Embedded MMIC/DSP/CPU designs commonly use fixed-point arithmetic, SIMD/DSP
instructions, DMA, on-chip memory, and radar-specific FFT/CFAR accelerators;
those properties are not represented by this workstation benchmark.

The CLI runs modulation and DSP concurrently as soon as a cube is ready; frame timestamps
remain 70 ms apart. The pipeline is bounded to two frames: if DSP falls
behind, modulation waits rather than allowing an unbounded queue to build.
Benchmark timings are measured separately, not concurrently; contention can
change them, especially when both stages use the CPU.

The 70 ms period is an experience-based, FCC-oriented simulation assumption,
not a cycle time prescribed by the FCC. It is intended to reflect practical
operating timing without changing the chirp waveform. The timing model alone
does not establish regulatory compliance; that depends on the actual
transmitter, emissions, and applicable authorization requirements.