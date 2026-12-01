#include "dsp.hpp"
#include "radarsim.hpp"

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <string_view>
#include <vector>

namespace {} // namespace

int main(int argc, char **argv) {
  radarsim::ComputeBackend backend = radarsim::ComputeBackend::CPU;
  if (argc == 2 && std::string_view(argv[1]) == "--gpu") {
    backend = radarsim::ComputeBackend::GPU;
  } else if (argc == 2 && std::string_view(argv[1]) == "--cpu") {
    backend = radarsim::ComputeBackend::CPU;
  } else if (argc != 1) {
    std::cerr << "Usage: radarsim_benchmark [--cpu|--gpu]\n";
    return 2;
  }
  if (!radarsim::compute_backend_available(backend)) {
    std::cerr << "Selected FFT backend is unavailable on this system.\n";
    return 2;
  }

  radarsim::RadarConfig config;
  config.enable_noise = false;
  config.if_cutoff_hz = config.fs_hz / 2.0;
  radarsim::RadarCube cube(config.num_rx, config.num_tx, config.num_slow,
                           config.num_fast);
  std::vector<radarsim::Target> targets;
  for (std::size_t i = 0; i < 4; ++i) {
    targets.push_back({{15.0 + 3.0 * static_cast<double>(i), 0.0, 0.0},
                       {static_cast<double>(i), 0.0, 0.0},
                       1.0});
  }

  radarsim::FastEngine engine;
  radarsim::DspConfig dsp;
  dsp.compute_backend = backend;

  constexpr std::size_t warmup_runs = 2;
  constexpr std::size_t measurement_samples = 7;
  constexpr std::size_t frames_per_sample = 3;
  const auto measure_per_frame_ms = [](auto &&operation) {
    std::vector<double> samples;
    samples.reserve(measurement_samples);
    for (std::size_t sample = 0; sample < measurement_samples; ++sample) {
      const auto start = std::chrono::steady_clock::now();
      for (std::size_t frame = 0; frame < frames_per_sample; ++frame) {
        operation();
      }
      samples.push_back(std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - start)
                            .count() /
                        static_cast<double>(frames_per_sample));
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
  };

  for (std::size_t run = 0; run < warmup_runs; ++run) {
    engine.generate(config, targets, config.frame_start_time_s(0), cube);
  }
  const double modulation_time_ms = measure_per_frame_ms([&] {
    engine.generate(config, targets, config.frame_start_time_s(0), cube);
  });

  for (std::size_t run = 0; run < warmup_runs; ++run) {
    (void)radarsim::process_range_doppler(config, cube, dsp);
  }
  const double dsp_time_ms = measure_per_frame_ms(
      [&] { (void)radarsim::process_range_doppler(config, cube, dsp); });
  for (std::size_t run = 0; run < warmup_runs; ++run) {
    (void)radarsim::process_point_cloud(config, cube, dsp);
  }
  const double point_cloud_dsp_time_ms = measure_per_frame_ms(
      [&] { (void)radarsim::process_point_cloud(config, cube, dsp); });
  radarsim::RadarSignalProcessor stage_processor(config, cube, dsp);
  stage_processor.run_frontend();
  for (std::size_t run = 0; run < warmup_runs; ++run) {
    stage_processor.run_backend();
  }
  const double backend_dsp_time_ms =
      measure_per_frame_ms([&] { stage_processor.run_backend(); });

  std::cout << std::fixed << std::setprecision(2) << "FFT backend: "
            << (backend == radarsim::ComputeBackend::GPU ? "CUDA/cuFFT"
                                                         : "CPU/PocketFFT")
            << "\nRadarCube samples: " << std::setprecision(0) << cube.size()
            << "\nNCI channels: " << config.num_rx * config.num_tx
            << std::setprecision(2) << "\nModulation (" << targets.size()
            << " targets): " << modulation_time_ms << " ms/frame"
            << "\nFrame period (cycle time): " << config.frame_period_s * 1.0e3
            << " ms"
            << "\nAcquisition duration: " << config.frame_duration_s() * 1.0e3
            << " ms" << "\nRange-Doppler DSP time: " << dsp_time_ms
            << " ms/frame" << "\nBackend DSP time: " << backend_dsp_time_ms
            << " ms/frame"
            << "\nFull point-cloud DSP time: " << point_cloud_dsp_time_ms
            << " ms/frame\n";
  return 0;
}