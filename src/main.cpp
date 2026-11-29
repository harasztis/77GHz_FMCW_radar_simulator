#include "radarsim.hpp"

#include <array>
#include <charconv>
#include <future>
#include <iomanip>
#include <iostream>
#include <span>
#include <string_view>
#include <system_error>
#include <vector>

int main(int argc, char **argv) {
  bool fast_engine = true;
  radarsim::ComputeBackend compute_backend = radarsim::ComputeBackend::CPU;
  std::size_t frame_count = 1;
  for (int i = 1; i < argc; ++i) {
    const std::string_view argument(argv[i]);
    if (argument == "--reference") {
      fast_engine = false;
    } else if (argument == "--fast") {
      fast_engine = true;
    } else if (argument == "--frames") {
      if (i + 1 >= argc) {
        std::cerr << "Usage: radarsim [--fast|--reference] [--cpu|--gpu] "
                     "[--frames N]\n";
        return 2;
      }
      const std::string_view value(argv[++i]);
      const auto [end, error] = std::from_chars(
          value.data(), value.data() + value.size(), frame_count);
      if (error != std::errc{} || end != value.data() + value.size() ||
          frame_count == 0) {
        std::cerr << "--frames must be a positive integer.\n";
        return 2;
      }
    } else if (argument == "--gpu") {
      compute_backend = radarsim::ComputeBackend::GPU;
    } else if (argument == "--cpu") {
      compute_backend = radarsim::ComputeBackend::CPU;
    } else {
      std::cerr << "Usage: radarsim [--fast|--reference] [--cpu|--gpu] "
                   "[--frames N]\n";
      return 2;
    }
  }

  radarsim::RadarConfig config;
  const auto validation = config.validate();
  if (!validation) {
    for (const auto &error : validation.errors) {
      std::cerr << "Configuration error: " << error << '\n';
    }
    return 2;
  }
  for (const auto &warning : validation.warnings) {
    std::cerr << "Configuration warning: " << warning << '\n';
  }
  if (!radarsim::compute_backend_available(compute_backend)) {
    std::cerr << "GPU FFT requested, but CUDA support or a CUDA device is "
                 "unavailable. Configure with -DRADARSIM_ENABLE_CUDA=ON.\n";
    return 2;
  }

  const std::vector<radarsim::Target> targets{
      {{25.0, 0.0, 0.0}, {2.0, 0.0, 0.0}, 1.0}};
  std::array<radarsim::RadarCube, 2> cubes{
      radarsim::RadarCube(config.num_rx, config.num_tx, config.num_slow,
                          config.num_fast),
      radarsim::RadarCube(config.num_rx, config.num_tx, config.num_slow,
                          config.num_fast)};
  auto engine = radarsim::make_engine(fast_engine);
  radarsim::DspConfig dsp;
  dsp.compute_backend = compute_backend;

  std::cout << "77 GHz FMCW point-scatterer simulation ("
            << (fast_engine ? "FastEngine" : "ReferenceEngine") << ")\n"
            << "FFT backend: "
            << (compute_backend == radarsim::ComputeBackend::GPU
                    ? "CUDA/cuFFT"
                    : "CPU/PocketFFT")
            << "\nFrame period (cycle time): " << std::fixed
            << std::setprecision(2) << config.frame_period_s * 1.0e3
            << " ms\nAcquisition duration: "
            << config.frame_duration_s() * 1.0e3 << " ms\n"
            << "Pipeline frames: " << frame_count << "\n"
            << std::setprecision(3)
            << "Range resolution: " << config.range_resolution_m() << " m\n"
            << "Maximum unambiguous range: " << config.max_range_m() << " m\n"
            << "Velocity resolution: " << config.velocity_resolution_m_per_s()
            << " m/s\n";

  const auto report_frame = [&config, frame_count](
                                std::size_t frame_index,
                                const radarsim::RangeDopplerResult &result) {
    std::size_t peak_range = 0;
    std::size_t peak_doppler = 0;
    for (std::size_t range = 0; range < result.num_range; ++range) {
      for (std::size_t doppler = 0; doppler < result.num_doppler; ++doppler) {
        if (result.power(range, doppler) >
            result.power(peak_range, peak_doppler)) {
          peak_range = range;
          peak_doppler = doppler;
        }
      }
    }

    if (frame_count == 1) {
      std::cout << "Peak: ";
    } else {
      std::cout << "Frame " << frame_index + 1
                << " (t=" << config.frame_start_time_s(frame_index) * 1.0e3
                << " ms) peak: ";
    }
    std::cout << std::fixed << std::setprecision(3)
              << result.range_axis_m[peak_range] << " m, "
              << result.velocity_axis_m_per_s[peak_doppler] << " m/s, "
              << result.db(peak_range, peak_doppler) << " dB\n";
  };

  std::future<radarsim::RangeDopplerResult> pending_dsp;
  std::size_t pending_frame = 0;
  for (std::size_t frame = 0; frame < frame_count; ++frame) {
    const double frame_start = config.frame_start_time_s(frame);
    std::vector<radarsim::Target> frame_targets = targets;
    for (auto &target : frame_targets) {
      target.position_m =
          target.position_m + target.velocity_m_per_s * frame_start;
    }

    radarsim::RadarCube *const cube = &cubes[frame % cubes.size()];
    engine->generate(config, std::span<const radarsim::Target>(frame_targets),
                     frame_start, *cube);

    if (pending_dsp.valid()) {
      report_frame(pending_frame, pending_dsp.get());
    }
    pending_frame = frame;
    pending_dsp = std::async(std::launch::async, [&config, dsp, cube] {
      return radarsim::process_range_doppler(config, *cube, dsp);
    });
  }
  if (pending_dsp.valid()) {
    report_frame(pending_frame, pending_dsp.get());
  }
  return 0;
}
