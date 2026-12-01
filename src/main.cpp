#include "dsp.hpp"
#include "radarsim.hpp"
#include "scenario.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <filesystem>
#include <future>
#include <iostream>
#include <iterator>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace {

struct ProcessedRadarFrame {
  radarsim::PointCloud point_cloud;
  std::optional<radarsim::RangeDopplerResult> nci_spectrum;
};

} // namespace

int main(int argc, char **argv) {
  constexpr std::string_view usage =
      "Usage: radarsim [--fast|--reference] [--cpu|--gpu] [--frames N] "
      "[--scenario FILE [--output-svg FILE]]\n";
  bool fast_engine = true;
  radarsim::ComputeBackend compute_backend = radarsim::ComputeBackend::CPU;
  std::size_t frame_count = 1;
  bool frame_count_explicit = false;
  std::string scenario_path;
  std::string output_svg_path;
  for (int i = 1; i < argc; ++i) {
    const std::string_view argument(argv[i]);
    if (argument == "--reference") {
      fast_engine = false;
    } else if (argument == "--fast") {
      fast_engine = true;
    } else if (argument == "--frames") {
      if (i + 1 >= argc) {
        std::cerr << usage;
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
      frame_count_explicit = true;
    } else if (argument == "--scenario") {
      if (i + 1 >= argc) {
        std::cerr << usage;
        return 2;
      }
      scenario_path = argv[++i];
    } else if (argument == "--output-svg") {
      if (i + 1 >= argc) {
        std::cerr << usage;
        return 2;
      }
      output_svg_path = argv[++i];
    } else if (argument == "--gpu") {
      compute_backend = radarsim::ComputeBackend::GPU;
    } else if (argument == "--cpu") {
      compute_backend = radarsim::ComputeBackend::CPU;
    } else {
      std::cerr << usage;
      return 2;
    }
  }

  if (scenario_path.empty() && !output_svg_path.empty()) {
    std::cerr << "--output-svg requires --scenario.\n";
    return 2;
  }

  std::optional<radarsim::demo::Scenario> scenario;
  std::vector<radarsim::demo::ScenarioFrame> scenario_frames;
  if (!scenario_path.empty()) {
    try {
      scenario = radarsim::demo::load_scenario_json(scenario_path);
      if (frame_count_explicit && frame_count != scenario->cycles) {
        std::cerr << "--frames must match the cycle count in the scenario.\n";
        return 2;
      }
      frame_count = scenario->cycles;
      scenario_frames = radarsim::demo::generate_scenario_frames(*scenario);
    } catch (const radarsim::demo::ScenarioError &error) {
      std::cerr << "Scenario error: " << error.what() << '\n';
      return 2;
    }
  }

  radarsim::RadarConfig config;
  if (scenario.has_value()) {
    config.frame_period_s = scenario->frame_period_s;
    config.rng_seed = scenario->seed;
    config.enable_noise = true;
  }
  const auto validation = config.validate();
  if (!validation) {
    for (const auto &error : validation.errors) {
      std::cerr << "Configuration error: " << error << '\n';
    }
    return 2;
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
  radarsim::BackendConfig backend;
  if (scenario.has_value()) {
    dsp.window = radarsim::WindowFunction::BlackmanHarris;
    backend.cfar.threshold_factor = 8.0;
    backend.cfar.doppler_sidelobe_rejection_db = 35.0;
  }

  std::future<ProcessedRadarFrame> pending_dsp;
  std::size_t pending_frame_index = 0;
  const bool retain_nci_spectrum = scenario.has_value();
  for (std::size_t frame = 0; frame < frame_count; ++frame) {
    const double frame_start = scenario.has_value()
                                   ? scenario_frames[frame].start_time_s
                                   : config.frame_start_time_s(frame);
    std::vector<radarsim::Target> frame_targets;
    if (scenario.has_value()) {
      const auto &active_targets = scenario_frames[frame].targets;
      std::copy_if(active_targets.begin(), active_targets.end(),
                   std::back_inserter(frame_targets),
                   [&](const radarsim::Target &target) {
                     return radarsim::demo::is_within_field_of_view(
                         target.position_m, scenario->field_of_view_deg);
                   });
      for (radarsim::Target &target : frame_targets) {
        std::swap(target.position_m.x, target.position_m.y);
        std::swap(target.velocity_m_per_s.x, target.velocity_m_per_s.y);
      }
    } else {
      frame_targets = targets;
      for (auto &target : frame_targets) {
        target.position_m =
            target.position_m + target.velocity_m_per_s * frame_start;
      }
    }

    radarsim::RadarCube *const cube = &cubes[frame % cubes.size()];
    engine->generate(config, std::span<const radarsim::Target>(frame_targets),
                     frame_start, *cube);

    if (pending_dsp.valid()) {
      auto processed = pending_dsp.get();
      if (scenario.has_value()) {
        scenario_frames[pending_frame_index].radar_detections =
            radarsim::demo::extract_radar_detections(
                processed.point_cloud, 64, scenario->field_of_view_deg);
        scenario_frames[pending_frame_index].nci_spectrum =
            std::move(processed.nci_spectrum);
      }
    }
    pending_frame_index = frame;
    pending_dsp = std::async(
        std::launch::async, [&config, dsp, backend, cube, retain_nci_spectrum] {
          radarsim::RadarSignalProcessor processor(config, *cube, dsp, backend);
          processor.run();
          ProcessedRadarFrame result;
          result.point_cloud = processor.point_cloud();
          if (retain_nci_spectrum) {
            result.nci_spectrum = processor.nci_spectrum();
          }
          return result;
        });
  }
  if (pending_dsp.valid()) {
    auto processed = pending_dsp.get();
    if (scenario.has_value()) {
      scenario_frames[pending_frame_index].radar_detections =
          radarsim::demo::extract_radar_detections(processed.point_cloud, 64,
                                                   scenario->field_of_view_deg);
      scenario_frames[pending_frame_index].nci_spectrum =
          std::move(processed.nci_spectrum);
    }
  }

  if (scenario.has_value()) {
    if (output_svg_path.empty()) {
      output_svg_path = "demo/traffic_demo.svg";
    }
    std::string output_error;
    if (!radarsim::demo::write_point_cloud_svg(
            std::filesystem::path(output_svg_path), *scenario, scenario_frames,
            config, output_error)) {
      std::cerr << "Point-cloud output error: " << output_error << '\n';
      return 2;
    }
  }
  return 0;
}
