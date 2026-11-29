#include "radarsim.hpp"

#include <iomanip>
#include <iostream>
#include <span>
#include <string_view>
#include <vector>

int main(int argc, char **argv) {
  bool fast_engine = true;
  for (int i = 1; i < argc; ++i) {
    const std::string_view argument(argv[i]);
    if (argument == "--reference") {
      fast_engine = false;
    } else if (argument == "--fast") {
      fast_engine = true;
    } else {
      std::cerr << "Usage: radarsim [--fast|--reference]\n";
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

  const std::vector<radarsim::Target> targets{
      {{25.0, 0.0, 0.0}, {2.0, 0.0, 0.0}, 1.0}};
  radarsim::RadarCube cube(config.num_rx, config.num_tx, config.num_slow,
                           config.num_fast);
  auto engine = radarsim::make_engine(fast_engine);
  engine->generate(config, std::span<const radarsim::Target>(targets), 0.0,
                   cube);
  const auto result = radarsim::process_range_doppler(config, cube);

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

  std::cout << "77 GHz FMCW point-scatterer simulation ("
            << (fast_engine ? "FastEngine" : "ReferenceEngine") << ")\n"
            << std::fixed << std::setprecision(3)
            << "Range resolution: " << config.range_resolution_m() << " m\n"
            << "Maximum unambiguous range: " << config.max_range_m() << " m\n"
            << "Velocity resolution: " << config.velocity_resolution_m_per_s()
            << " m/s\n"
            << "Peak: " << result.range_axis_m[peak_range] << " m, "
            << result.velocity_axis_m_per_s[peak_doppler] << " m/s, "
            << result.db(peak_range, peak_doppler) << " dB\n";
  return 0;
}
