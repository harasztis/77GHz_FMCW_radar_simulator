#include "radarsim.hpp"

#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

int main() {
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
  constexpr std::size_t trials = 3;
  const auto start = std::chrono::steady_clock::now();
  for (std::size_t trial = 0; trial < trials; ++trial) {
    engine.generate(config, targets, 0.0, cube);
  }
  const double elapsed_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
          .count();
  const double samples_per_target = static_cast<double>(cube.size());
  const double ns_per_target_sample =
      elapsed_s * 1.0e9 /
      (static_cast<double>(trials * targets.size()) * samples_per_target);
  const double ns_per_target_frame = ns_per_target_sample * samples_per_target;

  std::cout << std::fixed << std::setprecision(2)
            << "FastEngine: " << ns_per_target_sample
            << " ns per (target x RX/TX/slow/fast sample)\n"
            << "Cube samples/frame: " << std::setprecision(0)
            << samples_per_target << "\n";
  for (const double fps : {10.0, 20.0, 30.0}) {
    const double target_limit = std::floor(1.0e9 / fps / ns_per_target_frame);
    std::cout << std::setprecision(0) << fps << " fps: " << target_limit
              << " targets (compute budget only)\n";
  }
  return 0;
}